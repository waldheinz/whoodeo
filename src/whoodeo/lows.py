"""Low clips: degraded training pieces of the masters.

A master file is cut on a fixed grid of `settings.clip_frames` frames (the
last clip takes the rest). A low file covers frames [start_frame,
start_frame + frame_count) of the master file for one preset and lives at
`low/<preset>/<master file stem>/<start frame, 6 digits>.mkv`. Some rows cover
several grid clips; a row counts for every grid clip inside its range.

A master is a whole film (budget rungs) or one piece of it (a piece rung such
as 1080: half the source size, on a grid of `piece_frames`, the last piece
takes the rest). Pieces that are not written yet take part in the plan as
well; when a job picks one, `pieces.write` encodes it first. A piece is shorter
than a clip, so it has one clip and every preset gets one low over the whole
piece.

The planner goes wide first: each job picks the preset with the least
material, then a clip that this preset still lacks. Among those it prefers
a clip that as many of the next-poorest `fanout - 1` presets also lack, so
the decode is shared; the seeded shuffle, starting after the previous
job's clip, breaks ties so consecutive jobs spread across masters. Up to
`fanout - 1` other presets that lack the chosen clip (least material
first) share the decode.
"""

import fnmatch
import json
import random
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from whoodeo import db
from whoodeo.library import master_path

FFMPEG = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error"]


@dataclass(frozen=True)
class Preset:
    name: str
    codec: str
    args: str
    num: int
    den: int
    description: str

    def low_frames(self, master_frames):
        return db.expected_low_frames(master_frames, self.num, self.den)


@dataclass
class Master:
    """A master file. `frames` is its own length; `start` is its first frame in the source."""
    id: int | None  # None: a piece that is not written yet
    source_id: int
    title: str
    rung: str
    rel_path: str
    width: int
    height: int
    frames: int
    start: int = 0
    origin: str | None = None  # source file, set for pieces to write
    origin_frames: int = 0

    @property
    def key(self):
        return (self.source_id, self.rung, self.start)

    @property
    def stem(self):
        return Path(self.rel_path).stem


def load_presets(conn, names=None):
    presets = [
        Preset(r["name"], r["codec"], r["ffmpeg_args"], r["frame_ratio_num"], r["frame_ratio_den"], r["description"])
        for r in conn.execute(
            "SELECT name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description "
            "FROM degrade_presets WHERE enabled = 1 ORDER BY name"
        )
    ]
    if names:
        chosen, seen, missing = [], set(), []
        for pattern in names:
            hit = [p for p in presets if p.name not in seen and fnmatch.fnmatchcase(p.name, pattern)]
            if not hit:
                missing.append(pattern)
                continue
            for preset in hit:
                seen.add(preset.name)
                chosen.append(preset)
        if missing:
            raise SystemExit("no enabled preset matches: " + ", ".join(missing))
        presets = chosen
    for preset in presets:
        split_args(preset.args, 4, 4)  # fail early on a broken recipe
    return presets


def load_masters(conn):
    return [
        Master(r["master_id"], r["source_id"], r["name"], r["rung"], r["rel_path"], r["width"], r["height"],
               r["frame_count"], r["start_frame"])
        for r in db.list_masters(conn)
        if r["source_enabled"]
    ]


def unwritten_pieces(conn, masters):
    """Pieces of the piece rungs that no master row has yet, for every enabled source with an origin."""
    rungs = [r for r in db.load_rungs(conn) if r.piece_frames]
    have = {m.key for m in masters}
    pieces = []
    for s in conn.execute(
        "SELECT id, name, frames, origin_path FROM sources WHERE enabled = 1 AND origin_path IS NOT NULL ORDER BY name"
    ):
        for rung in rungs:
            for start, count in clip_grid(s["frames"], rung.piece_frames):
                if (s["id"], rung.name, start) not in have:
                    rel = "orig/" + master_path(s["name"], rung.name, start)
                    pieces.append(Master(None, s["id"], s["name"], rung.name, rel, 0, 0, count, start,
                                         s["origin_path"], s["frames"]))
    return pieces


def clip_grid(frames, size):
    """(start, count) of each clip. The last clip takes the rest."""
    n = max(1, frames // size)
    return [(i * size, size if i < n - 1 else frames - i * size) for i in range(n)]


def clip_path(master, start, preset):
    """One file per (preset, master, start frame); the database allows one row for that triple."""
    return f"low/{preset.name}/{master.stem}/{start:06d}.mkv"


_KBPS = re.compile(r"\{kbps:([0-9]*\.?[0-9]+)\}")


def bitrate_kbps(width, height, fps, bpp):
    """kbit/s for a rate-control preset: bits-per-pixel times pixels and frame rate."""
    return max(1, int(round(width * height * fps * bpp / 1000)))


def split_args(args, w2, h2, fps=25.0):
    """(filter chain, encoder tokens) of a preset. {w2}/{h2} become the low size.

    The chain is mandatory: it must scale the master to exactly w2 x h2.
    {low_frames} is left as-is here and replaced in encode_clip with the expected
    output length, so a chain may end with trim=end_frame={low_frames}.
    {kbps:0.18} becomes a kbit/s bitrate from those pixels, fps, and the given
    bits-per-pixel, so a rate-control preset stays comparable across sizes.
    """
    text = args.replace("{w2}", str(w2)).replace("{h2}", str(h2))
    text = _KBPS.sub(lambda m: str(bitrate_kbps(w2, h2, fps, float(m.group(1)))), text)
    tokens = shlex.split(text)
    vf = None
    rest = []
    i = 0
    while i < len(tokens):
        if tokens[i] in ("-vf", "-filter:v"):
            if vf is not None or i + 1 >= len(tokens):
                raise SystemExit(f"bad -vf in preset args: {args}")
            vf = tokens[i + 1]
            i += 2
            continue
        rest.append(tokens[i])
        i += 1
    if not vf:
        raise SystemExit(f"preset args need a -vf chain that scales to {{w2}}x{{h2}}: {args}")
    return vf, rest


# --- master timing -------------------------------------------------------------

def probe(args):
    out = subprocess.run(["ffprobe", "-v", "error", *args], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "ffprobe failed")
    return out.stdout


def ratio(text):
    num, _, den = text.partition("/")
    return int(num), int(den or 1)


class MasterClock:
    """Seek time of master frame k, in seconds from the start of the file.

    A master whose first and last timestamps are exactly frames-1 frame ticks
    apart has one tick per frame (import guarantees rising ticks), so frame k
    sits k ticks after the first. Any other master reads its packet list once.
    """

    def __init__(self, path, frames):
        info = json.loads(probe([
            "-select_streams", "v:0", "-show_entries",
            "stream=r_frame_rate,time_base:format=duration", "-of", "json", str(path),
        ]))
        self.rate = ratio(info["streams"][0]["r_frame_rate"])
        self.base = ratio(info["streams"][0]["time_base"])
        duration = float(info["format"]["duration"])
        head = self._pts(path, "%+#32")
        tail = self._pts(path, f"{max(duration - 5, 0):.3f}%")
        self.first = min(head)
        self.pts = None
        if self._tick(max(tail)) - self._tick(self.first) != frames - 1:
            pts = sorted(int(x) for x in probe([
                "-select_streams", "v:0", "-show_entries", "packet=pts", "-of", "csv=p=0", str(path),
            ]).split())
            if len(pts) != frames:
                raise RuntimeError(f"{len(pts)} packets, database says {frames} frames")
            self.pts = pts
            self.first = pts[0]

    @staticmethod
    def _pts(path, interval):
        text = probe([
            "-select_streams", "v:0", "-read_intervals", interval,
            "-show_entries", "packet=pts", "-of", "csv=p=0", str(path),
        ])
        values = [int(x) for x in text.split() if x.strip() not in ("", "N/A")]
        if not values:
            raise RuntimeError("no timestamps")
        return values

    def _tick(self, pts):
        (rn, rd), (bn, bd) = self.rate, self.base
        return (pts * bn * rn + (bd * rd) // 2) // (bd * rd)

    def seconds(self, k):
        """Seek target for frame k: half a frame early, so rounding never skips it."""
        rn, rd = self.rate
        half = rd / rn / 2
        if self.pts is None:
            return max(k * rd / rn - half, 0.0)
        bn, bd = self.base
        return max((self.pts[k] - self.first) * bn / bd - half, 0.0)


# --- encoding ------------------------------------------------------------------

def packets_of(path):
    return int(probe([
        "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
    ]).strip())


def size_of(path):
    w, h = probe([
        "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path),
    ]).strip().split(",")
    return int(w), int(h)


def encode_clip(root, master, clock, start, count, presets, paths):
    """Encode one clip for several presets from one decode. Return {preset name: error or None}."""
    w2, h2 = master.width // 2, master.height // 2
    rn, rd = clock.rate
    branches, outputs, temps = [], [], []
    for i, (preset, rel) in enumerate(zip(presets, paths)):
        # Constant output rate for every preset. Passthrough would copy the
        # master's timestamps; a 1 kHz container time base rounds 59.94 fps
        # to 16 or 17 ms, and mpeg4 refuses a repeated PTS.
        on, od = rn * preset.den, rd * preset.num
        fps = on / od
        vf, rest = split_args(preset.args, w2, h2, fps)
        want = preset.low_frames(count)
        vf = vf.replace("{low_frames}", str(want))
        vf = re.sub(r"\[([A-Za-z0-9_]+)\]", rf"[b{i}_\1]", vf)
        vf += f",setpts=N/({on}/{od}*TB)"
        rate_args = ["-r", f"{on}/{od}", "-fps_mode", "cfr", "-frames:v", str(want)]
        branches.append(f"[s{i}]{vf}[v{i}]")
        out = root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".partial.mkv")
        temps.append(tmp)
        outputs += ["-map", f"[v{i}]", "-an", *rest, *rate_args, str(tmp)]
    graph = (
        f"[0:v:0]trim=end_frame={count},split={len(presets)}"
        + "".join(f"[s{i}]" for i in range(len(presets)))
        + ";" + ";".join(branches)
    )
    command = [*FFMPEG, "-y", "-ss", f"{clock.seconds(start):.6f}", "-i", str(root / master.rel_path),
               "-filter_complex", graph, *outputs]
    results = {}
    try:
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        if run.returncode != 0:
            message = "ffmpeg failed: " + (run.stderr.strip().splitlines() or ["?"])[-1]
            return {p.name: message for p in presets}
        for preset, rel, tmp in zip(presets, paths, temps):
            got = packets_of(tmp)
            want = preset.low_frames(count)
            size = size_of(tmp)
            if got != want:
                results[preset.name] = f"{got} frames, expected {want}"
            elif size != (w2, h2):
                results[preset.name] = f"size {size[0]}x{size[1]}, expected {w2}x{h2}"
            else:
                tmp.replace(root / rel)
                results[preset.name] = None
        return results
    finally:
        for tmp in temps:
            tmp.unlink(missing_ok=True)


# --- planning ------------------------------------------------------------------

class Plan:
    """Breadth-first job list over (master, clip, preset)."""

    def __init__(self, conn, masters, presets, clip_frames, seed, fanout, usable=None):
        self.masters = {m.key: m for m in masters}  # a master is told apart by its key, a new piece has no id yet
        self.presets = presets
        self.fanout = fanout
        self.usable = usable or (lambda master: True)  # asked once per source before an unwritten piece is used
        self.grid = {m.key: clip_grid(m.frames, clip_frames) for m in masters}
        self.unwritten = {}  # source id -> keys of its pieces that are not written
        for m in masters:
            if m.id is None:
                self.unwritten.setdefault(m.source_id, []).append(m.key)
        self.pieces = {}  # (master key, preset) -> [(start, count)]
        names = {p.name: p for p in presets}
        by_id = {m.id: m for m in masters if m.id is not None}
        for r in conn.execute("SELECT master_id, preset, start_frame, frame_count FROM source_variants"):
            master = by_id.get(r["master_id"])
            preset = names.get(r["preset"])
            if master is None or preset is None:
                continue
            self.pieces.setdefault((master.key, preset.name), []).append((r["start_frame"], r["frame_count"]))
        self.order = [(m.key, i) for m in masters for i in range(len(self.grid[m.key]))]
        random.Random(seed).shuffle(self.order)
        self.turn = 0  # next search start in `order`, so jobs do not stick on one clip
        self.lacking = {p.name: set() for p in presets}  # (master id, clip index)
        for mid, i in self.order:
            start, count = self.grid[mid][i]
            for p in presets:
                if not self.covered(mid, p.name, start, count):
                    self.lacking[p.name].add((mid, i))
        self.material = {p.name: 0 for p in presets}
        for (mid, name), pieces in self.pieces.items():
            self.material[name] += sum(c for _, c in pieces)

    def covered(self, mid, name, start, count):
        return any(
            s <= start and start + count <= s + c
            for s, c in self.pieces.get((mid, name), [])
        )

    def missing(self, mid, index, name):
        return (mid, index) in self.lacking[name]

    def drop_source(self, source_id):
        """Forget the unwritten pieces of a source (too small, or no origin)."""
        for key in self.unwritten.pop(source_id, []):
            for i in range(len(self.grid[key])):
                for p in self.presets:
                    self.lacking[p.name].discard((key, i))

    def remaining(self):
        return sum(len(s) for s in self.lacking.values())

    def next_clip(self, name, start, want):
        """Missing clip for `name` after `start`, preferring ones that also lack the most of `want`.

        `want` are the partner candidates (least material first, at most
        fanout-1). The score is how many of them also miss the clip. Ties keep
        the first hit in the shuffle so jobs keep spreading across masters.
        """
        n = len(self.order)
        if n == 0:
            return None
        cap = len(want)
        best = None
        best_score = -1
        for k in range(n):
            pos = (start + k) % n
            mid, i = self.order[pos]
            if not self.missing(mid, i, name):
                continue
            score = sum(1 for p in want if self.missing(mid, i, p.name))
            if score > best_score:
                best_score = score
                best = (mid, i, pos)
                if best_score >= cap:
                    return best
        return best

    def jobs(self):
        """Yield (master, clip index, [presets]) until every clip of every preset exists."""
        while True:
            live = [p for p in self.presets if self.lacking[p.name]]
            if not live:
                return
            live.sort(key=lambda p: (self.material[p.name], p.name))
            first = live[0]
            want = live[1 : self.fanout]
            found = self.next_clip(first.name, self.turn, want)
            mid, index, pos = found
            master = self.masters[mid]
            if master.id is None and not self.usable(master):
                self.drop_source(master.source_id)
                continue
            others = [p for p in live[1:] if self.missing(mid, index, p.name)]
            group = [first, *others][: self.fanout]
            count = self.grid[mid][index][1]
            for p in group:
                self.lacking[p.name].remove((mid, index))
                self.material[p.name] += count
            self.turn = (pos + 1) % len(self.order)
            yield master, index, group

    def add(self, master, start, count, preset):
        self.pieces.setdefault((master.key, preset.name), []).append((start, count))


def remember(conn, master, preset, start, count, rel):
    conn.execute(
        "INSERT INTO source_variants(master_id, preset, start_frame, frame_count, rel_path, enabled) "
        "VALUES(?, ?, ?, ?, ?, 1) "
        "ON CONFLICT(master_id, preset, start_frame) DO UPDATE SET "
        "frame_count = excluded.frame_count, rel_path = excluded.rel_path",
        (master.id, preset.name, start, count, rel),
    )
    conn.commit()


def stamp():
    return time.strftime("%H:%M:%S")


def run_lows(conn, root, args, pieces=None):
    """Fill the clip grid. `pieces` (make_low.PieceMaker) lets the plan use piece masters that are not written yet."""
    presets = load_presets(conn, [n for n in re.split(r"[,\s]+", args.presets or "") if n])
    masters = load_masters(conn)
    if pieces is not None:
        masters += unwritten_pieces(conn, masters)
    if args.rungs:
        wanted = {r for r in re.split(r"[,\s]+", args.rungs) if r}
        unknown = wanted - {m.rung for m in masters}
        if unknown:
            raise SystemExit("no master of rung " + ", ".join(sorted(unknown)))
        masters = [m for m in masters if m.rung in wanted]
    clip_frames = int(db.setting(conn, "clip_frames") or 0)
    if clip_frames < 2 or clip_frames % 12:
        raise SystemExit("settings.clip_frames must be a positive multiple of 12")
    plan = Plan(conn, masters, presets, clip_frames, args.seed, args.fanout, pieces.usable if pieces else None)
    total = plan.remaining()
    new = sum(1 for m in masters if m.id is None)
    print(f"{stamp()} {len(presets)} presets, {len(masters)} masters ({new} pieces not written yet), clip {clip_frames} frames, "
          f"{total} clip encodes missing, fanout {args.fanout}, seed {args.seed}", flush=True)
    if args.dry_run:
        for n, (master, index, group) in enumerate(plan.jobs()):
            if n >= (args.limit or 20):
                break
            start, count = plan.grid[master.key][index]
            print(f"master {master.stem} ({master.rung}{', to write' if master.id is None else ''}) clip {index} [{start}+{count}]  "
                  + " ".join(p.name for p in group))
        return True
    clocks = {}
    done = failed = 0
    written = 0
    started = time.monotonic()
    ok = True
    for n, (master, index, group) in enumerate(plan.jobs()):
        if args.limit and n >= args.limit:
            break
        if args.max_gb and written >= args.max_gb * 1e9:
            print(f"{stamp()} --max-gb reached", flush=True)
            break
        start, count = plan.grid[master.key][index]
        path = root / master.rel_path
        t0 = time.monotonic()
        try:
            if master.id is None:
                print(f"{stamp()} writing piece {master.stem} ({master.frames} frames from source frame {master.start})", flush=True)
                pieces.write(master)
                print(f"{stamp()} piece {master.stem} written, {time.monotonic() - t0:.0f}s", flush=True)
            if master.id not in clocks:
                if len(clocks) > 64:
                    clocks.clear()
                clocks[master.id] = MasterClock(path, master.frames)
            paths = [clip_path(master, start, p) for p in group]
            results = encode_clip(root, master, clocks[master.id], start, count, group, paths)
        except (RuntimeError, OSError, ValueError) as exc:
            results = {p.name: str(exc) for p in group}
            paths = [None] * len(group)
            if master.id is None:
                plan.drop_source(master.source_id)  # the piece failed; do not retry it for every other preset
        for preset, rel in zip(group, paths):
            error = results[preset.name]
            if error:
                failed += 1
                ok = False
                print(f"{stamp()} FAIL master {master.stem} clip {index} {preset.name}: {error}", file=sys.stderr, flush=True)
                continue
            remember(conn, master, preset, start, count, rel)
            plan.add(master, start, count, preset)
            written += (root / rel).stat().st_size
            done += 1
        elapsed = time.monotonic() - started
        rate = done / elapsed * 3600 if elapsed > 0 else 0
        eta = (total - done - failed) / rate if rate > 0 else 0
        print(f"{stamp()} master {master.stem} ({master.rung}) clip {index}  {' '.join(p.name for p in group)}  "
              f"{time.monotonic() - t0:.0f}s  {done}/{total} done  {rate:.0f}/h  {written / 1e9:.1f} GB  "
              f"eta {eta:.0f} h", flush=True)
    print(f"{stamp()} finished: {done} written, {failed} failed", flush=True)
    return ok


def stats(conn):
    """One line per preset: clips, master frames covered, share of all master frames."""
    total = sum(m.frames for m in load_masters(conn))
    rows = conn.execute(
        """
        SELECT p.name, p.frame_ratio_num || '/' || p.frame_ratio_den AS ratio, p.enabled,
               COUNT(v.id) AS pieces, COALESCE(SUM(v.frame_count), 0) AS frames, p.description
        FROM degrade_presets p LEFT JOIN source_variants v ON v.preset = p.name
        GROUP BY p.name ORDER BY p.name
        """
    ).fetchall()
    width = max([len(r["name"]) for r in rows] + [6])
    lines = [f"{'preset'.ljust(width)}  ratio  pieces  master frames   share  description"]
    for r in rows:
        share = 100 * r["frames"] / total if total else 0
        name = r["name"] + ("" if r["enabled"] else " (off)")
        lines.append(f"{name.ljust(width)}  {r['ratio']:>5}  {r['pieces']:>6}  {r['frames']:>13,}  {share:5.1f}%  {r['description']}")
    lines.append(f"{len(load_masters(conn))} masters, {total:,} master frames, clip {db.setting(conn, 'clip_frames')} frames")
    return "\n".join(lines) + "\n"


def add_low_options(parser):
    parser.add_argument("--presets", help="comma-separated preset names or patterns (fnmatch, e.g. blend-x264-*); default is every enabled preset")
    parser.add_argument("--rungs", help="comma-separated rungs to fill (default: every rung, pieces of a piece rung included)")
    parser.add_argument("--fanout", type=int, default=5, help="presets encoded from one decode (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle of the clip order (default 0)")
    parser.add_argument("--max-gb", type=float, default=None, help="stop after writing this many GB")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many jobs (dry run: list this many, default 20)")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print the first jobs and write nothing")
