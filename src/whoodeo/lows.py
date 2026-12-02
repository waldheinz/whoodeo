"""Low clips: degraded training pieces of the masters.

A master is cut on a fixed grid of `settings.clip_frames` frames (the last
clip takes the rest). A low file covers master frames
[start_frame, start_frame + frame_count) for one preset and is named by a
hash of its parameters, `low/ab/cd/<hash>.mkv`. Older rows may cover a whole
master under any path; a row counts for every grid clip inside its range.

The planner goes wide first: each job picks the preset with the least
material, then the next clip in one seeded shuffle that this preset still
lacks, starting after the clip of the previous job so consecutive jobs
spread across masters. Up to `fanout - 1` other presets that lack the same
clip (least material first) share the decode.
"""

import hashlib
import json
import random
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass

from whoodeo import db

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
    id: int
    title: str
    rung: str
    rel_path: str
    width: int
    height: int
    frames: int


def load_presets(conn, names=None):
    presets = [
        Preset(r["name"], r["codec"], r["ffmpeg_args"], r["frame_ratio_num"], r["frame_ratio_den"], r["description"])
        for r in conn.execute(
            "SELECT name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description "
            "FROM degrade_presets WHERE enabled = 1 ORDER BY name"
        )
    ]
    if names:
        by_name = {p.name: p for p in presets}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise SystemExit("unknown or disabled preset: " + ", ".join(missing))
        presets = [by_name[n] for n in names]
    for preset in presets:
        split_args(preset.args, 4, 4)  # fail early on a broken recipe
    return presets


def load_masters(conn):
    return [
        Master(r["master_id"], r["name"], r["rung"], r["rel_path"], r["width"], r["height"], r["frames"])
        for r in db.list_masters(conn)
        if r["source_enabled"]
    ]


def clip_grid(frames, size):
    """(start, count) of each clip. The last clip takes the rest."""
    n = max(1, frames // size)
    return [(i * size, size if i < n - 1 else frames - i * size) for i in range(n)]


def clip_path(master, start, count, preset):
    key = "|".join([
        master.title, master.rung, str(start), str(count),
        preset.name, preset.args, f"{preset.num}/{preset.den}",
    ])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return f"low/{digest[:2]}/{digest[2:4]}/{digest}.mkv"


def split_args(args, w2, h2):
    """(filter chain, encoder tokens) of a preset. {w2}/{h2} become the low size.

    The chain is mandatory: it must scale the master to exactly w2 x h2.
    """
    tokens = shlex.split(args.replace("{w2}", str(w2)).replace("{h2}", str(h2)))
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
        vf, rest = split_args(preset.args, w2, h2)
        vf = re.sub(r"\[([A-Za-z0-9_]+)\]", rf"[b{i}_\1]", vf)
        if (preset.num, preset.den) == (1, 1):
            rate_args = ["-fps_mode", "passthrough"]
        else:
            on, od = rn * preset.den, rd * preset.num
            vf += f",setpts=N/({on}/{od}*TB)"
            rate_args = ["-r", f"{on}/{od}", "-fps_mode", "cfr"]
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

    def __init__(self, conn, masters, presets, clip_frames, seed, fanout, reencode=False):
        self.masters = {m.id: m for m in masters}
        self.presets = presets
        self.fanout = fanout
        self.reencode = reencode
        self.grid = {m.id: clip_grid(m.frames, clip_frames) for m in masters}
        self.pieces = {}  # (master id, preset) -> [(start, count, rel_path, fresh)]
        names = {p.name: p for p in presets}
        for r in conn.execute("SELECT master_id, preset, start_frame, frame_count, rel_path FROM source_variants"):
            master = self.masters.get(r["master_id"])
            preset = names.get(r["preset"])
            if master is None or preset is None:
                continue
            fresh = r["rel_path"] == clip_path(master, r["start_frame"], r["frame_count"], preset)
            self.pieces.setdefault((master.id, preset.name), []).append(
                (r["start_frame"], r["frame_count"], r["rel_path"], fresh)
            )
        self.order = [(m.id, i) for m in masters for i in range(len(self.grid[m.id]))]
        random.Random(seed).shuffle(self.order)
        self.turn = 0  # next search start in `order`, so jobs do not stick on one clip
        self.planned = set()
        self.material = {p.name: 0 for p in presets}
        for (mid, name), pieces in self.pieces.items():
            self.material[name] += sum(c for s, c, _, fresh in pieces if fresh or not reencode)

    def covered(self, mid, name, start, count):
        return any(
            s <= start and start + count <= s + c and (fresh or not self.reencode)
            for s, c, _, fresh in self.pieces.get((mid, name), [])
        )

    def missing(self, mid, index, name):
        start, count = self.grid[mid][index]
        return (mid, index, name) not in self.planned and not self.covered(mid, name, start, count)

    def remaining(self):
        return sum(1 for mid, i in self.order for p in self.presets if self.missing(mid, i, p.name))

    def next_clip(self, name, start):
        """Next missing clip for `name` in the shuffle, starting at `start` and wrapping."""
        n = len(self.order)
        if n == 0:
            return None
        for k in range(n):
            pos = (start + k) % n
            mid, i = self.order[pos]
            if self.missing(mid, i, name):
                return mid, i, pos
        return None

    def jobs(self):
        """Yield (master, clip index, [presets]) until every clip of every preset exists."""
        while True:
            live = [p for p in self.presets if self.next_clip(p.name, 0) is not None]
            if not live:
                return
            first = min(live, key=lambda p: (self.material[p.name], p.name))
            found = self.next_clip(first.name, self.turn)
            mid, index, pos = found
            others = sorted(
                (p for p in self.presets if p is not first and self.missing(mid, index, p.name)),
                key=lambda p: (self.material[p.name], p.name),
            )
            group = [first, *others][: self.fanout]
            count = self.grid[mid][index][1]
            for p in group:
                self.planned.add((mid, index, p.name))
                self.material[p.name] += count
            self.turn = (pos + 1) % len(self.order)
            yield self.masters[mid], index, group

    def add(self, master, start, count, preset, rel):
        self.pieces.setdefault((master.id, preset.name), []).append((start, count, rel, True))

    def stale_done(self, master, preset):
        """Stale pieces of this master/preset whose grid clips all exist fresh now."""
        done = []
        for piece in self.pieces.get((master.id, preset.name), []):
            s, c, rel, fresh = piece
            if fresh:
                continue
            inside = [(gs, gc) for gs, gc in self.grid[master.id] if s <= gs and gs + gc <= s + c]
            if all(
                any(fs <= gs and gs + gc <= fs + fc for fs, fc, _, f in self.pieces[(master.id, preset.name)] if f)
                for gs, gc in inside
            ):
                done.append(piece)
        return done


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


def run_lows(conn, root, args):
    presets = load_presets(conn, [n for n in (args.presets or "").split(",") if n.strip()])
    masters = load_masters(conn)
    clip_frames = int(db.setting(conn, "clip_frames") or 0)
    if clip_frames < 2 or clip_frames % 12:
        raise SystemExit("settings.clip_frames must be a positive multiple of 12")
    plan = Plan(conn, masters, presets, clip_frames, args.seed, args.fanout, reencode=args.reencode_stale)
    total = plan.remaining()
    print(f"{stamp()} {len(presets)} presets, {len(masters)} masters, clip {clip_frames} frames, "
          f"{total} clip encodes missing, fanout {args.fanout}, seed {args.seed}", flush=True)
    if args.dry_run:
        for n, (master, index, group) in enumerate(plan.jobs()):
            if n >= (args.limit or 20):
                break
            start, count = plan.grid[master.id][index]
            print(f"master {master.id} ({master.rung}) clip {index} [{start}+{count}]  "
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
        start, count = plan.grid[master.id][index]
        path = root / master.rel_path
        t0 = time.monotonic()
        try:
            if master.id not in clocks:
                if len(clocks) > 64:
                    clocks.clear()
                clocks[master.id] = MasterClock(path, master.frames)
            paths = [clip_path(master, start, count, p) for p in group]
            results = encode_clip(root, master, clocks[master.id], start, count, group, paths)
        except (RuntimeError, OSError, ValueError) as exc:
            results = {p.name: str(exc) for p in group}
            paths = [None] * len(group)
        for preset, rel in zip(group, paths):
            error = results[preset.name]
            if error:
                failed += 1
                ok = False
                print(f"{stamp()} FAIL master {master.id} clip {index} {preset.name}: {error}", file=sys.stderr, flush=True)
                continue
            remember(conn, master, preset, start, count, rel)
            plan.add(master, start, count, preset, rel)
            written += (root / rel).stat().st_size
            done += 1
            if args.reencode_stale:
                for piece in plan.stale_done(master, preset):
                    conn.execute(
                        "DELETE FROM source_variants WHERE master_id = ? AND preset = ? AND start_frame = ? AND rel_path = ?",
                        (master.id, preset.name, piece[0], piece[2]),
                    )
                    conn.commit()
                    (root / piece[2]).unlink(missing_ok=True)
                    plan.pieces[(master.id, preset.name)].remove(piece)
                    print(f"{stamp()} replaced {piece[2]}", flush=True)
        elapsed = time.monotonic() - started
        rate = done / elapsed * 3600 if elapsed > 0 else 0
        eta = (total - done - failed) / rate if rate > 0 else 0
        print(f"{stamp()} master {master.id} ({master.rung}) clip {index}  {' '.join(p.name for p in group)}  "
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
    parser.add_argument("--presets", help="comma-separated preset names; default is every enabled preset")
    parser.add_argument("--fanout", type=int, default=5, help="presets encoded from one decode (default 5)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle of the clip order (default 0)")
    parser.add_argument("--max-gb", type=float, default=None, help="stop after writing this many GB")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many jobs (dry run: list this many, default 20)")
    parser.add_argument("--reencode-stale", action="store_true",
                        help="treat rows whose path does not match the current recipe hash as missing; "
                             "a stale file is deleted once its clips exist fresh")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print the first jobs and write nothing")
