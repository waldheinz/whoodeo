"""The master catalog as the piece writer sees it.

A master is a whole film (budget rungs) or one piece of it (a piece rung such
as 1080: half the source size, on a grid of `piece_frames`, the last piece takes
the rest). `unwritten_pieces` lists the pieces no master row has yet, for every
enabled source with an origin file; `make_low.PieceMaker` writes them.
`MasterClock` turns a source frame number into a seek time.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from whoodeo import db
from whoodeo.library import master_path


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


def piece_grid(frames, size):
    """(start, count) of each piece of a source of `frames` frames. The last piece takes the rest."""
    n = max(1, frames // size)
    return [(i * size, size if i < n - 1 else frames - i * size) for i in range(n)]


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
            for start, count in piece_grid(s["frames"], rung.piece_frames):
                if (s["id"], rung.name, start) not in have:
                    rel = "orig/" + master_path(s["name"], rung.name, start)
                    pieces.append(Master(None, s["id"], s["name"], rung.name, rel, 0, 0, count, start,
                                         s["origin_path"], s["frames"]))
    return pieces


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
