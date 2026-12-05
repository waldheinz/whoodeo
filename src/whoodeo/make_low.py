"""Write training videos.

`whoodeo-make-low import` writes a source into the orig folder and records
it in the Whoodeo SQLite database. The rungs are pixel budgets. A source
larger than a rung is encoded down to it, 10-bit 4:4:4 HEVC with a short
closed GOP, so training seeks stay cheap. A source that already sits on a
rung is remuxed as it is: the video bitstream stays, and the audio is
dropped. Smaller rungs are still encoded from that same source. Nothing is
upscaled. The file is <title>.<rung>.mkv. `whoodeo-make-low masters` writes
the rungs that the stored origin files can still supply. A piece rung (1080) is
not written here: the plain command writes one piece of it, half the source
size with a box filter, when a clip of it is first needed (see PieceMaker).

The plain command writes low clips of the masters, breadth first (see
lows.py). `whoodeo-make-low stats` prints the material per preset.
"""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from whoodeo import db, lows
from whoodeo.library import (
    half_size,
    master_path,
    plan_masters,
    picture_size,
)
VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".avi", ".webm"}
MASTER_PIX_FMT = "yuv444p10le"
# No preset: x265 medium. CRF 12 is the quality knob. psy stays at x265's default.
# bframes=0 keeps encode order equal to display order. It does not repair
# timestamps: passthrough copies a duplicate source pts straight through.
X265_PARAMS = (
    "keyint=12:min-keyint=12:open-gop=0:repeat-headers=1:"
    "scenecut=40:bframes=0:aq-mode=1:rc-lookahead=12:"
    "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:"
    "log-level=error"
)
HDR_TRANSFER = {"smpte2084", "arib-std-b67"}
HDR_PRIMARIES = {"bt2020"}
HDR_MATRIX = {"bt2020nc", "bt2020c", "bt2020ncl"}
INTERLACED = {"tt", "bb", "tb", "bt"}


# ffprobe matrix name → colorspace filter `all`/`iall` value.
MATRIX_ALL = {
    "bt709": "bt709",
    "smpte170m": "smpte170m",
    "bt470bg": "bt470bg",
    "bt470m": "bt470m",
    "smpte240m": "smpte240m",
}


def add_db_option(parser):
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Whoodeo SQLite database (default: $WHOODEO_DB or "
             "~/Library/Application Support/Whoodeo/whoodeo.sqlite)",
    )


def open_store(args):
    """Open the database and resolve orig/, low/, and the data root."""
    conn = db.connect(args.db)
    root = db.dataset_root(conn)
    orig = Path(args.orig).expanduser() if args.orig else root / "orig"
    orig = orig.resolve() if orig.exists() else orig
    low = None
    if hasattr(args, "low"):
        low = Path(args.low).expanduser() if args.low else root / "low"
        if low.exists():
            low = low.resolve()
    return conn, root, orig, low


FFMPEG = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error"]


def run_ffmpeg(command, label=None):
    """Run ffmpeg without a status line. Report stderr only on failure."""
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        parts = [f"{label}: ffmpeg failed" if label else "ffmpeg failed"]
        err = (result.stderr or "").strip()
        out = (result.stdout or "").strip()
        if err:
            parts.append(err)
        elif out:
            parts.append(out)
        print("\n".join(parts), file=sys.stderr)
    return result


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


class FilmProgress:
    """A compact progress bar over films/masters that still need work."""

    def __init__(self, total, skipped=0, stream=None):
        self.total = total
        self.skipped = skipped
        self.done = 0
        self.started = time.monotonic()
        self.stream = stream if stream is not None else sys.stderr
        self.tty = self.stream.isatty()
        self._current = ""
        self._jobs = 0
        self._drawn = False
        self._closed = False

    def start_item(self, name, jobs=0):
        if self._closed:
            return
        self._current = name
        self._jobs = jobs
        self._render()

    def advance(self):
        if self._closed:
            return
        self.done += 1
        if self.done >= self.total:
            self._current = ""
            self._jobs = 0
        self._render()

    def clear_line(self):
        if self.tty and self._drawn and not self._closed:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
            self._drawn = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.total == 0:
            if self.skipped:
                self._write(f"nothing to do ({self.skipped} already done)", newline=True)
            elif self.tty and self._drawn:
                self.stream.write("\r\x1b[2K")
                self.stream.flush()
                self._drawn = False
            return
        self._current = ""
        self._jobs = 0
        self._render()
        if self.tty:
            self.stream.write("\n")
            self.stream.flush()
            self._drawn = False

    def _render(self, final=False):
        self._write(self._line(), newline=not self.tty)

    def _write(self, line, newline=False):
        if self.tty:
            self.stream.write("\r\x1b[2K" + line)
            if newline:
                self.stream.write("\n")
                self._drawn = False
            else:
                self._drawn = True
        else:
            self.stream.write(line + "\n")
            self._drawn = False
        self.stream.flush()

    def _line(self):
        width = max(40, shutil.get_terminal_size((80, 24)).columns)
        total = self.total
        frac = 1.0 if not total else min(max(self.done, 0) / total, 1.0)
        pct = 100 if not total else int(frac * 100)
        elapsed = time.monotonic() - self.started
        bar_w = 12
        filled = bar_w if not total else min(bar_w, int(bar_w * frac))
        bar = "[" + "#" * filled + "-" * (bar_w - filled) + "]"
        prefix = f"{bar}  {self.done}/{total}  {pct}%  {_format_duration(elapsed)} elapsed"
        if self.done >= 1 and self.done < total:
            eta = (elapsed / self.done) * (total - self.done)
            prefix += f"  {_format_duration(eta)} eta"
        if self.skipped:
            prefix += f"  {self.skipped} skipped"
        name = self._current
        jobs = ""
        if name and self._jobs:
            jobs = f"  {self._jobs} var" if self._jobs == 1 else f"  {self._jobs} vars"
        if name:
            room = width - len(prefix) - len(jobs) - 2
            if room < 4:
                jobs = ""
                room = width - len(prefix) - 2
            if room < 4:
                name = ""
            elif len(name) > room:
                name = "…" + name[-(room - 1):]
        suffix = f"  {name}{jobs}" if name else ""
        return (prefix + suffix)[:width]


class _BarAwareStderr:
    """Clear the progress bar before other stderr output, then redraw."""

    def __init__(self, wrapped, get_progress):
        self._wrapped = wrapped
        self._get_progress = get_progress

    def write(self, data):
        progress = self._get_progress()
        if progress is not None:
            progress.clear_line()
        written = self._wrapped.write(data)
        if progress is not None and not progress._closed and str(data).endswith("\n"):
            progress._render()
        return written

    def flush(self):
        return self._wrapped.flush()

    def isatty(self):
        return self._wrapped.isatty()

    def fileno(self):
        return self._wrapped.fileno()

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


_ACTIVE_PROGRESS = None
_REAL_STDERR = sys.stderr


def _current_progress():
    return _ACTIVE_PROGRESS


def begin_progress(total, skipped=0):
    """Install a film progress bar on stderr. Return the bar."""
    global _ACTIVE_PROGRESS
    progress = FilmProgress(total, skipped=skipped, stream=_REAL_STDERR)
    _ACTIVE_PROGRESS = progress
    if not isinstance(sys.stderr, _BarAwareStderr):
        sys.stderr = _BarAwareStderr(_REAL_STDERR, _current_progress)
    return progress


def end_progress():
    """Close the bar and restore stderr."""
    global _ACTIVE_PROGRESS
    progress = _ACTIVE_PROGRESS
    _ACTIVE_PROGRESS = None
    if isinstance(sys.stderr, _BarAwareStderr):
        sys.stderr = _REAL_STDERR
    if progress is not None:
        progress.close()


def say(message, verbose=True):
    if verbose:
        print(message, flush=True)


def run_probe(args):
    result = subprocess.run(
        ["ffprobe", "-v", "error", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def size_of(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0",
        str(path),
    ])
    if not text or "," not in text:
        raise RuntimeError(f"no video size: {path}")
    width, height = text.split(",", 1)
    return int(width), int(height)


def sample_aspect(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "stream=sample_aspect_ratio",
        "-of", "csv=p=0",
        str(path),
    ])
    if not text or text == "N/A":
        return None
    return text


def square_pixels(sar):
    if sar is None:
        return True
    if ":" not in sar:
        return False
    num, den = sar.split(":", 1)
    try:
        width, height = int(num), int(den)
    except ValueError:
        return False
    return width > 0 and height > 0 and width == height


def packets_of(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-count_packets",
        "-show_entries", "stream=nb_read_packets",
        "-of", "csv=p=0",
        str(path),
    ])
    if not text:
        raise RuntimeError(f"no packet count: {path}")
    return int(text)


def header_frame_count(path):
    """Frame count from the container header (nb_frames or duration * rate).

    This does not read every packet, so it is safe to use while planning work
    over a network disk. Returns None when the header has no usable count.
    """
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,duration,r_frame_rate,avg_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ])
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    stream = (payload.get("streams") or [{}])[0]
    nb = stream.get("nb_frames")
    if nb not in (None, "N/A", ""):
        try:
            value = int(nb)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    duration = stream.get("duration")
    if duration in (None, "N/A", ""):
        duration = (payload.get("format") or {}).get("duration")
    rate = stream.get("r_frame_rate") or stream.get("avg_frame_rate")
    try:
        duration = float(duration)
        rate = str(rate)
        if "/" in rate:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den)
        else:
            fps = float(rate)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if duration <= 0 or fps <= 0:
        return None
    return int(round(duration * fps))


def has_audio(path):
    text = run_probe([
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(path),
    ])
    return bool(text)


def probe_video(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,sample_aspect_ratio,"
        "field_order,color_space,color_transfer,color_primaries,color_range,"
        "has_b_frames",
        "-of", "json",
        str(path),
    ])
    if not text:
        raise RuntimeError(f"no video stream: {path}")
    payload = json.loads(text)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream: {path}")
    return streams[0]


def stream_text(stream, key):
    value = stream.get(key)
    if value is None:
        return ""
    text = str(value).strip()
    if text in {"N/A", "unknown", "unspecified", "none"}:
        return ""
    return text


def sar_factors(sar):
    if not sar:
        return 1, 1
    if ":" not in sar:
        return None
    num, den = sar.split(":", 1)
    try:
        num, den = int(num), int(den)
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    return num, den


def input_matrix(color_space):
    if not color_space:
        return "bt709"
    return MATRIX_ALL.get(color_space)


def master_filter(width, height, matrix, color_range, scale_flags="lanczos"):
    irange = "pc" if color_range in {"pc", "jpeg"} else "tv"
    fast = "1" if matrix == "bt709" else "0"
    # setpts numbers frames in display order. A source can name two pictures
    # with one timestamp; passthrough would keep that, and mpeg4 then refuses it.
    return (
        "setpts=N/(FRAME_RATE*TB),"
        f"colorspace=iall={matrix}:all=bt709:irange={irange}:range=tv:"
        f"format=yuv444p12:dither=none:fast={fast},"
        f"scale={width}:{height}:flags={scale_flags}+accurate_rnd+full_chroma_int+full_chroma_inp:"
        "sws_dither=none,setsar=1,format=yuv444p10le,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )


def _ratio(text):
    if not text or "/" not in text:
        return None
    num, den = text.split("/", 1)
    try:
        num, den = int(num), int(den)
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    return num, den


def video_timing(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,time_base",
        "-of", "json",
        str(path),
    ])
    if not text:
        raise RuntimeError(f"no video timing: {path}")
    streams = json.loads(text).get("streams") or []
    if not streams:
        raise RuntimeError(f"no video timing: {path}")
    rate = _ratio(str(streams[0].get("r_frame_rate") or ""))
    base = _ratio(str(streams[0].get("time_base") or ""))
    if rate is None or base is None:
        raise RuntimeError(f"no frame rate: {path}")
    return rate, base


def packet_pts(path):
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "packet=pts",
        "-of", "csv=p=0",
        str(path),
    ])
    if not text:
        raise RuntimeError(f"no timestamps: {path}")
    pts = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line == "N/A":
            raise RuntimeError(f"missing timestamp: {path}")
        pts.append(int(line))
    if not pts:
        raise RuntimeError(f"no timestamps: {path}")
    return pts


def packet_times(path):
    """Presentation and decode timestamps for each video packet, in file order."""
    text = run_probe([
        "-select_streams", "v:0",
        "-show_entries", "packet=pts,dts",
        "-of", "csv=p=0",
        str(path),
    ])
    if not text:
        raise RuntimeError(f"no timestamps: {path}")
    times = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 2 or parts[0] in {"", "N/A"}:
            raise RuntimeError(f"missing timestamp: {path}")
        # Matroska does not store the leading negative decode timestamps.
        # Those packets come back without a DTS; a later hole is a broken file.
        dts = None if parts[1] in {"", "N/A"} else int(parts[1])
        times.append((int(parts[0]), dts))
    if not times:
        raise RuntimeError(f"no timestamps: {path}")
    return times


def frame_tick(pts, rate, base):
    """Nearest frame index at this rate. base is the timestamp timebase."""
    rate_num, rate_den = rate
    tb_num, tb_den = base
    return (pts * tb_num * rate_num + (tb_den * rate_den) // 2) // (tb_den * rate_den)


def timestamp_problem(path):
    """None when each next packet is a later frame tick.

    mpeg4 turns the master timestamps into one tick per frame. Two packets on
    the same tick fail the encode. Packet order is display order for these
    masters because the import writes no B-frames.
    """
    rate, base = video_timing(path)
    pts = packet_pts(path)
    if any(b < a for a, b in zip(pts, pts[1:])):
        return "timestamps go backwards"
    last = None
    for value in pts:
        tick = frame_tick(value, rate, base)
        if last is not None and tick <= last:
            return "two frames share one timestamp"
        last = tick
    return None


def restamp_timestamps(src, dst):
    """Stream-copy src to dst on a constant frame-rate grid. Return an error or None.

    setts numbers packets in file order. That matches display order while
    timestamps never run backwards, which is true for a master without B-frames.
    """
    rate, base = video_timing(src)
    pts = packet_pts(src)
    if any(b < a for a, b in zip(pts, pts[1:])):
        return "timestamps go backwards"
    rate_num, rate_den = rate
    tb_num, tb_den = base
    expr = f"floor(N*{rate_den}*{tb_den}/({rate_num}*{tb_num})+0.5)"
    dst.unlink(missing_ok=True)
    result = run_ffmpeg(
        [
            *FFMPEG, "-y",
            "-i", str(src),
            "-map", "0:v:0", "-an", "-c", "copy",
            "-bsf:v", f"setts=pts={expr}:dts={expr}",
            str(dst),
        ],
        src.name,
    )
    if result.returncode != 0:
        dst.unlink(missing_ok=True)
        err = (result.stderr or "").strip()
        return f"restamp failed ({err})" if err else "restamp failed"
    if packets_of(dst) != len(pts):
        dst.unlink(missing_ok=True)
        return "restamp changed the frame count"
    problem = timestamp_problem(dst)
    if problem:
        dst.unlink(missing_ok=True)
        return problem
    return None


def time_order_problem(times, rate, base, delay):
    """None when display ticks advance and packet DTS strictly increases.

    PTS is checked in presentation order. A source with B-frames stores a
    later picture before an earlier one, so packet PTS may step backwards
    while the display time still advances. Matroska leaves the leading
    decode timestamps empty, at most `delay` of them (the reorder delay).
    """
    last = None
    for value in sorted(item[0] for item in times):
        tick = frame_tick(value, rate, base)
        if last is not None and tick <= last:
            return "two frames share one timestamp"
        last = tick
    seen = False
    leading = 0
    prev = None
    for _pts, dts in times:
        if dts is None:
            if seen or leading >= delay:
                return "missing timestamp"
            leading += 1
            continue
        seen = True
        if prev is not None and dts <= prev:
            return "dts does not increase"
        prev = dts
    return None


def b_frame_delay(path):
    """Reorder delay. Unknown or unreadable counts as B-frames, so no restamp."""
    try:
        delay = int(probe_video(path).get("has_b_frames") or 0)
    except (TypeError, ValueError):
        return 1
    if delay < 0:
        return 1
    return delay


def settle_remux_time(path, label, verbose=True):
    """Accept path, or restamp it when packet order is display order.

    setts numbers packets in file order. That is wrong once B-frames have
    stored a later picture first, and it is wrong when PTS already runs
    backwards. Those files are left untouched and rejected.
    """
    rate, base = video_timing(path)
    times = packet_times(path)
    delay = b_frame_delay(path)
    err = time_order_problem(times, rate, base, delay)
    if err is None:
        return None
    pts = [item[0] for item in times]
    backwards = any(b < a for a, b in zip(pts, pts[1:]))
    # setts follows file order. Only a colliding display clock with no
    # B-frames and no backwards PTS can be renumbered that way.
    if err != "two frames share one timestamp" or delay != 0 or backwards:
        return err
    say(f"{label}: {err}; restamping timestamps", verbose)
    stamped = path.with_name(f"{path.stem}.stamped{path.suffix}")
    restamp_error = restamp_timestamps(path, stamped)
    if restamp_error:
        stamped.unlink(missing_ok=True)
        return restamp_error
    stamped.replace(path)
    rate, base = video_timing(path)
    return time_order_problem(packet_times(path), rate, base, b_frame_delay(path))


def remux_problem(path, source, packets):
    """None when the remux kept the picture and dropped the audio."""
    stream = probe_video(path)
    if stream.get("codec_name") != source.get("codec_name"):
        return f"codec is {stream.get('codec_name')}"
    width = int(source.get("width") or 0)
    height = int(source.get("height") or 0)
    if int(stream.get("width") or 0) != width or int(stream.get("height") or 0) != height:
        return (
            f"output is {stream.get('width')}x{stream.get('height')}, "
            f"expected {width}x{height}"
        )
    pix = source.get("pix_fmt")
    if stream.get("pix_fmt") != pix:
        return f"pixel format is {stream.get('pix_fmt')}, expected {pix}"
    out_packets = packets_of(path)
    if out_packets != packets:
        return f"{packets} input frames, {out_packets} output frames"
    if has_audio(path):
        return "output still has audio"
    return None


def master_problem(path, width, height, packets):
    stream = probe_video(path)
    if stream.get("codec_name") != "hevc":
        return f"codec is {stream.get('codec_name')}"
    if int(stream.get("width") or 0) != width or int(stream.get("height") or 0) != height:
        return f"output is {stream.get('width')}x{stream.get('height')}, expected {width}x{height}"
    if stream.get("pix_fmt") != MASTER_PIX_FMT:
        return f"pixel format is {stream.get('pix_fmt')}, expected {MASTER_PIX_FMT}"
    sar = stream_text(stream, "sample_aspect_ratio") or None
    if not square_pixels(sar):
        return f"sample aspect ratio {sar}"
    tags = {
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
        "color_range": "tv",
    }
    for key, want in tags.items():
        got = stream_text(stream, key)
        if got != want:
            return f"{key} is {got or 'unset'}, expected {want}"
    out_packets = packets_of(path)
    if out_packets != packets:
        return f"{packets} input frames, {out_packets} output frames"
    if has_audio(path):
        return "output still has audio"
    return timestamp_problem(path)


def encode_master(
    src, label, out, stream, in_packets, width, height, matrix_name, out_w, out_h,
    verbose=True, seek=None, scale_flags="lanczos",
):
    """Encode src to a 10-bit 4:4:4 HEVC master at out_w by out_h.

    With `seek` (seconds) the master starts there and holds in_packets frames: a piece."""
    matrix = input_matrix(matrix_name)
    if matrix is None:
        print(f"{label}: unsupported color matrix {matrix_name}", file=sys.stderr)
        return None
    tmp = out.with_name(f"{out.stem}.partial{out.suffix}")
    tmp.unlink(missing_ok=True)
    say(
        f"import {label}  {width}x{height} -> {out_w}x{out_h}  {MASTER_PIX_FMT} crf 12",
        verbose,
    )
    command = [
        *FFMPEG,
        *(["-ss", f"{seek:.6f}"] if seek is not None else []),
        "-i", str(src),
        "-map", "0:v:0", "-an",
        "-vf", master_filter(out_w, out_h, matrix, stream_text(stream, "color_range"), scale_flags),
        *(["-frames:v", str(in_packets)] if seek is not None else []),
        "-c:v", "libx265",
        "-profile:v", "main444-10",
        "-pix_fmt", MASTER_PIX_FMT,
        "-crf", "12",
        "-fps_mode", "passthrough",
        "-x265-params", X265_PARAMS,
        str(tmp),
    ]
    result = run_ffmpeg(command, label)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return None
    try:
        problem = timestamp_problem(tmp)
        if problem:
            say(f"{label}: {problem}; restamping timestamps", verbose)
            stamped = tmp.with_name(f"{tmp.stem}.stamped{tmp.suffix}")
            restamp_error = restamp_timestamps(tmp, stamped)
            if restamp_error:
                tmp.unlink(missing_ok=True)
                stamped.unlink(missing_ok=True)
                print(f"{label}: {restamp_error}", file=sys.stderr)
                return None
            stamped.replace(tmp)
        problem = master_problem(tmp, out_w, out_h, in_packets)
    except (RuntimeError, json.JSONDecodeError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"{label}: {exc}", file=sys.stderr)
        return None
    if problem:
        tmp.unlink(missing_ok=True)
        print(f"{label}: {problem}", file=sys.stderr)
        return None
    tmp.replace(out)
    say(f"wrote {out}  {out_w}x{out_h}  {in_packets} frames", verbose)
    return out.name


def remux_master(src, label, out, stream, in_packets, width, height, verbose=True):
    """Copy the video bitstream into orig and drop the audio."""
    tmp = out.with_name(f"{out.stem}.partial{out.suffix}")
    tmp.unlink(missing_ok=True)
    say(f"import {label}  {width}x{height}  remux", verbose)
    command = [
        *FFMPEG,
        "-i", str(src),
        "-map", "0:v:0", "-an", "-c", "copy",
        str(tmp),
    ]
    result = run_ffmpeg(command, label)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return None
    try:
        problem = remux_problem(tmp, stream, in_packets)
        if problem is None:
            problem = settle_remux_time(tmp, label, verbose=verbose)
            if problem is None:
                problem = remux_problem(tmp, stream, in_packets)
    except (RuntimeError, json.JSONDecodeError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"{label}: {exc}", file=sys.stderr)
        return None
    if problem:
        tmp.unlink(missing_ok=True)
        print(f"{label}: {problem}", file=sys.stderr)
        return None
    tmp.replace(out)
    say(f"wrote {out}  {width}x{height}  {in_packets} frames", verbose)
    return out.name


def display_size(width, height, sar):
    """Square-pixel display size. None when the sample aspect ratio is unreadable."""
    factors = sar_factors(sar)
    if factors is None:
        return None
    num, den = factors
    return width * num / den, float(height)


def inspect_source(src):
    """Probe a source header. Return a dict, or None when the file cannot be a master.

    The packet count stays unset. Counting reads every packet, so it waits
    until a missing master is written.
    """
    label = src.name
    try:
        stream = probe_video(src)
    except (RuntimeError, json.JSONDecodeError) as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return None
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width < 2 or height < 2:
        print(f"{label}: no video size", file=sys.stderr)
        return None
    field_order = stream_text(stream, "field_order")
    if field_order in INTERLACED:
        print(f"{label}: interlaced ({field_order})", file=sys.stderr)
        return None
    transfer = stream_text(stream, "color_transfer")
    primaries = stream_text(stream, "color_primaries")
    matrix_name = stream_text(stream, "color_space")
    if transfer in HDR_TRANSFER or primaries in HDR_PRIMARIES or matrix_name in HDR_MATRIX:
        print(f"{label}: HDR or wide-gamut source", file=sys.stderr)
        return None
    sar = stream_text(stream, "sample_aspect_ratio")
    size = display_size(width, height, sar)
    if size is None:
        print(f"{label}: bad sample aspect ratio {sar or 'unset'}", file=sys.stderr)
        return None
    return {
        "stream": stream,
        "width": width,
        "height": height,
        "matrix": matrix_name,
        "display": size,
    }


def source_packets(src, probed):
    """Packet count of this origin. The first missing master pays for the read."""
    cached = probed.get("packets")
    if cached is None:
        cached = packets_of(src)
        probed["packets"] = cached
    return cached

def check_frames(conn, title, frames):
    """Refuse a frame count that disagrees with the database."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise RuntimeError(f"{title}: bad frame count {frames!r}")
    row = conn.execute("SELECT frames FROM sources WHERE name = ?", (title,)).fetchone()
    if row is not None and row["frames"] is not None and row["frames"] != frames:
        raise RuntimeError(f"{title}: {frames} frames, database says {row['frames']}")


def source_record(conn, title):
    return conn.execute(
        "SELECT id, name, frames, origin_path, enabled FROM sources WHERE name = ?",
        (title,),
    ).fetchone()


def remember_master(conn, title, rung, path, frames, origin_path=None):
    """Record a whole-film master (start 0, its own frame count)."""
    width, height = picture_size(path)
    check_frames(conn, title, frames)
    source_id = db.remember_source(conn, title, origin_path=origin_path, frames=frames)
    db.remember_master(conn, source_id, rung, "orig/" + master_path(title, rung), width, height, 0, frames)
    conn.commit()


def produce_planned(src, title, planned, probed, orig_dir, force, conn, dry_run=False, verbose=True):
    """Write the planned masters that are missing. Return (filenames, failed).

    `dry_run` prints the master line and writes nothing. A file that is
    already present is reported as ready either way.
    """
    failed = False
    names = []
    if dry_run:
        for rung, out_w, out_h, kind in planned:
            name = master_path(title, rung)
            out = orig_dir / name
            if out.exists() and not force:
                names.append(name)
                continue
            if kind == "encode":
                if input_matrix(probed["matrix"]) is None:
                    print(
                        f"{name}: unsupported color matrix {probed['matrix']}",
                        file=sys.stderr,
                    )
                    failed = True
                    continue
                print(
                    f"import {name}  {probed['width']}x{probed['height']} -> "
                    f"{out_w}x{out_h}  {MASTER_PIX_FMT} crf 12",
                    flush=True,
                )
            else:
                print(
                    f"import {name}  {probed['width']}x{probed['height']}  remux",
                    flush=True,
                )
            names.append(name)
        return names, failed
    for rung, out_w, out_h, kind in planned:
        name = master_path(title, rung)
        out = orig_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not force:
            say(f"keep {name}", verbose)
            row = conn.execute(
                "SELECT m.id FROM source_masters m "
                "JOIN sources s ON s.id = m.source_id "
                "WHERE s.name = ? AND m.rung = ?",
                (title, rung),
            ).fetchone()
            if row is None:
                try:
                    frames = packets_of(out)
                    remember_master(conn, title, rung, out, frames)
                except RuntimeError as exc:
                    print(f"{name}: {exc}", file=sys.stderr)
                    failed = True
                    continue
            names.append(name)
            continue
        try:
            frames = source_packets(src, probed)
            check_frames(conn, title, frames)
        except RuntimeError as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = True
            continue
        if kind == "encode":
            wrote = encode_master(
                src, name, out, probed["stream"], frames,
                probed["width"], probed["height"], probed["matrix"], out_w, out_h,
                verbose=verbose,
            )
        else:
            wrote = remux_master(
                src, name, out, probed["stream"], frames,
                probed["width"], probed["height"],
                verbose=verbose,
            )
        if wrote is None:
            failed = True
            continue
        try:
            origin = str(src.resolve()) if src is not None else None
            remember_master(conn, title, rung, out, frames, origin_path=origin)
        except RuntimeError as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = True
            continue
        names.append(name)
    return names, failed


def masters_to_write(orig_dir, title, planned, force):
    """Planned rungs whose master file is missing, or every rung when forcing."""
    if force:
        return [item[0] for item in planned]
    return [
        item[0] for item in planned
        if not (orig_dir / master_path(title, item[0])).exists()
    ]


def prepare_import(src, orig_dir, rungs, conn, dry_run=False, force=False):
    """Record src as the title's origin. Return (title, planned, probed), or None.

    `dry_run` leaves the database untouched. The source packet count runs only
    when a master will be written, and a frame mismatch is refused then.
    """
    label = src.name
    if src.suffix.lower() not in VIDEO_EXTS:
        print(f"skip {label}: train does not read this extension", file=sys.stderr)
        return None
    if not src.is_file():
        print(f"no video: {src}", file=sys.stderr)
        return None
    if src.parent == orig_dir:
        print(f"{src} is already in {orig_dir}", file=sys.stderr)
        return None
    probed = inspect_source(src)
    if probed is None:
        return None
    planned = plan_masters(*probed["display"], rungs)
    if not planned:
        print(f"{label}: no master rung", file=sys.stderr)
        return None
    title = src.stem
    if dry_run:
        return title, planned, probed
    if masters_to_write(orig_dir, title, planned, force):
        try:
            frames = source_packets(src, probed)
            check_frames(conn, title, frames)
        except RuntimeError as exc:
            print(f"{label}: {exc}", file=sys.stderr)
            return None
    origin = str(src.resolve())
    frames = probed.get("packets")
    if frames is None:
        existing = source_record(conn, title)
        if existing is not None:
            frames = existing["frames"]
    try:
        db.remember_source(conn, title, origin_path=origin, frames=frames)
        conn.commit()
    except RuntimeError as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return None
    return title, planned, probed



def parse_import_args(argv):
    parser = argparse.ArgumentParser(
        prog="whoodeo-make-low import",
        description="write sources into orig, one file per database rung. "
        "A source larger than a rung is encoded down to it. A source that "
        "already sits on a rung is remuxed. Low clips come from the plain command.",
    )
    add_db_option(parser)
    parser.add_argument("-o", "--orig", type=Path, default=None, help="master videos (default: dataset_root/orig from the database)")
    parser.add_argument("-f", "--force", action="store_true", help="replace an existing master")
    parser.add_argument("-n", "--dry-run", action="store_true", help="list each encode or remux that would be written, and write nothing")
    parser.add_argument("videos", nargs="+", help="source videos to write into orig")
    return parser.parse_args(argv)


def import_main(argv):
    args = parse_import_args(argv)
    conn, root, orig_dir, _ = open_store(args)
    try:
        if not args.dry_run:
            orig_dir.mkdir(parents=True, exist_ok=True)
        rungs = db.load_rungs(conn)
        failed = False
        prepared_list = []
        for name in args.videos:
            src = Path(name).expanduser().resolve()
            prepared = prepare_import(src, orig_dir, rungs, conn, dry_run=args.dry_run, force=args.force)
            if prepared is None:
                failed = True
                continue
            prepared_list.append((src, *prepared))
        if not args.dry_run:
            begin_progress(len(prepared_list))
        try:
            for src, title, planned, probed in prepared_list:
                if _ACTIVE_PROGRESS is not None:
                    _ACTIVE_PROGRESS.start_item(src.name)
                _names, one_failed = produce_planned(
                    src, title, planned, probed, orig_dir, args.force, conn,
                    dry_run=args.dry_run, verbose=args.dry_run,
                )
                failed = failed or one_failed
                if _ACTIVE_PROGRESS is not None:
                    _ACTIVE_PROGRESS.advance()
        finally:
            end_progress()
        if failed:
            raise SystemExit(1)
    finally:
        conn.close()


def parse_masters_args(argv):
    parser = argparse.ArgumentParser(
        prog="whoodeo-make-low masters",
        description="write every rung that the stored origin file of an enabled title can still supply",
    )
    add_db_option(parser)
    parser.add_argument("-o", "--orig", type=Path, default=None, help="master videos (default: dataset_root/orig from the database)")
    parser.add_argument("-n", "--dry-run", action="store_true", help="list each encode or remux that would be written, and write nothing")
    return parser.parse_args(argv)


def masters_main(argv):
    args = parse_masters_args(argv)
    conn, root, orig_dir, _ = open_store(args)
    try:
        rungs = db.load_rungs(conn)
        failed = False
        titles = conn.execute(
            "SELECT name, origin_path FROM sources WHERE enabled = 1 AND origin_path IS NOT NULL ORDER BY name"
        ).fetchall()
        for row in titles:
            src = Path(row["origin_path"])
            if not src.is_file():
                continue
            probed = inspect_source(src)
            if probed is None:
                failed = True
                continue
            planned = plan_masters(*probed["display"], rungs)
            _names, one_failed = produce_planned(
                src, row["name"], planned, probed, orig_dir, False, conn,
                dry_run=args.dry_run, verbose=True,
            )
            failed = failed or one_failed
        if failed:
            raise SystemExit(1)
    finally:
        conn.close()


class PieceMaker:
    """Writes piece masters on demand for lows.run_lows.

    A piece rung is half the source size (box filter, 10-bit 4:4:4 HEVC like
    every master), cut on a fixed grid. Each origin is probed once per run;
    a source whose half picture is not larger than the biggest budget rung,
    or whose origin file is missing, gets no pieces in this run.
    """

    def __init__(self, conn, root, rungs):
        self.conn = conn
        self.root = root
        self.rungs = rungs
        self.origins = {}  # source id -> {"probed", "size", "clock"} or None

    def usable(self, master):
        """True when the piece can be written. Sets its target size."""
        if master.source_id not in self.origins:
            self.origins[master.source_id] = self._probe(master)
        entry = self.origins[master.source_id]
        if entry is None:
            return False
        master.width, master.height = entry["size"]
        return True

    def _probe(self, master):
        src = Path(master.origin)
        if not src.is_file():
            print(f"{master.title}: origin file is missing, no {master.rung} pieces this run", file=sys.stderr)
            return None
        probed = inspect_source(src)
        if probed is None:
            return None
        size = half_size(*probed["display"], self.rungs)
        if size is None:
            return None
        return {"probed": probed, "size": size, "clock": None}

    def write(self, master):
        """Encode the piece from its origin and record it. Sets id, width, height."""
        entry = self.origins[master.source_id]
        src = Path(master.origin)
        out = self.root / master.rel_path
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            got = packets_of(out)
            if got != master.frames:
                raise RuntimeError(f"{out.name}: existing file has {got} frames, expected {master.frames}")
        else:
            if entry["clock"] is None:
                entry["clock"] = lows.MasterClock(src, master.origin_frames)
            probed = entry["probed"]
            wrote = encode_master(
                src, out.name, out, probed["stream"], master.frames,
                probed["width"], probed["height"], probed["matrix"], master.width, master.height,
                verbose=False, seek=entry["clock"].seconds(master.start), scale_flags="area",
            )
            if wrote is None:
                raise RuntimeError(f"{out.name}: piece not written")
        master.width, master.height = picture_size(out)
        master.id = db.remember_master(
            self.conn, master.source_id, master.rung, master.rel_path,
            master.width, master.height, master.start, master.frames,
        )
        self.conn.commit()


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="encode low clips of the database masters, breadth first. "
        "`whoodeo-make-low import` writes sources into orig, "
        "`whoodeo-make-low masters` fills missing rungs from the stored origins, "
        "`whoodeo-make-low stats` prints the material per preset",
    )
    add_db_option(parser)
    lows.add_low_options(parser)
    return parser.parse_args(argv)


def _interrupt(signum, frame):
    # subprocess.run kills its ffmpeg child when an exception escapes, so a plain kill of make-low ends it too.
    raise KeyboardInterrupt


def main(argv=None):
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "import":
        import_main(argv[1:])
        return
    if argv and argv[0] == "masters":
        masters_main(argv[1:])
        return
    if argv and argv[0] == "stats":
        parser = argparse.ArgumentParser(prog="whoodeo-make-low stats", description="material per preset")
        add_db_option(parser)
        conn = db.connect(parser.parse_args(argv[1:]).db)
        try:
            sys.stdout.write(lows.stats(conn))
        finally:
            conn.close()
        return
    args = parse_args(argv)
    conn = db.connect(args.db)
    try:
        root = db.dataset_root(conn)
        ok = lows.run_lows(conn, root, args, PieceMaker(conn, root, db.load_rungs(conn)))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130)
    finally:
        conn.close()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
