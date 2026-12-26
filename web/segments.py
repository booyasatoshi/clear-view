"""Read-only playback grants for the published video checkpoints.

The caller validates Host, Origin and peer before serve(). No URL text is
ever used as a path. Original playback uses sendfile without decoding.
An explicit HEAD on compat_url requests a temporary software H.264 copy.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

_TTL = 1800
_MAX_PROXY = 256 * 1024 * 1024
_ENV = {
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
_lock = threading.Lock()
_grants = OrderedDict()
_streams = threading.BoundedSemaphore(4)
_busy = None
_cached = None
_failed = None


def _signature(fd):
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode) or not s.st_size:
        raise ValueError("Invalid checkpoint")
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size


def _open(root, part, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW
    folder = os.open(root, flags | os.O_DIRECTORY)
    try:
        sub = os.open(f"Part-{part}", flags | os.O_DIRECTORY, dir_fd=folder)
        try:
            fd = os.open(name, flags | os.O_NONBLOCK, dir_fd=sub)
        finally:
            os.close(sub)
    finally:
        os.close(folder)
    return os.fdopen(fd, "rb", buffering=0)


@dataclass(frozen=True)
class _Grant:
    root: Path
    num: int
    den: int
    part: int
    stem: str
    frames: int
    video: tuple
    receipt: tuple
    digest: str

    def original(self):
        with _open(self.root, self.part, self.stem + ".json") as receipt:
            if _signature(receipt.fileno()) != self.receipt:
                raise ValueError("Changed receipt")
        f = _open(self.root, self.part, self.stem + ".mp4")
        try:
            if _signature(f.fileno()) != self.video:
                raise ValueError("Changed checkpoint")
            return f
        except Exception:
            f.close()
            raise


def latest(rows, root, rate):
    """Called only with contiguous checkpoint_rows in frame order."""
    if not rows:
        return None
    try:
        row = rows[-1]
        part, a, b = row["part"], row["start"], row["end"]
        if any(type(x) is not int for x in (part, a, b)) or part != 1 or not 0 <= a < b <= a + 240:
            return None
        stem = f"{a:09}-{b:09}"
        with _open(root, part, stem + ".json") as note:
            receipt = _signature(note.fileno())
            if receipt[-1] > 65536:
                return None
            data = json.loads(note.read(65536))
        with _open(root, part, stem + ".mp4") as f:
            video = _signature(f.fileno())
        digest = data["sha256"]
        if (
            not re.fullmatch("[0-9a-f]{64}", digest)
            or data["start"] != a
            or data["end"] != b
            or not video[-1] == data["bytes"] == row["bytes"]
        ):
            return None
    except (OSError, KeyError, TypeError, ValueError):
        return None
    grant = _Grant(
        root, rate.numerator, rate.denominator, part, stem, b - a, video, receipt, digest
    )
    filename = f"Clear-View-{stem}-2160p.mp4"
    prefix = f"/api/segment/{digest}/"
    url, compat = prefix + filename, prefix + filename[:-4] + "-H264.mp4"
    now = time.monotonic()
    with _lock:
        for key in list(_grants):
            if _grants[key][0] <= now:
                _grants.pop(key)
        for key, proxy in ((url, False), (compat, True)):
            _grants[key] = (now + _TTL, grant, proxy)
            _grants.move_to_end(key)
        while len(_grants) > 32:
            _grants.popitem(last=False)
    return dict(
        part=part,
        start=a,
        end=b,
        bytes=video[-1],
        seconds=float((b - a) / rate),
        url=url,
        filename=filename,
        compat_url=compat,
    )


def _convert(grant, original):
    """One anonymous, seekable MP4. No GPU, shell, or persistent media writes."""
    global _cached, _busy, _failed
    dest = None
    try:
        with original:
            dest = os.fdopen(os.memfd_create("clear-view-browser"), "w+b", buffering=0)
            src_fd, fd = original.fileno(), dest.fileno()
            target = f"/proc/self/fd/{fd}"
            args = [
                "/usr/bin/nice",
                "-n",
                "15",
                "/usr/bin/ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-xerror",
                "-hwaccel",
                "none",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-protocol_whitelist",
                "file",
                "-i",
                f"/proc/self/fd/{src_fd}",
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(grant.frames),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-crf",
                "14",
                "-refs",
                "2",
                "-g",
                "96",
                "-x264-params",
                "lookahead-threads=1:sync-lookahead=0:rc-lookahead=6",
                "-profile:v",
                "high",
                "-level:v",
                "5.2",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-video_track_timescale",
                str(grant.num),
                "-movflags",
                "+faststart",
                "-fs",
                str(_MAX_PROXY),
                "-f",
                "mp4",
                target,
            ]
            subprocess.run(
                args,
                env=_ENV,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(src_fd, fd),
                timeout=150,
                check=True,
            )
            if _signature(src_fd) != grant.video or _signature(fd)[-1] > _MAX_PROXY:
                raise ValueError("Invalid compatibility copy")
            probe = subprocess.check_output(
                [
                    "/usr/bin/ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,width,height,pix_fmt,r_frame_rate,time_base,duration_ts,nb_frames",
                    "-of",
                    "json",
                    target,
                ],
                env=_ENV,
                pass_fds=(fd,),
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            (stream,) = json.loads(probe)["streams"]
            if not (
                stream["codec_name"] == "h264"
                and stream["pix_fmt"] == "yuv420p"
                and stream["width"] == 3840
                and stream["height"] == 2160
                and stream["time_base"] == f"1/{grant.num}"
                and int(stream["nb_frames"]) == grant.frames
                and int(stream["duration_ts"]) == grant.frames * grant.den
            ):
                raise ValueError("Proxy timing changed")
        with _lock:
            _cached = grant, dest
            dest = None
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        with _lock:
            _failed = grant, time.monotonic() + 60
    finally:
        if dest is not None:
            dest.close()
        with _lock:
            _busy = None


def _compat(grant, source, start):
    """Return status and an independent read descriptor, if ready."""
    global _cached, _busy
    with _lock:
        if _cached and _cached[0] == grant:
            source.close()
            return 200, open(f"/proc/self/fd/{_cached[1].fileno()}", "rb", buffering=0)
        if _busy is not None or not start:
            source.close()
            return (202 if _busy in (None, grant) else 503), None
        if _failed and _failed[0] == grant and _failed[1] > time.monotonic():
            source.close()
            return 500, None
        # Respect render headroom. The worker releases its temporary frame
        # buffer at each checkpoint before its own 76 GiB admission test.
        try:
            kb = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        except (OSError, ValueError, IndexError):
            kb = 0
        if kb < 65 * 1024 * 1024:
            source.close()
            return 503, None
        if _cached:
            _cached[1].close()
            _cached = None
        _busy = grant
        try:
            threading.Thread(
                target=_convert, args=(grant, source), name="browser-mp4", daemon=True
            ).start()
        except RuntimeError:
            source.close()
            _busy = None
            return 503, None
        return 202, None


def _range(value, size):
    """Convert a single HTTP byte range to a half-open interval."""
    match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", value.strip(), re.ASCII | re.I)
    if not match:
        raise ValueError("Invalid range")
    left, right = match.groups()
    if not left:
        if not right or int(right) == 0:
            raise ValueError("Empty suffix")
        return max(0, size - int(right)), size
    start = int(left)
    end = min(size, int(right) + 1) if right else size
    if start >= end:
        raise ValueError("Unsatisfiable range")
    return start, end


def _reply(handler, status, n=0, **headers):
    handler.send_response(status)
    handler.send_header("Content-Length", str(n))
    handler.send_header("Cache-Control", "private, no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Cross-Origin-Resource-Policy", "same-origin")
    handler.send_header("Referrer-Policy", "no-referrer")
    if status in (202, 503):
        handler.send_header("Retry-After", "2")
    for name, value in headers.items():
        handler.send_header(name.replace("_", "-"), str(value))
    handler.end_headers()


def serve(handler):
    """Run after server.py's peer, Host and same-origin guards."""
    if handler.command not in ("GET", "HEAD"):
        return _reply(handler, 405, Allow="GET, HEAD")
    with _lock:
        permit = _grants.get(handler.path)
    if permit is None or permit[0] <= time.monotonic():
        return _reply(handler, 404)
    _, grant, compat = permit
    if not _streams.acquire(blocking=False):
        return _reply(handler, 503)
    try:
        try:
            f = grant.original()
            if compat:
                status, f = _compat(grant, f, handler.command == "HEAD")
                if status != 200:
                    return _reply(handler, status)
        except (ValueError, OSError):
            return _reply(handler, 404)
        with f:
            size = os.fstat(f.fileno()).st_size
            tag = f'"{grant.digest}{"-h264-v1" if compat else ""}"'
            start, end, status = 0, size, 200
            headers = dict(
                Accept_Ranges="bytes",
                Content_Type="video/mp4",
                ETag=tag,
                Content_Disposition='inline; filename="' + handler.path.rsplit("/", 1)[1] + '"',
            )
            ranges = handler.headers.get_all("Range", [])
            if ranges and handler.headers.get("If-Range", tag) == tag:
                try:
                    if len(ranges) != 1:
                        raise ValueError("Multiple ranges")
                    start, end = _range(ranges[0], size)
                except ValueError:
                    return _reply(
                        handler, 416, Content_Range=f"bytes */{size}", Accept_Ranges="bytes"
                    )
                status = 206
                headers["Content_Range"] = f"bytes {start}-{end - 1}/{size}"
            _reply(handler, status, end - start, **headers)
            if handler.command == "GET":
                try:
                    handler.wfile.flush()
                    handler.connection.sendfile(f, offset=start, count=end - start)
                except OSError:
                    handler.close_connection = True
    finally:
        _streams.release()
