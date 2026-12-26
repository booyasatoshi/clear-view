#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the demo through its public loopback API. Build both Rust releases first."""

from contextlib import contextmanager
from fractions import Fraction
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess as sp
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
FPS = 24
CAPTION = "Clear View test caption"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def fixture(source):
    """One second of a generated pattern, silent stereo PCM and a timed caption."""
    sub = source.with_suffix(".srt")
    sub.write_text(f"1\n00:00:00,100 --> 00:00:00,900\n{CAPTION}\n", encoding="utf-8")
    sp.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n",
        "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={FPS}:duration=1",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=1",
        "-f", "srt", "-i", sub, "-map", "0:v", "-map", "1:a", "-map", "2:s",
        "-c:v", "libx264", "-threads:v", "2", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-color_range", "tv", "-c:a", "pcm_s16le", "-c:s", "srt", source,
    ], check=True, timeout=30)


class Client:
    def __init__(self, port):
        self.port = port

    def request(self, path, body=None, *, status=200, headers=None):
        method = "GET" if body is None else "POST"
        fields = {"Origin": f"http://{HOST}:{self.port}", "Sec-Fetch-Site": "same-origin"}
        if body is not None:
            fields.update({"X-Clear-View-Control": "local", "Content-Type": "application/json"})
            body = json.dumps(body).encode()
        conn = HTTPConnection(HOST, self.port, timeout=25)
        try:
            conn.request(method, path, body, {**fields, **(headers or {})})
            response = conn.getresponse()
            data = response.read()
            check(response.status == status,
                  f"{method} {path}: expected {status}, got {response.status} {data[:150]!r}")
            if response.headers.get_content_type() == "application/json":
                return json.loads(data)
            return data
        finally:
            conn.close()


@contextmanager
def dashboard(base, source, destination):
    # The CLI requires a nonzero unprivileged port. Wait for its own startup
    # message before making any requests, even if another process wins the bind.
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        port = probe.getsockname()[1]
    state = base / "state"
    log = base / "dashboard.log"
    cmd = [sys.executable, "-B", ROOT / "clearview.py", "--profile", "demo",
           "--source-root", source, "--output-root", destination, "--state", state,
           "--port", str(port)]
    with log.open("wb") as out:
        proc = sp.Popen(cmd, cwd=ROOT, stdin=sp.DEVNULL, stdout=out,
                        stderr=sp.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while f"http://{HOST}:{port}/" not in log.read_text(errors="replace"):
                check(proc.poll() is None and time.monotonic() < deadline,
                      "The demo dashboard did not start")
                time.sleep(.1)
            yield Client(port)
        except Exception:
            for path in [log, *(state / "jobs").glob("*/worker.log")]:
                print(path.name, path.read_text(errors="replace")[-2000:], file=sys.stderr)
            raise
        finally:
            # Only the private session created above, including its demo subprocesses.
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def exercise(api, source, final):
    check(b"Clear View" in api.request("/"), "Dashboard HTML missing")
    idle = api.request("/api/status")
    check(idle["profile"] == "demo" and idle["state"] == "idle" and idle["control"]["local"],
          "Expected an empty local demo queue")
    pause = {"action": "pause"}
    api.request("/api/control", pause, headers={"X-Clear-View-Control": "invalid"}, status=401)
    # Authentication succeeds, but a pause is invalid with no active job.
    api.request("/api/control", pause, status=409)
    for kind, root in (("source", source.parent), ("destination", final.parent)):
        query = {"action": "browse", "kind": kind, "path": ""}
        roots = api.request("/api/jobs", query)
        check([d["path"] for d in roots["dirs"]] == [str(root)], "Wrong root")
        listing = api.request("/api/jobs", {**query, "path": str(root)})
        expected = [str(source)] if kind == "source" else []
        check([f["path"] for f in listing["files"]] == expected, "Wrong picker contents")
    submission = {"action": "add", "source": str(source), "directory": str(final.parent),
                  "filename": final.name}
    job = api.request("/api/jobs", submission)
    check(job["ok"] and job["id"], "The queue did not accept a job")
    deadline = time.monotonic() + 150
    while True:
        d = api.request("/api/status")
        check(d["job_id"] == job["id"], "Unexpected active job")
        if d["state"] == "finished":
            break
        check(d["state"] in ("queued", "preparing", "running"), d.get("reason") or d["state"])
        check(time.monotonic() < deadline, f"Timed out in {d['phase']}")
        time.sleep(.4)
    check(d["total"] == d["verified"] == FPS and d["source_fps"] == FPS, "Frame count or cadence changed")
    check(final.is_file() and final.stat().st_size, "Output was not published")
    for key, dims in (("source", (320, 180)), ("output", (3840, 2160))):
        entry = d[key]
        check(entry["frame"] == FPS - 1, "Preview frame number is not zero-based")
        jpg = api.request(entry["url"])
        check(jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9"), "Invalid preview JPEG")
        png = api.request(entry["detail_url"])
        check(png.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", png[16:24]) == dims,
              f"Unexpected {key} detail dimensions")
    clip = d["clip"]
    prefix = api.request(clip["url"], headers={"Range": "bytes=0-31"}, status=206)
    check(len(prefix) == 32 and prefix[4:8] == b"ftyp", "Invalid MP4 range")
    check(clip["end"] == FPS and clip["start"] < clip["end"], "Incorrect verified clip")
    api.request("/api/jobs", submission, status=400)


def verify(final):
    info = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-threads", "2", "-count_frames",
        "-show_streams", "-show_format", "-of", "json", final], timeout=45))
    streams = {s["codec_type"]: s for s in info["streams"]}
    video, audio = streams["video"], streams["audio"]
    check((video["codec_name"], video["width"], video["height"]) == ("hevc", 3840, 2160),
          "Expected a 4K HEVC video")
    check(int(video["nb_read_frames"]) == FPS and Fraction(video["r_frame_rate"]) == FPS,
          "Decoded video does not match source frame count and rate")
    check(abs(float(info["format"]["duration"]) - 1) <= .002, "Incorrect video duration")
    check(audio["codec_name"] == "pcm_s16le" and audio["channels"] == 2
          and int(audio["sample_rate"]) == 48000, "Audio track changed")
    check(streams["subtitle"]["codec_name"] == "subrip", "Subtitle track changed")
    sub = sp.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", final,
                           "-map", "0:s:0", "-f", "srt", "pipe:1"], timeout=15)
    check(CAPTION.encode() in sub, "Subtitle text missing")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(prefix="demo-", dir=ROOT / "tests") as tmp:
        base = Path(tmp)
        source, final = base / "source" / "Sample video.mkv", base / "output" / "Result 4K.mkv"
        source.parent.mkdir()
        final.parent.mkdir()
        fixture(source)
        digest = hashlib.sha256(source.read_bytes()).digest()
        with dashboard(base, source.parent, final.parent) as api:
            exercise(api, source, final)
        verify(final)
        check(hashlib.sha256(source.read_bytes()).digest() == digest, "Source was modified")
    print("Demo passed: local API, authenticated controls, queue, 4K HEVC at 24 fps, "
          "audio, captions, matched previews and ranged playback.")


if __name__ == "__main__":
    main()
