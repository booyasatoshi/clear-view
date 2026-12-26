# SPDX-License-Identifier: Apache-2.0
"""Verify selectable audio through a private CPU dashboard and real Matroska files."""

import hashlib
import json
import os
import subprocess as sp
import tempfile
import time
from array import array
from pathlib import Path

from smoke import CAPTION, ROOT, check, dashboard


def ffmpeg(*args):
    return sp.check_output(
        ["ffmpeg", "-nostdin", "-n", "-v", "error", "-xerror", "-threads", "2", *args],
        timeout=30,
    )


def fixture(source):
    # Exactly 32 AC-3 frames (48 AAC frames). Use raw AC-3 as an input to give
    # the encoded track a zero start time, independent of the encoder's delay.
    surround = source.with_suffix(".ac3")
    signal = r"0|0|0.35*eq(n\,24000)|0.08*sin(2*PI*32*t)|0|0"
    # fmt: off
    ffmpeg(
        "-f", "lavfi", "-i", f"aevalsrc={signal}:c=5.1(side):s=48000:d=1.024",
        "-c:a", "ac3", "-b:a", "384k", surround,
    )
    caption = source.with_suffix(".srt")
    caption.write_text(f"1\n00:00:00,100 --> 00:00:00,900\n{CAPTION}\n", encoding="utf-8")
    ffmpeg(
        "-f", "lavfi", "-i", "color=navy:s=320x180:r=24:d=1",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=1.024",
        "-f", "ac3", "-i", surround, "-i", caption,
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s",
        "-c:v", "libx264", "-threads:v", "2", "-preset", "ultrafast",
        "-c:a:0", "pcm_s16le", "-metadata:s:a:0", "language=spa", "-disposition:a:0", "default",
        "-c:a:1", "copy", "-metadata:s:a:1", "language=eng", "-disposition:a:1", "0",
        "-c:s", "copy", source,
    )
    # fmt: on


def tracks(path):
    data = sp.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path], timeout=15
    )
    streams = json.loads(data)["streams"]
    check(abs(float(streams[0]["start_time"])) < 0.001, "Video shifted")
    captions = ffmpeg("-i", path, "-map", "0:s:0", "-f", "srt", "pipe:1")
    check(CAPTION.encode() in captions, "Caption missing")
    return [s for s in streams if s["codec_type"] == "audio"]


def samples(path, track, channel):
    pcm = ffmpeg(
        "-i",
        path,
        "-map",
        f"0:a:{track}",
        "-af",
        f"pan=mono|c0={channel}",
        "-f",
        "s16le",
        "pipe:1",
    )
    values = array("h", pcm)
    check(len(values) == 49152, f"Wrong decoded length for {track} ({len(values)} samples)")
    return values


def peak(values):
    return max(range(len(values)), key=lambda n: abs(values[n]))


def verify_mixes(source, target):
    audio = tracks(target)
    check(
        [(s["codec_name"], s["channels"], s["disposition"]["default"]) for s in audio]
        == [("ac3", 6, 1), ("ac3", 6, 0), ("aac", 2, 0)],
        "Unexpected tracks or default",
    )
    check(int(audio[0]["bit_rate"]) == 640000, "Wrong Dolby Digital bitrate")
    for s in audio:
        check(
            int(s["sample_rate"]) == 48000 and abs(float(s["start_time"])) < 0.001,
            "Wrong sample rate or start time",
        )
        check(s["tags"]["language"] == "eng", "Incorrect language")
    copied = ffmpeg("-i", target, "-map", "0:a:1", "-c:a", "copy", "-f", "ac3", "pipe:1")
    check(copied == source.with_suffix(".ac3").read_bytes(), "Original AC-3 packets changed")
    before = samples(source, 1, "LFE")
    after = samples(target, 0, "LFE")
    check(sum(x * x for x in after) > 1.5 * sum(x * x for x in before), "Missing 32 Hz bass gain")
    reference = peak(samples(source, 1, "FC"))
    for track, channel in ((0, "FC"), (2, "FL"), (2, "FR")):
        position = peak(samples(target, track, channel))
        check(abs(position - reference) <= 48, f"Center impulse shifted on {track} {channel}")


def submit(api, request, include, default):
    job = api.request("/api/jobs", {**request, "audio": {"include": include, "default": default}})
    deadline = time.monotonic() + 120
    while True:
        d = api.request("/api/status")
        check(d["job_id"] == job["id"], "Unexpected active job")
        if d["state"] == "finished":
            return Path(request["directory"]) / request["filename"]
        check(d["state"] in ("queued", "preparing", "running"), d.get("reason") or d["state"])
        check(time.monotonic() < deadline, "Job timed out")
        time.sleep(0.2)


def exercise(api, source, dest):
    inspect = {"action": "inspect", "source": str(source)}
    api.request("/api/jobs", inspect, headers={"X-Clear-View-Control": "invalid"}, status=401)
    api.request("/api/jobs", {**inspect, "source": str(dest / source.name)}, status=400)
    info = api.request("/api/jobs", inspect)
    choices = {s["id"] for s in info["tracks"]}
    check(
        info["default"] == "original:0" and "surround:1" in choices and "stereo:1" in choices,
        "Expected the second track to offer both mixes",
    )
    request = {
        "action": "add",
        "source": str(source),
        "directory": str(dest),
        "filename": "All mixes.mkv",
        "revision": info["revision"],
    }
    valid = {"include": ["original:0"], "default": "original:0"}
    api.request("/api/jobs", {**request, "revision": "stale", "audio": valid}, status=400)
    for invalid in (
        None,
        {**valid, "default": "stereo:1"},
        {**valid, "include": ["original:0", []]},
    ):
        api.request("/api/jobs", {**request, "audio": invalid}, status=400)
    check(api.request("/api/status")["state"] == "idle", "Rejected submission created a job")
    mixes = submit(api, request, ["original:1", "stereo:1", "surround:1"], "surround:1")
    verify_mixes(source, mixes)
    stereo = submit(api, {**request, "filename": "Stereo.mkv"}, ["stereo:1"], "stereo:1")
    (single,) = tracks(stereo)
    check(
        single["codec_name"] == "aac" and single["disposition"]["default"], "Wrong stereo default"
    )
    silent = submit(api, {**request, "filename": "Silent.mkv"}, [], None)
    check(not tracks(silent), "Explicitly silent job included audio")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(prefix="demo-audio-", dir=ROOT / "tests") as tmp:
        base = Path(tmp)
        source, dest = base / "source" / "Track selection.mkv", base / "output"
        source.parent.mkdir()
        dest.mkdir()
        fixture(source)
        digest = hashlib.sha256(source.read_bytes()).digest()
        with dashboard(base, source.parent, dest) as api:
            exercise(api, source, dest)
        check(hashlib.sha256(source.read_bytes()).digest() == digest, "Source changed")
    print(
        "Audio passed: track inspection, defaults, original packets, bass, timing and captions."
    )


if __name__ == "__main__":
    main()
