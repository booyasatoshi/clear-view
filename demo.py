"""Opt-in software backend for exercising every queue stage on public test inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def send(**data):
    print("CV " + json.dumps(data, allow_nan=False), flush=True)


def main():
    root = Path(os.environ["CLEAR_VIEW_JOB"]).resolve(strict=True)
    job = json.loads((root / "job.json").read_text())
    if job["profile"] != "demo":
        raise ValueError("The demo renderer must be selected explicitly")
    send(event="ready")
    for line in sys.stdin:
        task = json.loads(line)
        if task.get("quit"):
            return
        start, end = task["first"], task["end"]
        count = end - start
        out = Path(task["out"])
        if (
            not 0 <= start < end <= job["frames"]
            or count > 240
            or task["path"] != job["source"]
            or out.exists()
            or out.is_symlink()
            or out.parent.resolve() != root / "output/Part-1/.pending"
            or out.name != f"{start:09}-{end:09}.mp4"
        ):
            raise ValueError("Invalid staging request")
        num, den = map(int, job["fps"].split("/"))
        t = time.monotonic()
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-xerror",
            "-stats_period",
            "1",
            "-progress",
            "pipe:1",
            "-protocol_whitelist",
            "file",
            "-hwaccel",
            "none",
            "-threads",
            "2",
            "-ss",
            f"{max(0, (start - 0.25) * den / num):.9f}",
            "-i",
            job["source"],
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-frames:v",
            str(count),
            "-filter_threads",
            "2",
            "-vf",
            f"scale=3840:2160:flags=lanczos+accurate_rnd:out_color_matrix=bt709:out_range=tv,"
            f"format=yuv420p,setsar=1,setpts=N*{den}/{num}/TB",
            "-r",
            job["fps"],
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx265",
            "-threads",
            "2",
            "-x265-params",
            "pools=2:frame-threads=1:log-level=error:repeat-headers=0",
            "-preset",
            "ultrafast",
            "-crf",
            "17",
            "-g",
            "96",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_range",
            "tv",
            "-tag:v",
            "hvc1",
            "-video_track_timescale",
            str(num),
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            for item in proc.stdout:
                if item.startswith("frame="):
                    send(
                        event="progress",
                        phase="encoding",
                        n=min(count, int(item.split("=")[1])) + task["skip"],
                        gpu=None,
                    )
            if proc.wait():
                raise RuntimeError("Software encode failed")
        send(event="rendered", metrics={"frames": count, "backend_s": time.monotonic() - t})


if __name__ == "__main__":
    main()
