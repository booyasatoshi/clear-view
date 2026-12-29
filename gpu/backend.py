# SPDX-License-Identifier: Apache-2.0
"""Long-lived FlashVSR+ worker for Clear View's line-delimited render protocol."""

from contextlib import redirect_stdout
import ctypes as ct
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import tempfile
import traceback

import check_weights
import pipeline
from video_io import cadence, encoder

REPO = Path(__file__).resolve().parents[1]
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
PROTOCOL = sys.stdout


def emit(**msg):
    print(
        "CV " + json.dumps(msg, allow_nan=False, separators=(",", ":")),
        file=PROTOCOL,
        flush=True,
    )


def resolve_gpu(requested):
    """Use the same nvidia-smi namespace for the engine, CUDA and NVENC."""
    if not isinstance(requested, str) or not (
        re.fullmatch(r"[0-9]+", requested) or UUID.fullmatch(requested)
    ):
        raise ValueError("Expected an NVIDIA GPU index or full GPU UUID")
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            requested,
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    index, uuid = map(str.strip, result.strip().split(","))
    if (
        not UUID.fullmatch(uuid)
        or not index.isdecimal()
        or (
            int(index) != int(requested)
            if requested.isdecimal()
            else requested.lower() != uuid.lower()
        )
    ):
        raise RuntimeError("GPU query did not match requested device")
    return int(index), uuid


class Memory(ct.Structure):
    _fields_ = [(x, ct.c_ulonglong) for x in ("total", "free", "used")]


class Util(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


def checked(code):
    if code:
        raise RuntimeError(f"NVML error {code}")


class Monitor:
    """Query this device directly during inference, avoiding per-step subprocesses."""

    def __init__(self, uuid):
        self.nv = ct.CDLL("libnvidia-ml.so.1")
        self.card = ct.c_void_p()
        checked(self.nv.nvmlInit_v2())
        try:
            checked(
                self.nv.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(self.card))
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self.nv.nvmlShutdown()

    def telemetry(self):
        m, u, temp, watts = Memory(), Util(), ct.c_uint(), ct.c_uint()
        checked(self.nv.nvmlDeviceGetMemoryInfo(self.card, ct.byref(m)))
        checked(self.nv.nvmlDeviceGetUtilizationRates(self.card, ct.byref(u)))
        checked(self.nv.nvmlDeviceGetTemperature(self.card, 0, ct.byref(temp)))
        power = self.nv.nvmlDeviceGetPowerUsage(self.card, ct.byref(watts))
        return dict(
            free_mib=m.free >> 20,
            used_mib=m.used >> 20,
            temperature_c=temp.value,
            gpu_pct=u.gpu,
            watts=None if power else watts.value / 1000,
        )


def check_task(root, job, task, last, continuing):
    """Allow a contiguous scene or a fresh scene at a verified segment boundary."""
    first, end, skip, total = (task[k] for k in ("first", "end", "skip", "total"))
    if not all(type(n) is int for n in (first, end, skip, total)) or not (
        total == job["frames"] and 0 <= first < end <= total and end - first <= 240
    ):
        raise ValueError("Invalid frame range")
    if task["path"] != job["source"] or not Path(task["path"]).is_file():
        raise ValueError("Input must be the job source")
    if last is not None and first != last:
        raise ValueError("Nonconsecutive segment")
    if type(task["carry"]) is not bool or task["new"] is not (not continuing):
        raise ValueError("Invalid session transition")
    if skip and (last is not None or first < 61 or skip != 61):
        raise ValueError("Only the first request may warm up with 61 prior frames")
    if task["carry"]:
        length = end - first + skip
        if end == total or length < 29 or length % 16 != (0 if continuing else 13):
            raise ValueError("Cannot carry an incomplete temporal window")

    pending = root / "output" / "Part-1" / ".pending"
    out = pending / f"{first:09}-{end:09}.mp4"
    if (
        task["out"] != str(out)
        or pending.resolve(strict=True) != pending
        or not pending.is_dir()
        or os.path.lexists(out)
    ):
        raise ValueError("Unsafe or already occupied output path")
    return out


def consume(root, job, gpu, monitor):
    session = None
    last = None
    try:
        for line in sys.stdin:
            task = json.loads(line)
            if task.get("quit") is True:
                return
            start = time.monotonic()
            out = check_task(root, job, task, last, session is not None)
            first, end = task["first"], task["end"]
            if task["new"]:
                session = gpu.Session(job["fps"])

            def progress(phase, n):
                data = monitor.telemetry()
                if data["temperature_c"] >= 87:
                    raise RuntimeError("WAIT GPU needs cooling")
                if shutil.disk_usage(out.parent).free < 5 * (2**30):
                    raise RuntimeError("WAIT disk reserve")
                emit(event="progress", phase=phase, n=n, gpu=data)

            stats = session.render(
                Path(job["source"]),
                first,
                end,
                job["frames"],
                task["skip"],
                task["carry"],
                out,
                progress,
                hint=pipeline.next_range(task),
            )
            stats.update(
                frames=end - first, backend_s=round(time.monotonic() - start, 4)
            )
            last = end
            if not task["carry"]:
                session = None
            emit(event="rendered", metrics=stats)
    finally:
        if session is not None:
            session.close()


def check_encoder(root, rate):
    """Fail before loading a model if the driver cannot encode the job format."""
    with (
        tempfile.TemporaryDirectory(dir=root) as folder,
        open("/dev/zero", "rb") as source,
    ):
        sample = Path(folder) / "probe.mp4"
        args = encoder(sample, rate)
        args[-1:-1] = ["-frames:v", "1"]
        subprocess.run(args, stdin=source, timeout=45, check=True)
        (stream,) = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", sample],
                timeout=15,
            )
        )["streams"]
        if (
            stream.get("codec_name") != "hevc"
            or stream.get("pix_fmt") != "yuv420p10le"
            or stream.get("nb_frames") != "1"
            or stream.get("profile") != "Main 10"
            or (stream.get("width"), stream.get("height")) != (3840, 2160)
        ):
            raise RuntimeError("The device did not produce a 4K NVENC Main 10 frame")


def run():
    if sys.argv[1:] != ["production"] or not __debug__:
        raise ValueError("Use backend.sh production with Python assertions enabled")
    root = Path(os.environ["CLEAR_VIEW_JOB"])
    if not root.is_absolute():
        raise ValueError("Expected an absolute job path")
    root = root.resolve(strict=True)
    job = json.loads((root / "job.json").read_text())
    if (
        job["profile"] != "flashvsr"
        or not Path(job["source"]).is_absolute()
        or type(job["frames"]) is not int
        or not 1 <= job["frames"] <= 999999999
    ):
        raise ValueError("Invalid FlashVSR job")
    cadence(job["fps"])
    index, uuid = resolve_gpu(job["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    upstream = check_weights.verify()
    os.environ["CLEAR_VIEW_UPSTREAM"] = str(upstream)
    sys.path[1:1] = [
        str(REPO / "input"),
        str(upstream),
        str(upstream / "operators" / "flashvsr_attn"),
    ]
    monitor = Monitor(uuid)
    try:
        data = monitor.telemetry()
        if data["free_mib"] < 23550 or data["temperature_c"] > 78:
            raise RuntimeError("WAIT GPU not ready")
        check_encoder(root, job["fps"])
        import torch

        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) < (
            8,
            0,
        ):
            raise RuntimeError("Expected one visible Ampere or newer CUDA GPU")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Native BF16 CUDA support is required")
        import gpu_opt as gpu

        sm86 = torch.cuda.get_device_capability(0) == (8, 6)
        if sm86:
            import stream86

            stream86.install()
        if not (
            gpu.dev == torch.device("cuda:0")
            and gpu.dt == torch.bfloat16
            and gpu.cfg.temporal_compression == 4
            and gpu.cfg.color_correction.enabled
            and gpu.cfg.color_correction.levels == 5
            and gpu.cfg.stream_cache_offload_mode == "never"
        ):
            raise RuntimeError("Unexpected inference configuration")
        emit(
            event="ready",
            optimizations=pipeline.install(gpu),
            gpu=monitor.telemetry(),
            gpu_index=index,
            kernels="sm86" if sm86 else "resident",
        )
        consume(root, job, gpu, monitor)
    finally:
        monitor.close()


if __name__ == "__main__":
    try:
        with redirect_stdout(sys.stderr):
            run()
    except Exception as exc:
        emit(event="failed", error=str(exc)[:500])
        traceback.print_exc()
        sys.exit(1)
