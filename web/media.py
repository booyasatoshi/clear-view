"""Serve only verified frame pairs and short-lived playback grants."""

from __future__ import annotations

from . import segments
from fractions import Fraction
from jobs import read as load
import csv
import json
import math
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from collections import OrderedDict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

snapshot_lock = threading.Lock()
preview_lock = threading.Lock()
image_lock = threading.Lock()
permits = OrderedDict()
images = OrderedDict()
details = OrderedDict()
frozen = {}  # grants for one manually selected pair; no PNG until requested
MEDIA_ENV = {
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def iso(seconds):
    return datetime.fromtimestamp(seconds).astimezone().isoformat(timespec="seconds")


def signature(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Expected regular file")
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size


@lru_cache(maxsize=1500)
def record(path, _signature):
    if _signature[-1] > 65536:
        raise ValueError("Oversized checkpoint record")
    with path.open("rb") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("Invalid record")
    return obj


def read(path):
    return record(path, signature(path))


def pipeline(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", value):
        return value
    return "python"


def valid_date(s):
    if isinstance(s, str):
        try:
            return datetime.fromisoformat(s).timestamp()
        except (ValueError, OverflowError, OSError):
            pass
    return None


def checkpoint_rows(root, total, part=1):
    """Follow contiguous published pairs only. The render worker verifies
    SHA-256 and full CPU decode before publishing each sidecar. We only
    cross-check its receipt, bounds and byte count, never rehash episodes.
    """
    folder = root / f"Part-{part}"
    if not folder.exists():
        return [], False
    if folder.is_symlink():
        return [], True
    rows, pos = [], 0
    for path in sorted(folder.glob("[0-9]*-*.json")):
        try:
            r = read(path)
            a, b = r["start"], r["end"]
            if (
                type(a) is not int
                or type(b) is not int
                or a != pos
                or not a < b <= min(a + 240, total)
                or path.name != f"{a:09}-{b:09}.json"
                or not re.fullmatch("[a-f0-9]{64}", r["sha256"])
            ):
                return rows, True
            file = path.with_suffix(".mp4")
            size = signature(file)[-1]
            if not size or r["bytes"] != size:
                return rows, True
            elapsed = float(r["seconds"])
            if not math.isfinite(elapsed) or elapsed < 0:
                return rows, True
            finished = valid_date(r.get("finished"))
            rows.append(
                dict(
                    part=part,
                    start=a,
                    end=b,
                    bytes=size,
                    seconds=elapsed,
                    fps=(b - a) / elapsed if elapsed else None,
                    finished=iso(finished) if finished else None,
                    pipeline=pipeline(r.get("pipeline")),
                    warmup=r.get("warmup", 0),
                )
            )
            pos = b
        except (ValueError, KeyError, TypeError, OverflowError, OSError):
            return rows, True
    return rows, False


def speed(rows):
    timed = [r for r in rows if r["seconds"] > 0]
    if timed:
        return sum(r["end"] - r["start"] for r in timed) / sum(r["seconds"] for r in timed)
    return None


def recent_speed(rows):
    if not rows:
        return None
    group = []
    for r in reversed(rows):
        if r["pipeline"] != rows[-1]["pipeline"] or len(group) == 8:
            break
        if not r["warmup"] and r["seconds"] > 0:
            group.append(r)
    return speed(group) or speed(rows[-1:])


def gpu(device):
    keys = (
        "name",
        "temperature_c",
        "used_mib",
        "total_mib",
        "free_mib",
        "watts",
        "power_limit_w",
        "gpu_pct",
        "encoder_pct",
    )
    result = dict.fromkeys(keys)
    try:
        metrics = "name,temperature.gpu,memory.used,memory.total,memory.free,power.draw,power.limit,utilization.gpu,utilization.encoder"
        line = subprocess.check_output(
            [
                "/usr/bin/nvidia-smi",
                "-i",
                device,
                "--query-gpu=" + metrics,
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        values = next(csv.reader([line.strip()], skipinitialspace=True))
        for key, raw in zip(keys, values):
            if key == "name":
                result[key] = raw
            else:
                try:
                    value = float(raw)
                    if math.isfinite(value):
                        result[key] = value
                except ValueError:
                    pass
    except (OSError, ValueError, subprocess.SubprocessError, csv.Error, StopIteration):
        pass
    result["available"] = result["gpu_pct"] is not None
    return result


def offer(kind, part, frame, path, offset, job, rate):
    try:
        sig = signature(path)
    except (OSError, ValueError):
        return None
    key = f"/api/preview/{kind}?job={job}&part={part}&frame={frame}"
    permits[key] = (time.monotonic() + 120, path, offset, sig, rate)
    permits.move_to_end(key)
    while len(permits) > 64:
        permits.popitem(last=False)
    return key


def detail_url(url):
    return url.replace("/api/preview/", "/api/detail/", 1) if url else None


def previews(root, src, live, rows, job, rate, part=1):
    current = output = None
    if live is not None and src is not None:
        url = offer("source", part, live, src, live, job, rate)
        if url:
            current = dict(part=part, frame=live, url=url, detail_url=detail_url(url))
    if rows:
        last = rows[-1]
        p, a, b = last["part"], last["start"], last["end"]
        path = root / f"Part-{p}" / f"{a:09}-{b:09}.mp4"
        url = offer("output", p, b - 1, path, b - a - 1, job, rate)
        if url:
            ref = offer("source", p, b - 1, src, b - 1, job, rate) if src else None
            output = dict(
                part=p,
                frame=b - 1,
                url=url,
                detail_url=detail_url(url),
                source_url=ref,
                source_detail_url=detail_url(ref),
            )
    return current, output


def grant_for(key, detail):
    # The selected pair may stay on-screen while new progress arrives.
    # Refresh both original grants for 15 min on manual detail requests.
    with snapshot_lock:
        now = time.monotonic()
        if detail:
            key = key.replace("/api/detail/", "/api/preview/", 1)
        grant = permits.get(key)
        if detail and (not grant or grant[0] < now):
            grant = frozen.get(key)
        if not grant or grant[0] < now:
            return None
        if detail:
            query = key.partition("?")[2]
            pair = {}
            for kind in ("source", "output"):
                matching = f"/api/preview/{kind}?{query}"
                for collection in (permits, frozen):
                    entry = collection.get(matching)
                    if entry and entry[0] >= now:
                        pair[matching] = (now + 900, *entry[1:])
                        break
            frozen.clear()
            frozen.update(pair)
        return grant


def thumbnail(key):
    # Live previews and manual detail views share one CPU decoder.
    detail = key.startswith("/api/detail/")
    cache = details if detail else images
    grant = grant_for(key, detail)
    if grant is None:
        return None
    _, path, offset, sig, rate = grant
    cache_key = (path, sig, offset)
    with image_lock:
        if cache_key in cache:
            cache.move_to_end(cache_key)
            return cache[cache_key]
    if not preview_lock.acquire(timeout=7 if detail else 5):
        raise TimeoutError
    try:
        with image_lock:
            if cache_key in cache:
                return cache[cache_key]
            if detail and len(cache) >= 2:
                cache.popitem(last=False)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb"):
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size) != sig:
                return None
            # Input seeking is accurate by default. A quarter frame of margin keeps
            # the preceding frame out of the seek even after PTS rounding.
            seek = max(0, (offset - 0.25) / rate)
            cmd = [
                "/usr/bin/nice",
                "-n",
                "10",
                "/usr/bin/ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-xerror",
                "-hwaccel",
                "none",
                "-threads",
                "2",
                "-filter_threads",
                "1",
                "-ss",
                f"{seek:.6f}",
                "-protocol_whitelist",
                "file",
                "-i",
                f"/proc/self/fd/{fd}",
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-frames:v",
                "1",
                "-fps_mode",
                "passthrough",
            ]
            if detail:
                cmd += [
                    "-vf",
                    "scale=iw:ih:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt709:out_range=full,format=rgb24",
                    "-c:v",
                    "png",
                    "-threads",
                    "1",
                    "-compression_level",
                    "3",
                ]
            else:
                cmd += [
                    "-vf",
                    "scale=960:540:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt601:out_range=full,format=yuvj420p",
                    "-c:v",
                    "mjpeg",
                    "-threads",
                    "1",
                    "-q:v",
                    "3",
                ]
            cmd += ["-f", "image2pipe", "pipe:1"]
            result = subprocess.check_output(
                cmd,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(fd,),
                env=MEDIA_ENV,
                timeout=12 if detail else 8,
            )
        if detail:
            dims = (3840, 2160)
            if key.startswith("/api/detail/source?"):
                dims = (int.from_bytes(result[16:20], "big"), int.from_bytes(result[20:24], "big"))
                if not 0 < dims[0] <= 3840 or dims[0] * 9 != dims[1] * 16:
                    raise ValueError("Invalid source dimensions")
            if (
                not result.startswith(b"\x89PNG\r\n\x1a\n")
                or (int.from_bytes(result[16:20]), int.from_bytes(result[20:24])) != dims
                or result[24:26] != b"\x08\x02"
                or result[-8:-4] != b"IEND"
            ):
                raise ValueError("Invalid native PNG")
        elif not (result.startswith(b"\xff\xd8") and result.endswith(b"\xff\xd9")):
            raise ValueError("No frame")
        with image_lock:
            cache[cache_key] = result
            while len(cache) > (2 if detail else 24):
                cache.popitem(last=False)
        return result
    finally:
        preview_lock.release()


def build_status(queue):
    jobs = queue.listing()
    if queue.blocked() or (queue.legacy and not jobs):
        return dict(
            queue.legacy.status(), jobs=jobs, legacy=True, profile=queue.profile, job_id="legacy"
        )
    now = time.time()
    control = dict(mode="unavailable", action=None, message="", credential_url=None)
    data = dict(
        state="idle",
        now=iso(now),
        jobs=jobs,
        profile=queue.profile,
        legacy=False,
        control=control,
        parts=[],
        job_id=None,
    )
    if not jobs:
        return data
    active = next((j for j in jobs if j["state"] != "finished"), jobs[-1])
    key = active["id"]
    folder = queue.spool / key
    root = folder / "output"
    config = load(folder / "job.json") or load(folder / "request.json")
    status = load(folder / "status.json")
    rate = Fraction(config["fps"])
    total = config.get("frames", 0)
    state, reason = active["state"], active["message"]
    phase = status.get("phase", state) if state == "running" else state
    updated = valid_date(status.get("updated"))
    rows, broken = checkpoint_rows(root, total)
    pos = rows[-1]["end"] if rows else 0
    if broken:
        state, reason = "error", "A checkpoint is missing or inconsistent."
    if state in ("paused", "waiting", "error"):
        control.update(
            mode="paused" if state == "paused" else "error",
            action="resume",
            message=reason or "Paused at a verified checkpoint. The GPU is released.",
        )
    elif state == "running" and phase != "mux":
        if (folder / "pause.json").is_file():
            control.update(
                mode="pausing", action="cancel", message="Waiting for a safe checkpoint."
            )
        else:
            control.update(
                mode="running", action="pause", message="Pause processing at a checkpoint."
            )
    if state == "queued":
        reason = "Waiting for the worker."
    elif state == "preparing":
        reason = "Checking the source, cadence and scene boundaries."
    segment = (
        status.get("segment")
        if state == "running" and phase not in ("mux", "loading", "checking")
        else None
    )
    through = min(segment[1], max(segment[0], status.get("through_frame", 0))) if segment else pos
    live = max(segment[0], through - 1) if segment else pos - 1 if pos else None
    src = Path(config["source"])
    try:
        stat_src = src.stat()
        if (
            src.resolve(strict=True) != src
            or [stat_src.st_dev, stat_src.st_ino, stat_src.st_size, stat_src.st_mtime_ns]
            != config["identity"]
        ):
            src = None
    except (OSError, RuntimeError):
        src = None
    with snapshot_lock:
        inp, output = previews(root, src, live, rows, key, float(rate))
    forecast = speed([r for r in rows if not r["warmup"]]) or recent_speed(rows)
    remaining = (total - pos) / forecast if forecast else None
    eta = (
        iso(now + remaining)
        if remaining and state == "running" and control["mode"] == "running"
        else None
    )
    record = dict(
        part=1,
        state=state,
        total=total,
        verified=pos,
        percent=100 * pos / total if total else 0,
        segments=len(rows),
        bytes=sum(r["bytes"] for r in rows),
        seconds=sum(r["seconds"] for r in rows),
        fps=speed(rows),
        recent_fps=recent_speed(rows),
        remaining_s=remaining,
        eta=eta,
    )
    data.update(record)
    data.update(
        job_id=key,
        title=active["name"],
        output_name=active["output"],
        reason=reason,
        phase=phase,
        parts=[record] if total else [],
        segment=segment,
        through_frame=through,
        warmup=status.get("warmup", 0),
        segment_seconds=status.get("segment_seconds", 0),
        overall_fps=record["fps"],
        forecast_fps=forecast,
        updated=status.get("updated"),
        age_s=max(0, now - updated) if updated else None,
        pipeline=status.get("pipeline"),
        source_fps=float(rate),
        source=inp,
        output=output,
        recent=rows[-8:][::-1],
        clip=segments.latest(rows, root, rate),
        gpu=gpu(config["gpu"]) if queue.profile != "demo" else {},
        output_bytes=record["bytes"],
        free_bytes=shutil.disk_usage(folder).free,
    )
    return data
