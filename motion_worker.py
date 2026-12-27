#!/usr/bin/env python3
"""Clear View's independent 24000/1001 -> 60000/1001 checkpoint consumer.

Only reads signed-off video and its receipts. The source queue and its GPU are
never opened for writing. See docs/motion.md for configuration and invariants.
"""

import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess as sp
import sys
import tempfile
import threading
import time
from dataclasses import dataclass

HERE = Path(__file__).resolve().parent
MOTION = HERE / "motion"
GIB = 1024**3
NAME = re.compile(r"(\d{9})-(\d{9})\.json")
FF = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror"]
PIX = "rgb48le"
SCALE = "bicubic+accurate_rnd+full_chroma_int"
ENC = [
    "-c:v",
    "libx265",
    "-preset",
    "fast",
    "-crf",
    "14",
    "-x265-params",
    "pools=5:frame-threads=2:rc-lookahead=10:log-level=error:keyint=240:open-gop=0",
    "-tag:v",
    "hvc1",
    "-video_track_timescale",
    "60000",
    "-movflags",
    "+faststart",
]
STOP = threading.Event()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def log(*args):
    print(now(), *args, flush=True)


def regular(path):
    check(stat.S_ISREG(path.lstat().st_mode), f"Expected regular file {path}")
    return path


def sha(path):
    with regular(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def doc(path):
    return json.loads(regular(path).read_bytes())


def flush(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(data, indent=2, allow_nan=False).encode())
        f.flush()
        os.fsync(f)
    os.replace(f.name, path)
    flush(path.parent)


def private(path):
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    st = path.lstat()
    check(
        path.resolve() == path and stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077,
        "Expected private, owned, real directory",
    )


def validate_paths(state, parts):
    # Run before mkdir, the lock and even error reporting. A renderer also
    # writes status.json and owns its output/Part-N directories.
    check(state.is_absolute() and state.resolve() == state, "Use a real, absolute motion state path")
    for marker in ("job.json", "request.json", "queue.lock", "source.json", "dashboard.lock"):
        check(not os.path.lexists(state / marker), "Motion state overlaps a Clear View job or dashboard")
    destinations = {Path(p["destination"]).resolve() for p in parts}
    check(parts and len(destinations) == len(parts), "Empty queue or duplicate destinations")
    for part in parts:
        source = Path(part["checkpoints"]).resolve()
        job = source.parent.parent if source.parent.name == "output" else source
        check(
            not state.is_relative_to(job) and not job.is_relative_to(state),
            "Motion state must be separate from source jobs",
        )
        check(not any(d.is_relative_to(source) for d in destinations), "Destination inside source checkpoints")
        # An original path may already be reserved even before source.json exists.
        if job != source and (job / "job.json").is_file():
            reserved = doc(job / "job.json").get("destination")
            if reserved:
                check(Path(reserved).resolve() not in destinations, "Destination reserved for original master")


def out_index(i):
    return (5 * i + 1) // 2


def split(a, b):
    # Bound pause latency and VRAM occupancy. Avoid tiny tail segments.
    n = math.ceil((b - a) / 120)
    for i in range(n):
        yield a + (b - a) * i // n, a + (b - a) * (i + 1) // n


def gpu_stats():
    query = "index,uuid,name,utilization.gpu,memory.used,memory.free,temperature.gpu"
    rows = sp.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True, timeout=12
    )
    result = {}
    for row in rows.splitlines():
        i, u, n, pct, used, free, temp = map(str.strip, row.split(","))
        result[u] = dict(
            index=int(i),
            name=n.removeprefix("NVIDIA GeForce "),
            gpu_pct=int(pct),
            used_mib=int(used),
            free_mib=int(free),
            temperature_c=int(temp),
        )
    return result


def devices(env):
    listing = json.loads(sp.check_output([sys.executable, "-B", MOTION / "devices.py"], env=env, timeout=15))
    return {d["uuid"]: d["index"] for d in listing}


def probe(path, frames, rate):
    data = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_data_hash", "sha256", "-of", "json", path], timeout=30
        )
    )
    (v,) = data["streams"]
    expected = dict(
        codec_name="hevc",
        width=3840,
        height=2160,
        pix_fmt="yuv420p10le",
        profile="Main 10",
        r_frame_rate=f"{rate}/1001",
        avg_frame_rate=f"{rate}/1001",
        time_base=f"1/{rate}",
        color_space="bt709",
    )
    for k, w in expected.items():
        check(v.get(k) == w, f"{path.name}: wanted {k}={w}, got {v.get(k)}")
    check(
        int(v["nb_frames"]) == frames and int(v["start_pts"]) == 0 and int(v["duration_ts"]) == frames * 1001,
        "Source frame count or timing mismatch",
    )
    return v["extradata_hash"]


def check_output(path, frames):
    header = probe(path, frames, 60000)
    pts = sp.check_output(["ffprobe", "-v", "error", "-show_entries", "packet=pts", "-of", "csv=p=0", path], timeout=30)
    check(sorted(int(x) for x in pts.splitlines()) == list(range(0, frames * 1001, 1001)), "Nonuniform PTS")
    progress = sp.check_output(
        FF
        + [
            "-threads",
            "3",
            "-hwaccel",
            "none",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        text=True,
        timeout=300,
    )
    check(re.findall("^frame=(\\d+)", progress, re.M)[-1] == str(frames), "Decoded frame count mismatch")
    return header


@dataclass(frozen=True)
class Source:
    start: int
    end: int
    path: Path
    digest: str
    size: int

    def validate(self):
        check(
            regular(self.path).stat().st_size == self.size and sha(self.path) == self.digest, "Source digest mismatch"
        )
        probe(self.path, self.end - self.start, 24000)


@dataclass(frozen=True)
class Job:
    start: int
    end: int
    source: Source
    lookahead: Source | None

    @property
    def name(self):
        return f"{self.start:09}-{self.end:09}"

    @property
    def frames(self):
        return out_index(self.end) - out_index(self.start)

    def signature(self):
        return dict(
            start=self.start,
            end=self.end,
            frames=self.frames,
            source=self.source.digest,
            lookahead=self.lookahead.digest if self.lookahead else None,
        )


def plan(sources, total):
    for i, s in enumerate(sources):
        for a, b in split(s.start, s.end):
            nxt = None
            if b == s.end and b != total:
                if i + 1 == len(sources):
                    return
                nxt = sources[i + 1]
                check(nxt.start == b, "Lookahead is not contiguous")
            yield Job(a, b, s, nxt)


def decoder(job):
    s = job.source

    def inp(path):
        return ["-threads", "2", "-hwaccel", "none", "-i", path]

    args = FF + inp(s.path)
    trim = (
        f"[0:v]trim=start_frame={job.start - s.start}:end_frame={min(s.end, job.end + 1) - s.start},setpts=PTS-STARTPTS"
    )
    if job.lookahead:
        args += inp(job.lookahead.path)
        trim += "[a];[1:v]trim=end_frame=1,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0"
    elif job.end == s.end:
        trim += ",tpad=stop_mode=clone:stop=1"
    trim += f",scale=in_color_matrix=bt709:in_range=tv:out_range=full:flags={SCALE},format={PIX}[output]"
    return args + [
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        trim,
        "-map",
        "[output]",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]


def encoder(path):
    return (
        FF
        + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            PIX,
            "-s:v",
            "3840x2160",
            "-r",
            "60000/1001",
            "-i",
            "pipe:0",
            "-filter_threads",
            "2",
            "-vf",
            f"scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags={SCALE},format=yuv420p10le,setsar=1",
            "-pix_fmt",
            "yuv420p10le",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-fps_mode",
            "passthrough",
        ]
        + ENC
        + [path]
    )


def stream(job, path, cuts, env, uuid, progress):
    index = devices(env)[uuid]
    proc = []
    try:
        src = sp.Popen(decoder(job), stdout=sp.PIPE, env=env)
        proc.append(src)
        model = sp.Popen(
            [MOTION / "rife59", str(job.start), str(job.end), str(index), cuts, PIX],
            env=env,
            stdin=src.stdout,
            stdout=sp.PIPE,
            stderr=sp.PIPE,
        )
        proc.append(model)
        src.stdout.close()
        dst = sp.Popen(encoder(path), stdin=model.stdout, env=env)
        proc.append(dst)
        model.stdout.close()
        last = {}
        for line in model.stderr:
            if line.startswith(b"progress "):
                last = json.loads(line[9:])
                progress(last)
            elif not line.startswith(b"["):
                log("RIFE", line.decode(errors="replace").strip()[:240])
        codes = [p.wait(timeout=100) for p in proc]
        check(not any(codes), f"Decode, RIFE, encode return codes {codes}")
        check(last["through_frame"] == job.end and last["output_frames"] == job.frames, "Missing inference frames")
        return last
    finally:
        for p in reversed(proc):
            if p.poll() is None:
                p.terminate()
        for p in proc:
            try:
                p.wait(timeout=5)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
            for f in [p.stdout, p.stderr]:
                if f:
                    f.close()


class Part:
    def __init__(self, number, cfg, state, engine, destinations=None):
        self.number = number
        self.source = Path(cfg["checkpoints"])
        self.dest = Path(cfg["destination"])
        self.destinations = destinations or {self.dest.resolve()}
        self.original_dest = None
        self.total = int(cfg["frames"])
        self.directory = state / f"Part-{number}"
        private(self.directory)
        check(
            self.total > 0
            and self.dest.is_absolute()
            and self.dest.parent.is_dir()
            and self.dest.suffix.lower() == ".mkv"
            and self.source.is_absolute(),
            "Invalid source, destination or length",
        )
        self.cuts = self.directory / "cuts.txt"
        timeline = Path(cfg["cuts"])
        points = [int(round(float(s) * 24000 / 1001)) for s in regular(timeline).read_text().split()]
        check(all(0 <= n <= self.total for n in points), "Invalid scene markers")
        self.sig = cfg["source_sha256"]
        check(re.fullmatch("[0-9a-f]{64}", self.sig), "Invalid source hash")
        self.cuts_sha = sha(timeline)
        seal = dict(part=cfg, engine=engine, cuts=self.cuts_sha)
        self.seal = hashlib.sha256(json.dumps(seal, sort_keys=True).encode()).hexdigest()
        manifest = self.directory / "manifest.json"
        if manifest.exists():
            check(doc(manifest) == seal, "Refusing to mix motion jobs or configurations")
        else:
            check(not os.path.lexists(self.dest), "Destination already exists")
            check(not list(self.directory.glob("0*-*")), "Missing manifest")
            write(manifest, seal)
        text = "".join(f"{n}\n" for n in sorted(set(points)))
        if self.cuts.exists():
            check(regular(self.cuts).read_text() == text, "Cut list changed")
        else:
            self.cuts.write_text(text)
        self.jobs = []
        self.ready = 0
        self.accepted = {}
        self.header = None
        self.done = False
        self.mux = None
        self.scanned = None
        self.source_times = []
        self.refresh()
        valid = {job.name: job for job in self.jobs}
        for folder in sorted(self.directory.glob("[0-9]*-[0-9]*")):
            check(folder.name in valid and not folder.is_symlink(), "Orphan motion checkpoint")
            receipt = doc(folder / "receipt.json")
            video = folder / "video.mp4"
            check(
                sha(video) == receipt["sha256"] and video.stat().st_size == receipt["bytes"],
                "Damaged motion checkpoint",
            )
            self.accept(valid[folder.name], receipt)
        if (self.directory / "finished.json").exists():
            record = doc(self.directory / "finished.json")
            check(
                record["seal"] == self.seal and self.completed == self.total and record["sha256"] == sha(self.dest),
                "Completed interpolation changed",
            )
            self.done = True

    @property
    def completed(self):
        return sum(r["end"] - r["start"] for r in self.accepted.values())

    @property
    def count(self):
        return sum(r["frames"] for r in self.accepted.values())

    def accept(self, j, r):
        check(r["seal"] == self.seal and all(r[k] == v for k, v in j.signature().items()), "Motion receipt mismatch")
        check(self.header in (None, r["header"]), "HEVC configuration changed")
        self.header = r["header"]
        self.accepted[j.name] = r

    def refresh(self):
        if not self.source.exists() or not (self.source / "source.json").is_file():
            check(not self.ready, "Source disappeared")
            return
        stamp = self.source.stat().st_mtime_ns
        if self.scanned == stamp:
            return
        check(self.source.resolve() == self.source, "Source directory must be real")
        origin = doc(self.source / "source.json")
        check(origin["frames"] == self.total and origin["sha256"] == self.sig, "Wrong job in source folder")
        # Older renderers omit these fields. Keep their receipts compatible,
        # but honor all of the source identity information when available.
        check(origin.get("fps", "24000/1001") == "24000/1001", "Expected a 24000/1001 source")
        check(origin.get("profile", "flashvsr") == "flashvsr", "Expected a FlashVSR+ job")
        check(origin.get("cuts_sha256", self.cuts_sha) == self.cuts_sha, "Wrong scene cut list for source")
        if "destination" in origin:
            self.original_dest = Path(origin["destination"]).resolve()
            check(self.original_dest not in self.destinations, "Destination reserved for original master")
        sources = []
        cursor = 0
        times = []
        for rec in sorted(self.source.glob("?????????-?????????.json")):
            m = NAME.fullmatch(rec.name)
            if not m:
                continue
            a, b = map(int, m.groups())
            video = rec.with_suffix(".mp4")
            # A worker may be between linking its MP4 and publishing its receipt.
            if not video.exists():
                check(a >= self.ready, "A verified source is missing")
                return
            r = doc(rec)
            check(
                cursor == a == r["start"] and b == r["end"] and a < b <= self.total,
                "Invalid source checkpoint sequence",
            )
            check(regular(video).stat().st_size == r["bytes"], "Incorrect source size")
            sources.append(Source(a, b, video, r["sha256"], r["bytes"]))
            cursor = b
            if r.get("seconds", 0) > 0:
                times.append((b - a, r["seconds"]))
        jobs = list(plan(sources, self.total))
        check(cursor >= self.ready and jobs[: len(self.jobs)] == self.jobs, "Verified source changed")
        self.jobs = jobs
        self.ready = cursor
        self.source_times = times[-40:]
        self.scanned = stamp

    def render(self, job, env, uuid, worker):
        start = time.monotonic()
        job.source.validate()
        if job.lookahead:
            job.lookahead.validate()
        # A directory rename commits the video and its receipt together.
        with tempfile.TemporaryDirectory(dir=self.directory, prefix=".work-") as scratch:
            tmp = Path(scratch)
            video = tmp / "video.mp4"
            worker["phase"] = "running"
            progress = stream(
                job, video, self.cuts, env, uuid, lambda data: worker.update(through_frame=data["through_frame"])
            )
            worker["phase"] = "verifying"
            header = check_output(video, job.frames)
            check(self.header in (None, header), "Encoder parameters changed")
            duration = time.monotonic() - start
            r = dict(
                **job.signature(),
                seal=self.seal,
                header=header,
                sha256=sha(video),
                bytes=video.stat().st_size,
                gpu=uuid,
                seconds=duration,
                finished=now(),
                metrics=progress,
            )
            flush(video)
            write(tmp / "receipt.json", r)
            target = self.directory / job.name
            check(not os.path.lexists(target), "Existing checkpoint")
            tmp.rename(target)
            flush(self.directory)
        return r

    def master(self, verify=False):
        receipt = self.source / "finished.json"
        if self.completed != self.total or not receipt.is_file():
            return None
        data = doc(receipt)
        file = regular(Path(data["path"]))
        check(
            file.is_absolute()
            and file != self.dest
            and (self.original_dest is None or file.resolve() == self.original_dest)
            and data.get("source_sha256", self.sig) == self.sig
            and data["frames"] == self.total
            and file.stat().st_size == data["bytes"],
            "Invalid original completion receipt",
        )
        if verify and "sha256" in data:
            check(sha(file) == data["sha256"], "Original master digest mismatch")
        return file

    def finish(self, master):
        import motion_mux

        # Hash large originals in the assembly thread, outside the scheduling loop.
        check(master == self.master(verify=True), "Original completion receipt changed")
        segments = []
        for job in self.jobs:
            video = self.directory / job.name / "video.mp4"
            check(sha(video) == self.accepted[job.name]["sha256"], "Checkpoint payload mismatch before assembly")
            segments.append(video)
        check(self.count == out_index(self.total), "Output frame count mismatch")
        if os.path.lexists(self.dest):
            regular(self.dest)
            motion_mux.verify(master, segments, self.dest, self.count)
        else:
            motion_mux.assemble(master, segments, self.dest, self.count)
        write(
            self.directory / "finished.json",
            dict(
                path=str(self.dest),
                seal=self.seal,
                frames=self.count,
                bytes=self.dest.stat().st_size,
                sha256=sha(self.dest),
                finished=now(),
            ),
        )


def schedule_parts(parts, busy):
    for part in parts:
        if part.done:
            continue
        for job in part.jobs:
            if job.name not in part.accepted and (part.number, job.name) not in busy:
                return part, job
    return None


def eta(parts, rate, default):
    recent = [t for p in parts for t in p.source_times][-40:]
    upscale = sum(n for n, _ in recent) / sum(t for _, t in recent) if recent else default
    pipeline = 0
    elapsed = 0
    values = []
    for p in parts:
        pipeline += (p.total - p.ready) / upscale
        elapsed = max(pipeline, elapsed + (p.total - p.completed) / rate)
        values.append(round(elapsed))
    return values


class Worker:
    def __init__(self, config, state):
        self.state = state
        self.env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            RIFEMODEL=config["model"],
        )
        model = Path(config["model"])
        check(model.name == "rife-v4.26", "Expected RIFE 4.26")
        self.ids = config["gpus"]
        check(len(self.ids) == len(set(self.ids)) and len(self.ids) > 0, "GPU UUIDs must be unique")
        cards = gpu_stats()
        vk = devices(self.env)
        check(all(u in vk and u in cards for u in self.ids), "Configured GPU unavailable")
        engine = dict(
            version=1,
            model=[sha(model / f"flownet.{s}") for s in ("bin", "param")],
            helper=sha(MOTION / "rife59"),
            encode=ENC,
            format=PIX,
            scale=SCALE,
        )
        destinations = {Path(p["destination"]).resolve() for p in config["parts"]}
        self.parts = [Part(i, p, state, engine, destinations) for i, p in enumerate(config["parts"], 1)]
        self.running = {}
        self.gpus = {u: dict(phase="waiting") for u in self.ids}
        self.speeds = {u: [] for u in self.ids}
        for p in self.parts:
            for r in p.accepted.values():
                if r["gpu"] in self.speeds:
                    self.speeds[r["gpu"]].append((r["end"] - r["start"], r["seconds"]))
        self.reserve = int(config.get("reserve_gib", 30)) * GIB
        self.upscale = float(config.get("upscale_fps", 0.75))
        self.since = time.monotonic()

    def refresh(self):
        for p in self.parts:
            p.refresh()
            if p.mux and p.mux.done():
                p.mux.result()
                p.done = True
                p.mux = None
                log("verified both versions for part", p.number)
        for u, (part, j, t, started) in list(self.running.items()):
            if not t.done():
                if time.monotonic() - started > 1800:
                    raise TimeoutError("Stalled inference")
                continue
            r = t.result()
            part.accept(j, r)
            self.speeds[u].append((j.end - j.start, r["seconds"]))
            log("verified", part.number, j.name, u[:12], r["frames"], "frames", round(r["seconds"], 2), "s")
            del self.running[u]
            self.gpus[u] = dict(phase="waiting")

    def space(self):
        # Leave enough room for the independent, original-cadence writer and
        # all of its masters. Release the additional reserve as it completes.
        return self.reserve + sum(
            (p.total - p.ready) * 380000 + (0 if (p.source / "finished.json").is_file() else p.total * 380000 + 4 * GIB)
            for p in self.parts
        )

    def tick(self, pool):
        self.refresh()
        cards = gpu_stats()
        free = shutil.disk_usage(self.state).free
        pause = (self.state / "pause").exists() or STOP.is_set()
        low = free < self.space() + 3 * GIB
        for p in self.parts:
            if p.done or p.mux:
                continue
            if not pause and not low and (master := p.master()):
                need = sum(r["bytes"] for r in p.accepted.values()) + master.stat().st_size
                if shutil.disk_usage(p.dest.parent).free < self.space() + need + GIB:
                    low = True
                    break
                log("assembling", p.number)
                p.mux = pool.submit(p.finish, master)
        busy = {(p.number, j.name) for p, j, _, _ in self.running.values()}
        rates = []
        for u in self.ids:
            gpu = self.gpus[u]
            gpu.update(cards[u])
            if u not in self.running:
                gpu.update(phase="paused" if pause else "waiting", message="")
                if gpu["temperature_c"] >= 80 or gpu["free_mib"] < 4352:
                    gpu.update(phase="waiting", message="Waiting for temperature or VRAM headroom")
                elif not (pause or low) and (pair := schedule_parts(self.parts, busy)):
                    part, j = pair
                    busy.add((part.number, j.name))
                    gpu.update(phase="checking", part=part.number, start=j.start, end=j.end, through_frame=j.start)
                    log("starting", part.number, j.name, u[:12])
                    self.running[u] = (part, j, pool.submit(part.render, j, self.env, u, gpu), time.monotonic())
            history = self.speeds[u][-12:]
            if history:
                speed = sum(n for n, _ in history) / sum(s for _, s in history)
            else:
                speed = 0
            if u in self.running:
                _, job, _, since = self.running[u]
                dt = time.monotonic() - since
                if dt >= 10 and not history:
                    speed = (gpu["through_frame"] - job.start) / dt
            if speed:
                rates.append(speed)
            gpu["fps"] = round(speed, 3) if u in self.running else 0
        total_rate = sum(rates)
        active = bool(self.running)
        muxing = any(p.mux for p in self.parts)
        complete = all(p.done for p in self.parts)
        if complete:
            phase, msg = "done", "Both frame rates verified and saved."
        elif pause:
            phase, msg = (
                ("pausing", "Finishing in-flight checkpoints.")
                if active or muxing
                else ("paused", "Interpolation paused. Verified checkpoints retained.")
            )
        elif low:
            phase, msg = "waiting", "Low disk space. Capacity reserved for original masters."
        elif active:
            phase, msg = "running", "RIFE 4.26 · 4K HEVC Main 10 · Original masters preserved"
        elif muxing:
            phase, msg = "assembling", "Copying and verifying audio, subtitles and chapters."
        else:
            phase, msg = "waiting", "Waiting for verified 4K footage or an available GPU."
        times = (
            eta(self.parts, total_rate, self.upscale)
            if len(rates) == len(self.ids) and not pause and not low
            else [None] * len(self.parts)
        )
        rows = []
        for p, t in zip(self.parts, times):
            local = any(w[0] == p for w in self.running.values())
            stage = (
                "done"
                if p.done
                else "assembling"
                if p.mux
                else "paused"
                if pause and not local
                else "running"
                if local
                else "waiting"
            )
            rows.append(
                dict(
                    part=p.number,
                    phase=stage,
                    total=p.total,
                    completed=p.completed,
                    ready=p.ready,
                    total_output=out_index(p.total),
                    completed_output=p.count,
                    filename=p.dest.name,
                    eta_seconds=t,
                )
            )
        write(
            self.state / "status.json",
            dict(
                updated=now(),
                phase=phase,
                message=msg,
                parts=rows,
                gpus=list(self.gpus.values()),
                fps=round(sum(g["fps"] for g in self.gpus.values()), 3),
                eta_seconds=times[-1],
            ),
        )
        return complete

    def run(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.ids) + 1) as pool:
            while not STOP.is_set():
                if self.tick(pool):
                    return
                STOP.wait(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = doc(args.config)
    state = Path(config["state"])
    validate_paths(state, config["parts"])
    private(state)
    with (state / "worker.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: STOP.set())
        try:
            Worker(config, state).run()
        except Exception:
            write(
                state / "status.json",
                dict(
                    updated=now(),
                    phase="error",
                    message="Interpolation stopped. See worker log. Verified checkpoints retained.",
                    parts=[],
                    gpus=[],
                ),
            )
            raise


if __name__ == "__main__":
    os.umask(0o077)
    main()
