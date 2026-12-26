"""Single-writer local job spool. Each request owns an independent Rust checkpoint tree."""

from fractions import Fraction
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess as sp
import tempfile
import threading
import time
import traceback

import audio_tracks

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "engine/target/release/clear-view-engine"
EXTENSIONS = {".mkv", ".mp4", ".mov", ".m4v", ".webm"}
RATES = {"24000/1001", "24/1", "25/1", "30000/1001", "30/1", "50/1", "60000/1001", "60/1"}


class Invalid(ValueError):
    """A validation message safe to display to the submitting browser."""


def require(test, message):
    if not test:
        raise Invalid(message)


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data if isinstance(data, bytes) else json.dumps(data).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def visible(name):
    return bool(name and not name.startswith(".") and "\\" not in name and name.isprintable())


def signature(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def revision(identity):
    """Opaque revision for the source whose tracks were displayed by the picker."""
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def probe(path, profile):
    try:
        streams = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    "matroska,webm,mov,mp4,m4a,3gp,3g2,mj2",
                    "-show_streams",
                    "-of",
                    "json",
                    path,
                ],
                timeout=12,
                stderr=sp.DEVNULL,
            )
        )["streams"]
        info = next(s for s in streams if s.get("codec_type") == "video")
    except (sp.SubprocessError, ValueError, KeyError, StopIteration):
        raise Invalid("Choose a readable local MKV, MP4, MOV, M4V or WebM video.") from None
    w, h = info.get("width", 0), info.get("height", 0)
    require(
        w
        and w * 9 == h * 16
        and not (w % 2 or h % 2)
        and w <= 3840
        and info.get("sample_aspect_ratio", "1:1") in ("1:1", "N/A")
        and not any(s.get("rotation") for s in info.get("side_data_list", [])),
        "Choose a square-pixel 16:9 video with even dimensions up to 3840 × 2160 and no rotation.",
    )
    require(profile == "demo" or w == 1920, "FlashVSR+ requires a 1920 × 1080 source.")
    require(
        info.get("field_order", "unknown") in ("progressive", "unknown")
        and info.get("color_transfer", "bt709") in ("bt709", "unknown", "iec61966-2-1")
        and info.get("color_space", "bt709") in ("bt709", "unknown")
        and info.get("color_range", "tv") != "pc",
        "Choose a progressive SDR video in limited-range BT.709.",
    )
    require(
        abs(float(info.get("start_time") or 0)) <= 0.002,
        "Video must start at zero. Normalize the track timestamps first.",
    )
    fps = info.get("r_frame_rate")
    require(fps in RATES, "Supported frame rates are 23.976, 24, 25, 29.97, 30, 50, 59.94 and 60.")
    return fps, streams


def scan(source, rate, log):
    """Count decoded frames and detect VFR and scene boundaries in one CPU pass."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-xerror",
        "-nostats",
        "-threads",
        "3",
        "-protocol_whitelist",
        "file",
        "-hwaccel",
        "none",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-filter_threads",
        "2",
        "-vf",
        "scale=320:180:flags=fast_bilinear,scdet=threshold=10,settb=1/1000000,showinfo=checksum=0",
        "-fps_mode",
        "passthrough",
        "-f",
        "null",
        "-",
    ]
    n, cuts = 0, []
    with sp.Popen(
        cmd, stderr=sp.PIPE, text=True, errors="replace", env=dict(os.environ, LC_ALL="C")
    ) as p:
        try:
            for line in p.stderr:
                if line.startswith("[Parsed_showinfo_"):
                    m = re.search(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s", line)
                    if m:
                        require(
                            int(m[1]) == n and abs(int(m[2]) - n * 1e6 / rate) <= 2000,
                            "Variable cadence or discontinuous timestamps detected.",
                        )
                        n += 1
                elif line.startswith("[Parsed_scdet_") and "lavfi.scd.time:" in line:
                    cuts.append(f"{n / rate:.9f}\n")
                elif "error" in line.lower():
                    print(line, file=log)
        except BaseException:
            p.kill()
            raise
        require(p.wait() == 0 and n, "Source decoding failed during preparation.")
    return n, "".join(cuts).encode()


class Queue:
    def __init__(self, state, sources, outputs, profile, gpu, legacy=None):
        self.state, self.profile, self.gpu, self.legacy = state, profile, gpu, legacy
        self.roots = {"source": sources, "destination": outputs}
        self.spool = state / "jobs"
        self.spool.mkdir(exist_ok=True, mode=0o700)
        self.guard = (state / "dashboard.lock").open("a")
        fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock = threading.RLock()
        self.awake = threading.Event()
        self.probing = threading.BoundedSemaphore(2)
        for f in self.entries():
            # Reconcile a process exit between a Rust receipt and a supervisor write.
            d = read(f / "queue.json")
            if d.get("state") in (None, "preparing", "running"):
                phase = read(f / "status.json").get("phase")
                if (f / "done").exists():
                    self.mark(f, "finished")
                elif phase == "paused":
                    self.mark(f, "paused")
                else:
                    self.mark(f, "queued")

    def blocked(self):
        return self.legacy is not None and self.legacy.active()

    def entries(self):
        return sorted(x.parent for x in self.spool.glob("*/request.json"))

    def locate(self, kind, raw):
        require(
            isinstance(raw, str) and raw.startswith("/") and len(raw) <= 4096 and raw.isprintable(),
            "Use a full path on the server.",
        )
        path = Path(raw)
        root = next((r for r in self.roots[kind] if path.is_relative_to(r)), None)
        require(
            root and all(visible(n) for n in path.relative_to(root).parts),
            "Choose a path inside an allowed folder.",
        )
        try:
            canonical = path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise Invalid(
                "The file or folder is unavailable. Check the path and permissions."
            ) from None
        require(canonical == path, "Choose a path without symbolic links.")
        return path, root

    def browse(self, kind, path):
        require(kind in ("source", "destination"), "Choose a valid browser.")
        response = dict(path="", parent=None, dirs=[], files=[], profile=self.profile)
        if path == "":
            response["dirs"] = [dict(path=str(p), name=str(p)) for p in self.roots[kind]]
            return response
        folder, root = self.locate(kind, path)
        require(folder.is_dir(), "Choose an existing folder.")
        response.update(path=str(folder), parent="" if folder == root else str(folder.parent))
        for p in sorted(folder.iterdir(), key=lambda x: x.name.casefold()):
            if visible(p.name) and not p.is_symlink():
                if p.is_dir():
                    response["dirs"].append(dict(path=str(p), name=p.name))
                elif kind == "source" and p.suffix.lower() in EXTENSIONS and p.is_file():
                    response["files"].append(dict(path=str(p), name=p.name, bytes=p.stat().st_size))
        return response

    def source_file(self, source):
        src, _ = self.locate("source", source)
        require(
            src.is_file() and src.suffix.lower() in EXTENSIONS, "Choose a supported video file."
        )
        return src

    def check_media(self, src):
        identity = signature(src)
        require(self.probing.acquire(False), "Another file is being checked. Try again shortly.")
        try:
            fps, streams = probe(src, self.profile)
            require(signature(src) == identity, "The source changed. Choose the video again.")
            return identity, fps, streams
        finally:
            self.probing.release()

    def inspect(self, source):
        identity, _, streams = self.check_media(self.source_file(source))
        return dict(audio_tracks.describe(streams), revision=revision(identity))

    def validate(self, source, directory, filename):
        src = self.source_file(source)
        dest, _ = self.locate("destination", directory)
        require(dest.is_dir() and os.access(dest, os.W_OK | os.X_OK), "Choose a writable folder.")
        require(
            isinstance(filename, str)
            and visible(filename)
            and filename == filename.strip()
            and "/" not in filename
            and len(filename.encode()) <= 255
            and Path(filename).suffix.lower() == ".mkv",
            "Use a single filename ending in .mkv.",
        )
        dst = dest / (filename[:-4] + ".mkv")
        require(
            not os.path.lexists(dst) and not os.path.lexists(dest / filename),
            "Output already exists. Choose a new filename.",
        )
        return src, dst

    def add(self, source, directory, filename, audio=None, expected_revision=None):
        src, dst = self.validate(source, directory, filename)
        identity, fps, streams = self.check_media(src)
        require(
            expected_revision is None or expected_revision == revision(identity),
            "The source changed. Choose the video again to refresh its audio tracks.",
        )
        options = {}
        if audio is not None:
            try:
                options["audio"] = audio_tracks.validate(streams, audio)
            except ValueError as exc:
                raise Invalid(str(exc)) from None
        with self.lock:
            require(
                all(
                    read(f / "request.json")["destination"] != str(dst)
                    for f in self.entries()
                    if not (f / "done").exists()
                ),
                "That output is already reserved by a job.",
            )
            ident = f"{time.time_ns()}-{secrets.token_hex(5)}"
            folder = self.spool / ident
            folder.mkdir(mode=0o700)
            atomic(
                folder / "request.json",
                dict(
                    id=ident,
                    source=str(src),
                    destination=str(dst),
                    directory_id=signature(dst.parent)[:2],
                    identity=identity,
                    profile=self.profile,
                    gpu=self.gpu,
                    fps=fps,
                    **options,
                ),
            )
            self.mark(folder, "queued")
        self.awake.set()
        return dict(message=f"Queued {src.name} for 4K output.", id=ident)

    def request(self, data):
        require(isinstance(data, dict), "Invalid job request.")
        if data.get("action") == "browse" and set(data) == {"action", "kind", "path"}:
            return self.browse(data["kind"], data["path"])
        if data.get("action") == "inspect" and set(data) == {"action", "source"}:
            return self.inspect(data["source"])
        fields = {"action", "source", "directory", "filename"}
        if data.get("action") == "add" and set(data) in (
            fields,
            fields | {"audio"},
            fields | {"audio", "revision"},
        ):
            if "audio" in data:
                require(isinstance(data["audio"], dict), "Choose valid audio tracks.")
            if "revision" in data:
                require(isinstance(data["revision"], str), "Invalid source revision.")
            return self.add(
                data["source"],
                data["directory"],
                data["filename"],
                data.get("audio"),
                data.get("revision"),
            )
        raise Invalid("Invalid job request.")

    def mark(self, folder, state, message=""):
        atomic(folder / "queue.json", dict(state=state, message=message))

    def listing(self):
        with self.lock:
            jobs = []
            for f in self.entries():
                r = read(f / "request.json")
                jobs.append(
                    dict(
                        id=f.name,
                        name=Path(r["source"]).name,
                        output=Path(r["destination"]).name,
                        **({"audio": r["audio"]} if "audio" in r else {}),
                        **read(f / "queue.json"),
                    )
                )
            return jobs

    def current(self):
        return next(
            (f for f in self.entries() if read(f / "queue.json")["state"] != "finished"), None
        )

    def act(self, action, target=None):
        if self.blocked():
            if target not in (None, "legacy"):
                return False, "The active job has changed."
            return self.legacy.act(action)
        with self.lock:
            f = self.current()
            if f and target in (None, f.name):
                state = read(f / "queue.json")["state"]
                if action == "resume" and state in ("paused", "waiting", "error"):
                    (f / "pause.json").unlink(missing_ok=True)
                    self.mark(f, "queued")
                    self.awake.set()
                    return True, "Resume requested. Verified checkpoints will be retained."
                if state == "running":
                    if action in ("pause", "scene"):
                        atomic(f / "pause.json", dict(kind=action))
                        return True, "Pause requested. Waiting for the next safe checkpoint."
                    if action == "cancel" and (f / "pause.json").exists():
                        (f / "pause.json").unlink(missing_ok=True)
                        return True, "Pause request withdrawn."
        return False, "The job state has changed. Refresh and try again."

    def render(self, f, log):
        request = read(f / "request.json")
        dest = Path(request["destination"])
        src = Path(request["source"])
        self.locate("source", str(src))
        self.locate("destination", str(dest.parent))
        require(
            request["profile"] == self.profile and request["gpu"] == self.gpu,
            "Restart the dashboard with the original GPU and profile for this queue.",
        )
        require(
            signature(src) == request["identity"]
            and signature(dest.parent)[:2] == request["directory_id"],
            "The source or output directory changed. Restore the original before resuming.",
        )
        if (
            not (f / "output/Part-1/.pending/mux.json").exists()
            and not (f / "output/Part-1/finished.json").exists()
        ):
            require(
                not os.path.lexists(dest),
                "The output path is now occupied. Move the other file before retrying.",
            )
        if (f / "job.json").exists():
            require(
                read(f / "job.json").get("audio") == request.get("audio"),
                "The audio selection changed after preparation. Restore the original job records.",
            )
        else:
            self.validate(str(src), str(dest.parent), dest.name)
            details = {}
            if "audio" in request:
                try:
                    details["audio_samples"] = audio_tracks.sample_counts(src, request["audio"])
                except ValueError as exc:
                    raise Invalid(str(exc)) from None
            with src.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            frames, cuts = scan(src, float(Fraction(request["fps"])), log)
            require(signature(src) == request["identity"], "The input changed during preparation.")
            atomic(f / "cuts.txt", cuts)
            atomic(
                f / "job.json",
                dict(
                    **request,
                    **details,
                    frames=frames,
                    sha256=digest,
                    cuts_sha256=hashlib.sha256(cuts).hexdigest(),
                ),
            )
        self.mark(f, "running")
        rc = sp.run(
            [ENGINE, "run", f],
            stdin=sp.DEVNULL,
            stdout=log,
            stderr=sp.STDOUT,
            pass_fds=(self.guard.fileno(),),
        ).returncode
        phase = read(f / "status.json").get("phase")
        if rc == 0 and (f / "done").is_file():
            self.mark(f, "finished")
        elif rc == 0 and phase == "paused":
            self.mark(f, "paused")
        elif phase == "waiting":
            self.mark(f, "waiting", "Check GPU memory, host RAM and disk space, then resume.")
        else:
            self.mark(f, "error", "Engine stopped. Check the local job log before resuming.")

    def worker(self):
        while True:
            self.awake.clear()
            with self.lock:
                f = None if self.blocked() else self.current()
                if f and read(f / "queue.json")["state"] == "queued":
                    self.mark(f, "preparing")
                else:
                    f = None
            if not f:
                self.awake.wait(5)
                continue
            with (f / "worker.log").open("a", buffering=1) as log:
                try:
                    self.render(f, log)
                except Exception as exc:
                    traceback.print_exc(file=log)
                    self.mark(
                        f,
                        "error",
                        str(exc)
                        if isinstance(exc, Invalid)
                        else "Cannot start job. Check the local worker log.",
                    )
