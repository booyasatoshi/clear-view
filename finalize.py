"""Verify the complete checkpoint chain and publish a Matroska without overwriting."""

from fractions import Fraction
import hashlib
import json
import os
import re
import stat
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

import audio_tracks


def require(condition, why):
    if not condition:
        raise ValueError(why)


def probe(path):
    return json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-show_streams",
                "-show_chapters",
                "-show_data_hash",
                "sha256",
                "-of",
                "json",
                str(path),
            ]
        )
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def streams(info, kind):
    return [s for s in info["streams"] if s["codec_type"] == kind]


def manifest(folder, frames, fps):
    lines = ["ffconcat version 1.0"]
    end = size = 0
    signature = None
    for record in sorted(folder.glob("[0-9]*-[0-9]*.json")):
        row = json.loads(record.read_text())
        a, b = row["start"], row["end"]
        file = record.with_suffix(".mp4")
        require(
            a == end and a < b <= frames and file.name == f"{a:09}-{b:09}.mp4",
            "Gap, overlap or invalid name",
        )
        require(
            not file.is_symlink()
            and file.stat().st_size == row["bytes"]
            and digest(file) == row["sha256"],
            "Changed checkpoint",
        )
        (video,) = probe(file)["streams"]
        require(
            video["codec_name"] == "hevc"
            and video["width"] == 3840
            and video["height"] == 2160
            and int(video["nb_frames"]) == b - a
            and Fraction(video["time_base"]) * int(video["duration_ts"]) == (b - a) / fps,
            "Unexpected segment timing or format",
        )
        if signature is None:
            signature = video["extradata_hash"]
        require(video["extradata_hash"] == signature, "Changed HEVC parameters")
        # Difference rounded absolute times to prevent a microsecond error per segment.
        duration = round(b * 1_000_000 / fps) - round(a * 1_000_000 / fps)
        lines.extend(
            [f"file {file.name}", f"duration {duration // 1000000}.{duration % 1000000:06d}"]
        )
        end, size = b, size + row["bytes"]
    require(end == frames, "Incomplete video")
    return "\n".join(lines) + "\n", size


def verify(target, original, count, fps, audio=None, samples=None):
    info = probe(target)
    vs = streams(info, "video")
    require(
        vs and vs[0]["codec_name"] == "hevc" and vs[0]["width"] == 3840 and vs[0]["height"] == 2160,
        "Unexpected final video",
    )
    if audio is not None:
        audio_tracks.verify(target, original["streams"], info["streams"], audio, samples)
    for kind in ("audio", "subtitle", "attachment"):
        if kind == "audio" and audio is not None:
            continue
        incoming, result = streams(original, kind), streams(info, kind)
        require(len(result) == len(incoming), f"Missing {kind} track")
        for a, b in zip(incoming, result):
            expected = "subrip" if a["codec_name"] == "mov_text" else a["codec_name"]
            require(b["codec_name"] == expected, f"Unexpected {kind} codec")
            if kind == "audio":
                require(a["channels"] == b["channels"], "Audio channel mismatch")
    require(
        len(info.get("chapters", [])) == len(original.get("chapters", [])), "Chapter count changed"
    )
    pts = sp.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
            target,
        ],
        text=True,
    )
    times = sorted(int(s.split(",")[0]) for s in pts.splitlines() if s.strip())
    require(len(times) == count, "Wrong final frame count")
    scale = Fraction(vs[0]["time_base"])
    require(
        all(
            abs((p - times[0]) * scale - i / fps) <= Fraction(1, 1000) for i, p in enumerate(times)
        ),
        "Unexpected video cadence",
    )


def identity(st):
    return [st.st_dev, st.st_ino]


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def journal(path, record):
    # A crash before link leaves no authoritative receipt. Once linked, the
    # verified file can be recovered even if the final pathname is still absent.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as f:
        json.dump(record, f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    sync_dir(path.parent)


def matches(path, proof):
    st = path.lstat()
    return (
        stat.S_ISREG(st.st_mode)
        and identity(st) == proof["file_id"]
        and st.st_size == proof["bytes"] > 0
        and digest(path) == proof["sha256"]
    )


def publish(tmp, dst, directory):
    # Pin the original directory and never replace any existing name.
    fd = os.open(dst.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        require(identity(os.fstat(fd)) == directory, "Destination folder changed")
        os.link(tmp, dst.name, dst_dir_fd=fd, follow_symlinks=False)
        os.fsync(fd)
    finally:
        os.close(fd)


def recover(journal_path, job, dst, directory):
    require(stat.S_ISREG(journal_path.lstat().st_mode), "Invalid publication journal")
    proof = json.loads(journal_path.read_text())
    require(
        proof["directory_id"] == directory
        and proof["path"] == str(dst)
        and proof["frames"] == job["frames"]
        and proof["source_sha256"] == job["sha256"]
        and proof.get("audio") == job.get("audio")
        and proof.get("audio_samples") == job.get("audio_samples")
        and proof["id"] == job["id"],
        "Unrelated publication journal",
    )
    require(re.fullmatch(r"[.]clear-view-[a-z0-9_]+", proof["stage"]), "Invalid staging name")
    stage = dst.parent / proof["stage"]
    tmp = stage / "output.mkv"
    if os.path.lexists(stage):
        require(
            stat.S_ISDIR(stage.lstat().st_mode) and identity(stage.stat()) == proof["stage_id"],
            "Staging directory changed",
        )
    if os.path.lexists(dst):
        require(matches(dst, proof), "Destination conflicts with verified publication")
    elif os.path.lexists(tmp):
        require(matches(tmp, proof), "Staged publication changed")
        publish(tmp, dst, directory)
    else:
        # A handled failure may have cleaned its temporary directory. Re-mux
        # only after proving neither the destination nor staged file exists.
        journal_path.unlink()
        sync_dir(journal_path.parent)
        return False
    if os.path.lexists(tmp):
        require(
            stat.S_ISREG(tmp.lstat().st_mode) and tmp.samefile(dst),
            "Refusing to remove unrelated staged file",
        )
        tmp.unlink()
        stage.rmdir()
    sync_dir(dst.parent)
    return True


def finalize(root):
    job = json.loads((root / "job.json").read_text())
    source, dst = Path(job["source"]), Path(job["destination"])
    fps = Fraction(job["fps"])
    require(dst.suffix.lower() == ".mkv" and source != dst, "Expected a distinct MKV destination")
    require(
        dst.parent.resolve(strict=True) == dst.parent and not source.is_symlink(),
        "Path changed while processing",
    )
    directory = identity(dst.parent.stat())
    if "directory_id" in job:
        require(directory == job["directory_id"], "Destination folder changed")
    require(digest(source) == job["sha256"], "Source changed during rendering")
    folder = root / "output/Part-1"
    pending = folder / ".pending" / "mux.json"
    if os.path.lexists(pending) and recover(pending, job, dst, directory):
        return
    require(not os.path.lexists(dst), "Destination already exists")
    data, size = manifest(folder, job["frames"], fps)
    original = probe(source)
    audio = samples = None
    # Requests queued by older clients retain the original stream-copy behavior.
    audio_args = ["-map", "1:a?"]
    if "audio" in job:
        audio = audio_tracks.validate(original["streams"], job["audio"])
        samples = job.get("audio_samples")
        if samples is None:
            samples = audio_tracks.sample_counts(source, audio, original["streams"])
        audio_args = audio_tracks.options(original["streams"], audio, samples)
        size += audio_tracks.extra_bytes(audio, samples)
    if shutil.disk_usage(dst.parent).free < size + (1 << 30):
        raise SystemExit(75)
    with (
        tempfile.NamedTemporaryFile(mode="w", dir=folder, suffix=".ffconcat") as index,
        tempfile.TemporaryDirectory(prefix=".clear-view-", dir=dst.parent) as stage,
    ):
        index.write(data)
        index.flush()
        tmp = Path(stage) / "output.mkv"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-xerror",
            "-f",
            "concat",
            "-safe",
            "1",
            "-protocol_whitelist",
            "file",
            "-i",
            index.name,
            "-protocol_whitelist",
            "file",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            *audio_args,
            "-map",
            "1:s?",
            "-map",
            "1:t?",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
        ]
        for i, s in enumerate(streams(original, "subtitle")):
            if s["codec_name"] == "mov_text":
                cmd.extend([f"-c:s:{i}", "srt"])
        sp.run([*cmd, str(tmp)], check=True)
        verify(tmp, original, job["frames"], fps, audio, samples)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        sync_dir(stage)
        sync_dir(dst.parent)
        st = tmp.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_size > 0, "Missing final video")
        journal(
            pending,
            {
                "id": job["id"],
                "path": str(dst),
                "frames": job["frames"],
                "source_sha256": job["sha256"],
                "audio": job.get("audio"),
                "audio_samples": job.get("audio_samples"),
                "sha256": digest(tmp),
                "bytes": st.st_size,
                "file_id": identity(st),
                "directory_id": directory,
                "stage": tmp.parent.name,
                "stage_id": identity(tmp.parent.stat()),
            },
        )
        publish(tmp, dst, directory)


if __name__ == "__main__":
    finalize(Path(sys.argv[1]).resolve(strict=True))
