# SPDX-License-Identifier: Apache-2.0
"""Publish a second, 60000/1001 Matroska from ordered Main 10 checkpoints.

The caller authenticates and orders the MP4s. Neither the input checkpoints nor
the 24000/1001 master are ever modified. The frame count is in OUTPUT frames.
"""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

SIZE = (3840, 2160)
RATE = Fraction(60000, 1001)
PROBE = ["ffprobe", "-v", "error", "-protocol_whitelist", "file"]
PACKETS = [
    "-show_packets",
    "-show_entries",
    "packet=stream_index,pts,duration,data_hash:packet_side_data=",
]
HASH = ["-show_data_hash", "sha256"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file(path):
    _require(stat.S_ISREG(path.lstat().st_mode), f"Expected a regular file at {path}")
    return path.absolute()


def _probe(path, *, segment=False):
    args = PACKETS if segment else ["-show_chapters", "-show_format"]
    return json.loads(subprocess.check_output([*PROBE, *args, "-show_streams", *HASH, "-of", "json", _file(path)]))


def _video(info, rate):
    (video,) = [s for s in info["streams"] if s["codec_type"] == "video" and not s["disposition"]["attached_pic"]]
    # MKV DefaultDuration is integral nanoseconds. ffprobe sometimes reports
    # 19001/317 for 59.94 fps. Every presentation timestamp is checked below.
    _require(
        video["codec_name"] == "hevc"
        and video["profile"] == "Main 10"
        and video["pix_fmt"] == "yuv420p10le"
        and (video["width"], video["height"]) == SIZE
        and abs(Fraction(video["avg_frame_rate"]) - rate) < Fraction(1, 10000)
        and int(video["start_pts"]) == 0,
        f"Expected zero-based HEVC Main 10 at {rate}",
    )
    return video


def _time_us(frame):
    return (frame * 1001 * 1_000_000 + 30000) // 60000


def _frame(digest, stamp, payload):
    _require(payload.startswith("SHA256:"), "Missing packet checksum")
    digest.update(f"{stamp}:{payload}\n".encode("ascii"))


def _checkpoints(segments, frames, stage=None):
    """Hash frames with their expected Matroska PTS in coded order, including B-frames."""
    _require(frames > 0, "No output frames")
    signature = None
    video_hash = hashlib.sha256()
    lines = ["ffconcat version 1.0"]
    first = 0
    for i, path in enumerate(segments):
        info = _probe(path, segment=True)
        stream = _video(info, RATE)
        count = int(stream["nb_frames"])
        packets = info["packets"]
        _require(
            len(info["streams"]) == 1
            and stream["time_base"] == "1/60000"
            and int(stream["duration_ts"]) == 1001 * count
            and len(packets) == count > 0
            and sorted(p["pts"] for p in packets) == list(range(0, count * 1001, 1001)),
            f"Invalid checkpoint timing or frame count in {path}",
        )
        if signature is None:
            signature = stream["extradata_hash"]
        _require(signature == stream["extradata_hash"], "HEVC configuration changed")
        for packet in packets:
            # FFmpeg rounds a half millisecond up. Use the absolute frame number
            # even at joins between segments with different lengths.
            stamp = (first * 1001 + packet["pts"] + 30) // 60
            _frame(video_hash, stamp, packet["data_hash"])
        if stage is not None:
            # Keep unevaluated filenames out of ffconcat, with safe mode enabled.
            name = f"{i:09}.mp4"
            (stage / name).symlink_to(path.absolute())
            duration = _time_us(first + count) - _time_us(first)
            lines += [f"file {name}", f"duration {duration // 1000000}.{duration % 1000000:06}"]
        first += count
    _require(first == frames, f"Expected {frames} output frames, got {first}")
    if stage is not None:
        (stage / "inputs.ffconcat").write_text("\n".join(lines) + "\n", encoding="ascii")
    return signature, video_hash.digest()


def _inventory(path, info, video):
    """Stream per-track packet checksums, including subtitle times, in bounded memory."""
    streams = info["streams"]
    timed = [s for s in streams if s["codec_type"] != "attachment" and not s["disposition"]["attached_pic"]]
    _require(all(s["time_base"] == "1/1000" for s in timed), "Expected MKV millisecond timestamps")
    hashes = [hashlib.sha256() for s in streams]
    counts = [0] * len(streams)
    cmd = [*PROBE, *PACKETS, *HASH, "-of", "compact=p=0:nk=1", _file(path)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        try:
            for row in process.stdout:
                index, stamp, duration, payload = row.rstrip().decode("ascii").split("|")
                i = int(index)
                counts[i] += 1
                if i == video["index"]:
                    _frame(hashes[i], int(stamp), payload)
                else:
                    _require(payload.startswith("SHA256:"), "Missing packet checksum")
                    hashes[i].update(f"{stamp}:{duration}:{payload}\n".encode("ascii"))
        except BaseException:
            process.kill()
            raise
        _require(process.wait() == 0, f"Packet verification failed for {path}")
    return [(count, digest.digest()) for count, digest in zip(counts, hashes)]


def _metadata(source, output, *, video=False):
    # The muxer generates duration and encoder tags; video statistics inherited
    # from the 23.976 fps stream would be wrong for the new stream.
    ignore = {"duration", "encoder"}
    if video:
        ignore.update(
            {
                "number_of_frames",
                "number_of_bytes",
                "bps",
                "_statistics_writing_app",
                "_statistics_writing_date_utc",
                "_statistics_tags",
            }
        )
    actual = {k.lower(): v for k, v in output.get("tags", {}).items()}
    for key, value in source.get("tags", {}).items():
        if key.lower() not in ignore:
            _require(actual.get(key.lower()) == value, f"Lost metadata field {key}")


def _verify(master, original, target, frames, expected):
    info = _probe(target)
    source = _video(original, RATE * Fraction(2, 5))
    result = _video(info, RATE)
    _require(len(original["streams"]) == len(info["streams"]), "Changed number of streams")
    _require(result["extradata_hash"] == expected[0], "Final HEVC configuration changed")
    _require(result["tags"]["NUMBER_OF_FRAMES"] == str(frames), "Wrong final frame-count tag")
    _metadata(original["format"], info["format"])

    def chapters(data):
        return [(c["start_time"], c["end_time"], c.get("tags", {})) for c in data["chapters"]]

    _require(chapters(info) == chapters(original), "Chapters changed")
    before = _inventory(master, original, source)
    after = _inventory(target, info, result)
    for old, new in zip(original["streams"], info["streams"]):
        i = old["index"]
        _require(old["disposition"] == new["disposition"], f"Track {i} disposition changed")
        _metadata(old, new, video=old is source)
        if old is source:
            _require(
                new is result and abs(before[i][0] * 5 - frames * 2) <= 1,
                "Video length does not match the original master",
            )
            _require(after[i] == (frames, expected[1]), "Video packet content or timing changed")
        else:
            for key in ("codec_type", "codec_name", "channels", "channel_layout", "sample_rate", "extradata_hash"):
                _require(old.get(key) == new.get(key), f"Track {i} changed {key}")
            _require(before[i] == after[i], f"Track {i} packet content or timing changed")


def verify(master: Path, segments: list[Path], target: Path, frames: int) -> None:
    """Revalidate an existing publication, e.g. after a crash before the job receipt."""
    _file(target)
    _verify(master, _probe(master), target, frames, _checkpoints(segments, frames))


def _maps(info, primary, frames):
    # Map by index to preserve ordering, repeated codecs, covers and attachments.
    args = ["-map_metadata", "1", "-map_chapters", "1"]
    for stream in info["streams"]:
        i = stream["index"]
        flags = "+".join(k for k, v in stream["disposition"].items() if v)
        args += [
            "-map",
            "0:v:0" if stream is primary else f"1:{i}",
            f"-map_metadata:s:{i}",
            f"1:s:{i}",
            f"-disposition:{i}",
            flags or "0",
        ]
        if stream is primary:
            for tag in (
                "NUMBER_OF_BYTES",
                "BPS",
                "_STATISTICS_WRITING_APP",
                "_STATISTICS_WRITING_DATE_UTC",
                "_STATISTICS_TAGS",
            ):
                args += [f"-metadata:s:{i}", f"{tag}="]
            args += [f"-metadata:s:{i}", f"NUMBER_OF_FRAMES={frames}"]
    return args


def assemble(master: Path, segments: list[Path], target: Path, frames: int) -> None:
    """Publish only after stream, metadata, frame timing and payload verification."""
    _require(target.suffix.lower() == ".mkv", "Expected a Matroska output")
    if os.path.lexists(target):
        raise FileExistsError(target)
    original = _probe(master)
    primary = _video(original, RATE * Fraction(2, 5))
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".clear-view-motion-") as folder:
        stage = Path(folder).absolute()
        expected = _checkpoints(segments, frames, stage)
        output = stage / "video.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-n",
                "-loglevel",
                "error",
                "-xerror",
                "-copyts",
                "-protocol_whitelist",
                "file",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                stage / "inputs.ffconcat",
                "-protocol_whitelist",
                "file",
                "-i",
                master.absolute(),
                *_maps(original, primary, frames),
                "-c",
                "copy",
                "-avoid_negative_ts",
                "disabled",
                output,
            ],
            check=True,
        )
        _verify(master, original, output, frames, expected)
        with output.open("rb") as f:
            os.fsync(f.fileno())
        fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.link(output, target.name, dst_dir_fd=fd)
            os.fsync(fd)
        finally:
            os.close(fd)
