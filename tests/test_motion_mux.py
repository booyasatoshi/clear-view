# SPDX-License-Identifier: Apache-2.0
"""Tiny CPU-only integration tests of independent interpolation publication."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import motion_mux as mux


def ffmpeg(*args):
    subprocess.run([
        "ffmpeg", "-nostdin", "-n", "-v", "error", "-filter_threads", "1", *args
    ], check=True)


def encode(path, color, count, rate, bframes):
    ffmpeg(
        "-f", "lavfi", "-i", f"color={color}:s=160x96:r={rate}/1001",
        "-frames:v", str(count), "-c:v", "libx265", "-preset", "ultrafast",
        "-x265-params", f"pools=none:frame-threads=1:log-level=error:bframes={bframes}",
        "-pix_fmt", "yuv420p10le", "-color_primaries", "bt709", "-colorspace", "bt709",
        "-color_trc", "bt709", "-video_track_timescale", str(rate), "-tag:v", "hvc1", path,
    )


def master_file(folder):
    video, master = folder / "video.mp4", folder / "Master 24.mkv"
    captions = folder / "captions.srt"
    captions.write_text("1\n00:00:00,030 --> 00:00:00,820\nClear View\n")
    chapters = folder / "chapters"
    chapters.write_text(
        ";FFMETADATA1\ntitle=Motion test\n[CHAPTER]\nTIMEBASE=1/1000\n"
        "START=0\nEND=800\ntitle=First chapter\n"
    )
    font = folder / "font.ttf"
    font.write_bytes(b"synthetic attachment")
    encode(video, "blue", 20, 24000, 2)
    ffmpeg(
        "-i", video, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=5.1:d=0.89",
        "-i", captions, "-f", "ffmetadata", "-i", chapters, "-map", "0:v:0",
        "-map", "1:a", "-map", "1:a", "-map", "1:a", "-map", "2:s",
        "-map_metadata", "3", "-map_chapters", "3", "-metadata", "creation_time=2025-01-01T00:00:00Z",
        "-metadata:s:v", "NUMBER_OF_FRAMES=20", "-metadata:s:v", "title=Video title",
        "-metadata:s:a:0", "title=Surround", "-metadata:s:a:1", "title=Original",
        "-metadata:s:a:2", "title=Stereo", "-metadata:s:s", "language=eng",
        "-disposition:a:0", "default", "-disposition:a:1", "0", "-disposition:a:2", "0",
        "-disposition:s:0", "forced", "-c:v", "copy", "-c:a:0", "ac3", "-b:a:0", "640k",
        "-c:a:1", "ac3", "-b:a:1", "448k", "-c:a:2", "aac", "-ac:a:2", "2",
        "-attach", font, "-metadata:s:t:0", "mimetype=application/x-truetype-font",
        "-c:s", "copy", "-avoid_negative_ts", "disabled", master,
    )
    return master


class MotionMuxTests(unittest.TestCase):
    def test_no_cumulative_rounding(self):
        end = 0
        total = 0
        for i in range(1300):
            count = (247, 531, 600)[i % 3]
            total += mux._time_us(end + count) - mux._time_us(end)
            end += count
        self.assertLessEqual(abs(total * 60000 - end * 1001 * 1000000), 30000)

    def test_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "existing.mkv"
            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                mux.assemble(path, [], path, 0)
            self.assertEqual(path.read_bytes(), b"keep")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    @patch.object(mux, "SIZE", (160, 96))
    def test_cadence_and_stream_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            master = master_file(folder)
            for bframes in (0, 3):
                with self.subTest(bframes=bframes):
                    segments = []
                    for color, count in [("green", 13), ("yellow", 16), ("red", 21)]:
                        path = folder / f"{color} ' test {bframes}.mp4"
                        encode(path, color, count, 60000, bframes)
                        segments.append(path)
                    target = folder / f"Motion {bframes}.mkv"
                    mux.assemble(master, segments, target, 50)
                    mux.verify(master, segments, target, 50)
                    info = mux._probe(target)
                    tracks = info["streams"]
                    self.assertEqual(tracks[0]["tags"]["NUMBER_OF_FRAMES"], "50")
                    self.assertEqual([s["disposition"]["default"] for s in tracks[1:4]], [1, 0, 0])
                    self.assertEqual(tracks[4]["disposition"]["forced"], 1)
                    self.assertEqual(tracks[5]["codec_type"], "attachment")
                    self.assertEqual(info["chapters"][0]["tags"]["title"], "First chapter")
                    ffmpeg("-threads", "1", "-i", target, "-map", "0:v:0", "-f", "null", "-")
                    with self.assertRaisesRegex(ValueError, "Video packet"):
                        mux.verify(master, segments[::-1], target, 50)
                    # Keep subtitle timing and container layout intact and change one payload.
                    changed = folder / f"subtitle-edited-{bframes}.mkv"
                    changed.write_bytes(target.read_bytes().replace(b"Clear View", b"Clear test"))
                    with self.assertRaisesRegex(ValueError, "Track 4 packet"):
                        mux.verify(master, segments, changed, 50)
                    bad = folder / "invalid.mkv"
                    with self.assertRaisesRegex(ValueError, "Expected 51"):
                        mux.assemble(master, segments, bad, 51)
                    self.assertFalse(bad.exists())
                    self.assertFalse(list(folder.glob(".clear-view-motion-*")))
