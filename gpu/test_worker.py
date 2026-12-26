# SPDX-License-Identifier: Apache-2.0
"""CPU-only worker tests with no CUDA, driver, model or media dependency."""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID

import backend
import check_weights
from video_io import RATES, decoder, encoder


class WorkerTest(unittest.TestCase):
    def test_encoder_probe(self):
        sample = dict(
            codec_name="hevc",
            pix_fmt="yuv420p10le",
            nb_frames="1",
            profile="Main 10",
            width=3840,
            height=2160,
        )
        with (
            patch("backend.subprocess.run") as run,
            patch("backend.subprocess.check_output") as probe,
        ):
            probe.return_value = json.dumps(dict(streams=[sample]))
            backend.check_encoder(self.root, self.job["fps"])
            args = run.call_args.args[0]
            self.assertEqual(args[-3:-1], ["-frames:v", "1"])
            self.assertIn("hevc_nvenc", args)
            sample["profile"] = "Main"
            probe.return_value = json.dumps(dict(streams=[sample]))
            with self.assertRaises(RuntimeError):
                backend.check_encoder(self.root, self.job["fps"])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pending = self.root / "output/Part-1/.pending"
        self.pending.mkdir(parents=True)
        src = self.root / "source"
        src.touch()
        self.job = dict(source=str(src), frames=800, fps="24000/1001")

    def request(self, start, end, new=True, carry=True, skip=0):
        return dict(
            path=self.job["source"],
            first=start,
            end=end,
            total=self.job["frames"],
            new=new,
            carry=carry,
            skip=skip,
            out=str(self.pending / f"{start:09}-{end:09}.mp4"),
        )

    def test_continuity(self):
        calls = []

        class Session:
            def __init__(self, rate):
                calls.append(rate)

            def render(self, path, first, end, total, skip, carry, out, progress):
                calls.append((first, end))
                progress("encoding", end - first + skip)
                return {}

        tasks = [
            self.request(0, 93),
            self.request(93, 333, new=False),
            self.request(333, 510, new=False, carry=False),
            self.request(510, 747),
            self.request(747, 800, new=False, carry=False),
            dict(quit=True),
        ]
        reply = io.StringIO()
        monitor = SimpleNamespace(telemetry=lambda: dict(temperature_c=55))
        with (
            patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, tasks)))),
            patch.object(backend, "PROTOCOL", reply),
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=20 << 30)),
        ):
            backend.consume(
                self.root, self.job, SimpleNamespace(Session=Session), monitor
            )
        self.assertEqual(
            calls,
            [
                self.job["fps"],
                (0, 93),
                (93, 333),
                (333, 510),
                self.job["fps"],
                (510, 747),
                (747, 800),
            ],
        )
        messages = [
            json.loads(line.removeprefix("CV "))
            for line in reply.getvalue().splitlines()
        ]
        self.assertEqual([m["event"] for m in messages], ["progress", "rendered"] * 5)
        self.assertEqual(sum(m["metrics"]["frames"] for m in messages[1::2]), 800)

    def test_safe_staging_and_warmup(self):
        req = self.request(93, 333, skip=61)
        out = backend.check_task(self.root, self.job, req, None, False)
        self.assertEqual(out, Path(req["out"]))
        for change in (
            dict(out=self.job["source"]),
            dict(path=str(self.root)),
            dict(skip=60),
            dict(total=1200),
            dict(new=False),
            dict(end=332),
        ):
            with self.assertRaises(ValueError):
                backend.check_task(self.root, self.job, req | change, None, False)
        with self.assertRaises(ValueError):
            backend.check_task(self.root, self.job, req, 93, False)
        with self.assertRaises(ValueError):
            backend.check_task(
                self.root, self.job, self.request(93, 333, new=False), 92, True
            )
        out.symlink_to(self.root / "nonexistent")
        with self.assertRaises(ValueError):
            backend.check_task(self.root, self.job, req, None, False)

    def test_mapping(self):
        gpu = "GPU-" + str(UUID(int=1))
        with patch("subprocess.check_output", return_value="2, " + gpu):
            for requested in ("2", gpu):
                self.assertEqual(backend.resolve_gpu(requested), (2, gpu))
            for requested in ("0", "GPU-" + str(UUID(int=2)), "0,2", "--help"):
                with self.assertRaises((ValueError, RuntimeError)):
                    backend.resolve_gpu(requested)

    def test_cadence_and_nvenc(self):
        self.assertEqual(len(RATES), 8)
        for rate in RATES:
            num, den = map(int, rate.split("/"))
            for i in (0, 1, 161, 591933):
                cmd = decoder("source", i, 8, rate)
                ts = float(cmd[cmd.index("-ss") + 1])
                self.assertGreater(ts, (i - 1) * den / num)
                self.assertLessEqual(ts, i * den / num)
            cmd = encoder("segment", rate)
            for opt, value in (
                ("-video_track_timescale", str(num)),
                ("-fps_mode", "passthrough"),
                ("-framerate", rate),
                ("-c:v", "hevc_nvenc"),
                ("-gpu", "0"),
                ("-profile:v", "main10"),
                ("-s", "3840x2160"),
            ):
                self.assertEqual(cmd[cmd.index(opt) + 1], value)
            self.assertIn("-n", cmd)
            self.assertNotIn("-r", cmd)

    def test_reject_wrong_weight(self):
        payload = b"synthetic artifact"
        path = self.root / "test"
        with (
            patch.dict(os.environ, CLEAR_VIEW_UPSTREAM=str(self.root)),
            patch.object(
                check_weights,
                "SHA256",
                {path.name: hashlib.sha256(payload).hexdigest()},
            ),
        ):
            with self.assertRaises(FileNotFoundError):
                check_weights.verify()
            path.write_bytes(payload)
            self.assertEqual(check_weights.verify(), self.root)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_weights.verify()


if __name__ == "__main__":
    unittest.main()
