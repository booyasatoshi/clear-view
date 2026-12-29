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
import overlap
import pipeline
from concurrent.futures import ThreadPoolExecutor
from threading import Event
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

            def render(
                self, path, first, end, total, skip, carry, out, progress, hint=None
            ):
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


class ContinuationTests(unittest.TestCase):
    def test_hint_bounds(self):
        task = dict(carry=True, end=93, total=400)
        self.assertIsNone(pipeline.next_range(task))
        for hint in (dict(end=333, carry=True), dict(end=300, carry=False)):
            self.assertEqual(
                pipeline.next_range(dict(task, next=hint)), (hint["end"], hint["carry"])
            )
        for hint in (
            dict(end=334, carry=False),
            dict(end=92, carry=False),
            dict(end=330, carry=True),
            dict(end=333, carry=1),
            dict(end=333, carry=True, path="another"),
        ):
            with self.assertRaises(ValueError):
                pipeline.next_range(dict(task, next=hint))
        with self.assertRaises(ValueError):
            pipeline.next_range(dict(task, carry=False, next=dict(end=333, carry=True)))

    def test_device_gate(self):
        gpu = SimpleNamespace(
            torch=SimpleNamespace(
                cuda=SimpleNamespace(
                    get_device_capability=lambda _: (8, 6),
                    get_device_name=lambda _: "NVIDIA GeForce RTX 3080",
                )
            )
        )
        self.assertFalse(pipeline.install(gpu)["enabled"])
        with patch.dict(os.environ, CLEAR_VIEW_RTX3090="0"):
            self.assertFalse(pipeline.install(gpu)["enabled"])

    def test_memory_and_source_change(self):
        with patch.object(overlap, "available", return_value=15 << 30):
            self.assertFalse(overlap.can_prefetch(1))
        with patch.object(overlap, "available", return_value=64 << 30):
            self.assertTrue(overlap.can_prefetch(240))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "video"
            path.touch()

            def frames(p, first, n, pool, rate):
                return SimpleNamespace(n=n, task=pool.submit(lambda: 42))

            def windows(shot, length, continuing):
                return SimpleNamespace(
                    pool=ThreadPoolExecutor(1),
                    order=[(4, 20)],
                    _pack=lambda _: shot.task.result(),
                )

            args = path, 93, 333, 400, True, "24000/1001"
            nxt = overlap.Handoff(*args, frames, windows)
            self.addCleanup(nxt.close)
            self.assertEqual(nxt.windows.future.result(), 42)
            self.assertEqual(nxt.shot.n, 244)
            self.assertTrue(nxt.matches(*args[:4], 0, *args[4:]))
            self.assertFalse(nxt.matches(*args[:4], 61, *args[4:]))
            self.assertFalse(nxt.matches(path, 93, 270, 400, 0, False, args[-1]))
            path.write_bytes(b"other")
            with self.assertRaises(RuntimeError):
                nxt.matches(*args[:4], 0, *args[4:])

    def test_partial_encode_is_private_and_never_overwrites(self):
        def run(path, status=0):
            path.write_bytes(b"partial" if status else b"complete")
            return SimpleNamespace(returncode=status)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "segment.mp4"
            self.assertEqual(
                overlap.encode_attempt(path, lambda p: run(p, 1)).returncode, 1
            )
            self.assertFalse(path.exists())
            self.assertEqual(overlap.encode_attempt(path, run).returncode, 0)
            self.assertEqual(path.read_bytes(), b"complete")
            path.write_bytes(b"older file")
            with self.assertRaises(FileExistsError):
                overlap.encode_attempt(path, run)
            self.assertEqual(path.read_bytes(), b"older file")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_staged_cache_lifetime(self):
        # Synchronize the two threads so a serial call cannot pass as overlap.
        for scenario in (
            "success",
            "encoder_error",
            "low_vram",
            "pause",
            "load_error",
            "changed",
        ):
            with self.subTest(scenario=scenario):
                nxt = object.__new__(overlap.Handoff)
                nxt.staged = None
                resident = SimpleNamespace(storage=None)
                block = SimpleNamespace(self_attn=SimpleNamespace())
                model = SimpleNamespace(
                    bundle=SimpleNamespace(denoiser=SimpleNamespace(blocks=[block]))
                )

                def reserve(_):
                    resident.storage = object()
                    block.self_attn._kv = (object(), object())

                def release(_):
                    del block.self_attn._kv
                    resident.storage = None

                resident.reserve = reserve
                resident.release = release
                src = SimpleNamespace(numel=lambda: 100, element_size=lambda: 2)
                free = 4 * overlap.GIB + (200 if scenario == "low_vram" else 201)
                cuda = SimpleNamespace(
                    mem_get_info=lambda: (free, 0),
                    synchronize=lambda: None,
                    empty_cache=lambda: None,
                )
                encoding, restoring = Event(), Event()

                def load(dest, source):
                    self.assertIs(dest, resident.storage)
                    self.assertIs(source, src)
                    restoring.set()
                    self.assertTrue(encoding.wait(2))
                    if scenario == "load_error":
                        raise ValueError("transfer error")

                def run():
                    encoding.set()
                    if scenario != "low_vram":
                        self.assertTrue(restoring.wait(2))
                    return SimpleNamespace(returncode=int(scenario == "encoder_error"))

                metrics = {}

                def encode():
                    return nxt.encode(
                        run,
                        cuda,
                        resident,
                        model,
                        SimpleNamespace(load=load),
                        src,
                        metrics,
                    )

                if scenario == "load_error":
                    with self.assertRaises(ValueError):
                        encode()
                    nxt.release()
                else:
                    result = encode()
                    self.assertEqual(
                        result.returncode, int(scenario == "encoder_error")
                    )
                    if scenario == "success":
                        self.assertTrue(nxt.claim(resident, model, src))
                        self.assertFalse(nxt.claim(resident, model, src))
                        self.assertIsNotNone(resident.storage)
                        release(model)
                    elif scenario == "changed":
                        block.self_attn._kv = ()
                        with self.assertRaises(RuntimeError):
                            nxt.claim(resident, model, src)
                        nxt.release()
                    elif scenario == "pause":
                        nxt.release()
                    else:
                        self.assertFalse(nxt.claim(resident, model, src))
                self.assertIsNone(resident.storage)


if __name__ == "__main__":
    unittest.main()
