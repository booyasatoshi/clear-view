import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import motion_worker as w


class SourceContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.job = self.root / "jobs" / "example"
        self.volume = self.job / "output" / "Part-1"
        self.volume.mkdir(parents=True)
        self.state = self.root / "motion"
        self.original = self.root / "original.mkv"
        self.cuts = self.job / "cuts.txt"
        self.cuts.write_text("1.001\n")
        self.origin = dict(
            frames=48, sha256="1" * 64, profile="flashvsr", fps="24000/1001",
            cuts_sha256=w.sha(self.cuts), destination=str(self.original),
        )
        self.cfg = dict(
            checkpoints=str(self.volume), cuts=str(self.cuts), frames=48,
            source_sha256=self.origin["sha256"],
            destination=str(self.root / "interpolated.mkv"),
        )

    def test_collisions_rejected_before_any_writes(self):
        config = self.root / "config.json"
        status = self.job / "status.json"
        status.write_text("active upscale")
        alias = self.root / "alias"
        alias.symlink_to(self.job)
        for state in (self.job, self.volume.parent, self.volume, self.volume / "unused", alias):
            with self.subTest(state=state), patch("sys.argv", ["worker", str(config)]), \
                    patch.object(w, "private") as mkdir:
                config.write_text(json.dumps(dict(state=str(state), parts=[self.cfg])))
                with self.assertRaisesRegex(ValueError, "state"):
                    w.main()
                mkdir.assert_not_called()
                self.assertEqual(status.read_text(), "active upscale")
                self.assertFalse((state / "worker.lock").exists())
        self.assertFalse((self.volume / "unused").exists())

    def test_reserved_paths_checked_before_and_after_source_publication(self):
        conflict = dict(self.cfg, destination=str(self.original))
        w.write(self.job / "job.json", self.origin)
        with self.assertRaisesRegex(ValueError, "reserved"):
            w.validate_paths(self.state, [conflict])
        self.assertFalse(self.state.exists())
        w.validate_paths(self.state, [self.cfg])
        part = w.Part(1, self.cfg, self.state, {}, {self.original, Path(self.cfg["destination"])})
        w.write(self.volume / "source.json", self.origin)
        with self.assertRaisesRegex(ValueError, "reserved"):
            part.refresh()

    def test_source_contract(self):
        for key, value, expected in [
            ("fps", "24/1", "24000/1001"),
            ("profile", "demo", "FlashVSR"),
            ("cuts_sha256", "2" * 64, "cut list"),
        ]:
            with self.subTest(key=key):
                w.write(self.volume / "source.json", {**self.origin, key: value})
                with self.assertRaisesRegex(ValueError, expected):
                    w.Part(1, self.cfg, self.state, {})

    def test_master_hash_checked_during_finish_only(self):
        w.write(self.volume / "source.json", self.origin)
        part = w.Part(1, self.cfg, self.state, {})
        part.accepted["ready"] = {"start": 0, "end": 48}
        self.original.write_bytes(b"good")
        legacy = dict(path=str(self.original), frames=48, bytes=4)
        receipt = self.volume / "finished.json"
        w.write(receipt, dict(legacy, sha256=w.sha(self.original), source_sha256=self.origin["sha256"]))
        with patch.object(w, "sha", side_effect=AssertionError("scheduler read whole master")):
            self.assertEqual(part.master(), self.original)
        self.assertEqual(part.master(verify=True), self.original)
        self.original.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "master digest"):
            part.finish(self.original)
        self.assertFalse(Path(self.cfg["destination"]).exists())
        w.write(receipt, legacy)
        self.assertEqual(part.master(verify=True), self.original)


class TimelineTests(unittest.TestCase):
    def test_global_phase_and_wait_for_next_checkpoint(self):
        chunks = []
        cursor = 0
        for n in [93, 240, 1, 51, 121, 11, 3, 8]:
            chunks.append(w.Source(cursor, cursor + n, Path("chunk"), "a", 1))
            cursor += n
        subset = list(w.plan(chunks[:-1], cursor))
        self.assertLess(subset[-1].end, chunks[-2].end)
        jobs = list(w.plan(chunks, cursor))
        self.assertEqual(subset, jobs[: len(subset)])
        self.assertEqual(sum(j.frames for j in jobs), w.out_index(cursor))
        self.assertTrue(all(j.end - j.start <= 120 for j in jobs))
        for a, b in zip(jobs, jobs[1:]):
            self.assertEqual(a.end, b.start)
            if a.source != b.source:
                self.assertEqual(a.lookahead, b.source)
        self.assertIn("tpad=stop_mode=clone", " ".join(map(str, w.decoder(jobs[-1]))))
        self.assertIn("concat=n=2", " ".join(map(str, w.decoder(jobs[0]))))

    def test_dual_gpu_and_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sig = "1" * 64
            volume = root / "original"
            volume.mkdir()
            (root / "cuts").write_text("2.002\n")
            config = dict(
                checkpoints=str(volume),
                frames=244,
                destination=str(root / "result.mkv"),
                source_sha256=sig,
                cuts=str(root / "cuts"),
            )

            def load():
                return w.Part(1, config, root, {"model": "test"})

            self.assertEqual(load().ready, 0)
            (volume / "source.json").write_text(
                json.dumps(dict(frames=244, sha256=sig))
            )
            for a, b in [(0, 93), (93, 244)]:
                file = volume / f"{a:09}-{b:09}.mp4"
                file.write_bytes(b"fixture")
                file.with_suffix(".json").write_text(
                    json.dumps(dict(start=a, end=b, bytes=7, sha256=w.sha(file)))
                )
            part = load()
            first = w.schedule_parts([part], set())[1]
            second = w.schedule_parts([part], {(1, first.name)})[1]
            self.assertEqual(second.start, 93)
            folder = part.directory / second.name
            folder.mkdir()
            v = folder / "video.mp4"
            v.write_bytes(b"test")
            r = dict(
                **second.signature(),
                seal=part.seal,
                header="x",
                bytes=4,
                sha256=w.sha(v),
            )
            w.write(folder / "receipt.json", r)
            resumed = load()
            self.assertEqual(resumed.count, second.frames)
            self.assertEqual(w.schedule_parts([resumed], set())[1], first)
            self.assertEqual(resumed.cuts.read_text(), "48\n")
            v.write_bytes(b"fail")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                load()
            (root / "cuts").write_text("1.001\n")
            with self.assertRaisesRegex(ValueError, "mix"):
                load()

    def test_estimate_never_finishes_before_upstream(self):
        parts = [
            SimpleNamespace(total=100, ready=i, completed=0, source_times=[])
            for i in [50, 0]
        ]
        self.assertEqual(w.eta(parts, 2, 0.5), [100, 300])
        self.assertEqual(w.eta(parts, 0.25, 0.5), [400, 800])
