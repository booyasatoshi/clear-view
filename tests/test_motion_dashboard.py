# SPDX-License-Identifier: Apache-2.0
"""The sidecar can fail without disturbing the active upscale dashboard."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from web import httpd, motion


class MonitorTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "status.json"
        self.pause = self.root / "pause"
        self.path.write_text(json.dumps({
            "phase": "running", "debug": "private", "fps": 2.19,
            "parts": [{"part": 1, "filename": "/path/to/movie.mkv", "completed": 73}],
            "gpus": [{"index": 1, "fps": 1.1}, {"index": 2, "gpu_pct": 98}],
        }))
        env = patch.dict(os.environ, {"CLEAR_VIEW_MOTION_STATE": str(self.root)})
        env.start()
        self.addCleanup(env.stop)

    def test_opt_in_for_idle_and_legacy_snapshots(self):
        for legacy in (True, False):
            status = dict(legacy=legacy, control={"mode": "unavailable"}, parts=[])
            with patch.object(httpd.media, "build_status", return_value=status), \
                    patch.multiple(httpd, access=Mock(), snapshot_at=-1e6, snapshot_data=None):
                self.assertTrue(json.loads(httpd.snapshot(True))["control"]["local"])
                d = json.loads(httpd.snapshot(False))
                self.assertEqual(d["legacy"], legacy)
                self.assertFalse(d["control"]["local"])
                self.assertNotIn("debug", d["motion"])
                self.assertEqual(d["motion"]["parts"][0]["filename"], "movie.mkv")
                self.assertEqual(d["motion"]["gpus"][1]["index"], 2)
                self.assertFalse(d["motion"]["pause_requested"])
        os.environ.pop("CLEAR_VIEW_MOTION_STATE")
        self.assertIsNone(motion.status())
        self.assertEqual(motion.control("pause")[0], 404)

    def test_degraded_inputs_are_isolated(self):
        for text in ("", "x"*70000, "[]", '{"parts":2,"phase":"running"}', '{"gpus":[0],"phase":"ok"}'):
            self.path.write_text(text)
            self.assertEqual(motion.status()["phase"], "offline")
            self.assertEqual(motion.control("pause")[0], 503)
        self.assertFalse(self.pause.exists())

    def test_stale_and_complete_workers_lock_controls(self):
        os.utime(self.path, (0, 0))
        self.assertTrue(motion.status()["stale"])
        self.assertEqual(motion.control("pause")[0], 409)
        self.path.write_text('{"phase": "done"}')
        self.assertFalse(motion.status()["controllable"])
        self.assertEqual(motion.control("pause")[0], 409)
        self.assertFalse(self.pause.exists())

    def test_private_directory_and_no_symlinks(self):
        other = self.root / "other"
        other.write_text("unrelated")
        self.pause.symlink_to(other)
        for operation in ("pause", "resume"):
            self.assertEqual(motion.control(operation)[0], 503)
        self.assertEqual(other.read_text(), "unrelated")
        self.assertTrue(self.pause.is_symlink())
        self.pause.unlink()
        self.root.chmod(0o755)
        self.assertEqual(motion.control("pause")[0], 503)
        self.root.chmod(0o700)
        self.path.replace(other)
        self.path.symlink_to(other)
        self.assertEqual(motion.status()["phase"], "offline")
        self.assertEqual(motion.control("pause")[0], 503)
        self.assertFalse(self.pause.exists())
