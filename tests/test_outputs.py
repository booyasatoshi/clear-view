# SPDX-License-Identifier: Apache-2.0
"""Exercise location reporting without launching a renderer or reading any real media."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from web.outputs import collect


def write(file, data):
    file.write_text(json.dumps(data))


def identity(file):
    return [file.stat().st_dev, file.stat().st_ino]


class OutputLocations(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.video = root / "Private folder" / "Ocean & Sky.mkv"
        self.video.parent.mkdir()
        self.job = root / "queue" / "sample"
        self.checkpoints = self.job / "output/Part-1"
        self.checkpoints.mkdir(parents=True)
        write(self.job / "request.json", dict(destination=str(self.video), fps="24000/1001"))
        write(self.job / "queue.json", dict(state="queued"))
        self.queue = SimpleNamespace(legacy=None, entries=lambda: [self.job],
                                     roots={"destination": [self.video.parent]})
        env = patch.dict(os.environ, {"CLEAR_VIEW_MOTION_STATE": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_final_receipt_and_identity(self):
        def output():
            return collect(self.queue)["outputs"][0]

        self.assertEqual(output()["state"], "queued")
        self.video.write_bytes(b"video")
        write(self.job / "queue.json", dict(state="finished"))
        self.assertEqual(output()["state"], "unavailable")
        write(self.job / "job.json", dict(frames=10))
        write(self.checkpoints / "finished.json", dict(
            path=str(self.video), bytes=5, id="sample", frames=10,
            directory_id=identity(self.video.parent), file_id=identity(self.video),
        ))
        self.assertEqual(output()["state"], "ready")
        self.assertEqual(output()["path"], str(self.video))
        self.assertEqual(output()["folder"], str(self.video.parent))
        self.video.rename(self.video.with_suffix(".saved"))
        self.assertEqual(output()["state"], "unavailable")
        self.video.write_bytes(b"other")
        self.assertEqual(output()["state"], "unavailable")

    def test_separate_motion_destination_and_seal(self):
        state = self.root / "motion"
        part = state / "Part-1"
        state.mkdir(mode=0o700)
        part.mkdir(mode=0o700)
        os.environ["CLEAR_VIEW_MOTION_STATE"] = str(state)
        target = self.root / "another-folder" / "smooth.mkv"
        target.parent.mkdir()
        target.write_bytes(b"motion")
        write(state / "status.json", dict(phase="done", parts=[dict(part=1, phase="done")]))
        manifest = dict(part=dict(destination=str(target), checkpoints=str(self.checkpoints), frames=3))
        write(part / "manifest.json", manifest)
        seal = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        write(part / "finished.json", dict(path=str(target), frames=8, bytes=6, seal=seal))
        original, motion = collect(self.queue)["outputs"]
        self.assertEqual(original["label"], motion["label"])
        self.assertEqual(motion["path"], str(target))
        self.assertEqual(motion["variant"], "Interpolated")
        self.assertEqual(motion["state"], "ready")
        write(part / "manifest.json", dict(manifest, changed=True))
        self.assertEqual(collect(self.queue)["outputs"][1]["state"], "unavailable")
        (part / "manifest.json").unlink()
        result = collect(self.queue)
        self.assertTrue(result["motion_unavailable"])
        self.assertEqual(result["outputs"], [original])
