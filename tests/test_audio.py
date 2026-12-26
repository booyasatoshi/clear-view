# SPDX-License-Identifier: Apache-2.0
"""A browser can request only the tracks offered by this source."""

import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import jobs
from audio_tracks import describe, sample_counts, validate


def audio(index, layout, *, default=False):
    return {
        "codec_type": "audio",
        "codec_name": "dts" if layout.startswith("5.1") else "aac",
        "index": index,
        "channel_layout": layout,
        "channels": 6 if layout.startswith("5.1") else 2,
        "start_time": "0.000000",
        "sample_rate": "48000",
        "disposition": {"default": int(default)},
        "tags": {"language": "eng"},
    }


class AudioSelectionTests(unittest.TestCase):
    def setUp(self):
        self.streams = [
            {"codec_type": "video", "index": 0},
            audio(1, "stereo"),
            {"codec_type": "subtitle", "index": 2},
            audio(3, "5.1(side)", default=True),
        ]

    def ids(self, streams):
        return [track["id"] for track in describe(streams)["tracks"]]

    def test_track_ids_are_audio_relative_and_default_follows_source(self):
        description = describe(self.streams)
        self.assertEqual(description["default"], "original:1")
        self.assertCountEqual(
            self.ids(self.streams), ["original:0", "original:1", "surround:1", "stereo:1"]
        )
        self.assertTrue(all(track["label"] for track in description["tracks"]))
        self.assertEqual(describe(self.streams[:2])["default"], "original:0")

    def test_enhancement_requires_known_layout_rate_and_start(self):
        surround = audio(0, "5.1")
        self.assertCountEqual(self.ids([surround]), ["original:0", "surround:0", "stereo:0"])
        for change in (
            {"sample_rate": "44100"},
            {"channel_layout": "unknown"},
            {"start_time": "0.250"},
            {"start_time": "N/A"},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.ids([{**surround, **change}]), ["original:0"])

    def test_discontinuous_audio_is_never_retimed(self):
        streams = [{**audio(1, "5.1"), "time_base": "1/1000"}]
        selection = {"include": ["stereo:0"], "default": "stereo:0"}
        gap = [["1", "0", "1536"], ["1", "64", "1536"]]
        with patch("audio_tracks._timeline", return_value=gap), self.assertRaises(ValueError):
            sample_counts(Path("video.mkv"), selection, streams)

    def test_explicit_silence_and_sources_without_audio(self):
        video = self.streams[:1]
        self.assertEqual(self.ids(video), [])
        self.assertIsNone(describe(video)["default"])
        silent = {"include": [], "default": None}
        for streams in (video, self.streams):
            self.assertEqual(validate(streams, silent), silent)
        with self.assertRaises(ValueError):
            validate(video, {"include": ["original:0"], "default": "original:0"})

    def test_selected_original_or_enhancement_can_be_the_only_track(self):
        for track in self.ids(self.streams):
            plan = {"include": [track], "default": track}
            self.assertEqual(validate(self.streams, plan), plan)

    def test_only_selected_default_moves_to_first_position(self):
        ids = self.ids(self.streams)
        for track in ids:
            plan = validate(self.streams, {"include": ids.copy(), "default": track})
            self.assertEqual(plan["default"], track)
            self.assertEqual(plan["include"][0], track)
            self.assertCountEqual(plan["include"], ids)

    def test_rejects_unknown_unavailable_duplicate_and_malformed_choices(self):
        track = "original:1"
        valid = {"include": [track], "default": track}
        for bad in (
            {},
            [],
            {"include": []},
            {"default": None},
            {**valid, "filter": "volume=10"},
            {**valid, "include": []},
            {**valid, "include": [track, track]},
            {**valid, "include": track},
            {**valid, "include": [track, {}]},
            {**valid, "default": None},
            {**valid, "default": [track]},
            {**valid, "default": "stereo:1"},
            *(
                {"include": [invalid], "default": invalid}
                for invalid in ("original:2", "surround:0", "surround:-1", "stereo:1 -map 0")
            ),
        ):
            with self.subTest(selection=bad), self.assertRaises(ValueError):
                validate(self.streams, bad)


class AudioQueueTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(sandbox.cleanup)
        base = Path(sandbox.name)
        self.source, self.dest, state = base / "media", base / "output", base / "state"
        for path in (self.source, self.dest, state):
            path.mkdir()
        self.movie = self.source / "Test.mkv"
        self.movie.write_bytes(b"video")
        self.queue = jobs.Queue(state, [self.source], [self.dest], "demo", 0)
        self.addCleanup(self.queue.guard.close)
        probe = patch("jobs.probe", return_value=("24/1", [audio(0, "5.1(side)")]))
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    def test_inspection_never_probes_unapproved_files(self):
        outside = self.dest / self.movie.name
        outside.touch()
        link = self.source / "shortcut.mkv"
        link.symlink_to(self.movie)
        other = self.source / "notes.txt"
        other.touch()
        for path in (outside, link, other, self.source, "relative.mkv"):
            with self.subTest(path=path), self.assertRaises(jobs.Invalid):
                self.queue.request({"action": "inspect", "source": str(path)})
        self.probe.assert_not_called()

    def test_changed_source_requires_new_selection_and_prepared_job_is_immutable(self):
        request = {
            "action": "add",
            "source": str(self.movie),
            "directory": str(self.dest),
            "filename": "Out.mkv",
            "audio": {"include": ["surround:0"], "default": "surround:0"},
        }
        revision = self.queue.inspect(str(self.movie))["revision"]
        self.movie.write_bytes(b"replacement")
        with self.assertRaises(jobs.Invalid):
            self.queue.request({**request, "revision": revision})
        self.assertFalse(self.queue.entries())

        fresh = self.queue.inspect(str(self.movie))["revision"]
        result = self.queue.request({**request, "revision": fresh})
        folder = self.queue.spool / result["id"]
        plan = jobs.read(folder / "request.json")
        self.assertEqual(plan["audio"], request["audio"])
        jobs.atomic(folder / "job.json", {**plan, "audio": {"include": [], "default": None}})
        with patch("jobs.sp.run") as run, self.assertRaises(jobs.Invalid):
            self.queue.render(folder, StringIO())
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
