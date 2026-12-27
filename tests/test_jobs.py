"""Queue, file selection and media validation without running an encoder or a server."""

from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from io import BytesIO, StringIO
import json
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jobs
from web.auth import Access


class QueueTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(sandbox.cleanup)
        self.base = Path(sandbox.name)
        self.source = self.base / "media"
        self.output = self.base / "renders"
        self.state = self.base / "state"
        for directory in (self.source, self.output, self.state):
            directory.mkdir()
        self.video = self.source / "Field notes (01).MKV"
        self.video.write_bytes(b"stand-in for source media")
        self.request = dict(
            action="add",
            source=str(self.video),
            directory=str(self.output),
            filename="Field notes 4K.mkv",
        )
        self.queue = self.open_queue()
        probe = patch("jobs.probe", return_value=("25/1", []))
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    def open_queue(self):
        queue = jobs.Queue(self.state, [self.source], [self.output], "flashvsr", 0)
        self.addCleanup(queue.guard.close)
        return queue

    def add(self, **overrides):
        response = self.queue.request({**self.request, **overrides})
        return self.queue.spool / response["id"]

    def test_approved_roots_and_parent_navigation(self):
        for kind, root in (("source", self.source), ("destination", self.output)):
            with self.subTest(kind=kind):
                roots = self.queue.request(dict(action="browse", kind=kind, path=""))
                self.assertEqual([d["path"] for d in roots["dirs"]], [str(root)])
                self.assertIsNone(roots["parent"])
                self.assertEqual(roots["files"], [])
                self.assertEqual(roots["profile"], "flashvsr")
                sub = root / "Collection"
                sub.mkdir()
                listing = self.queue.browse(kind, str(root))
                self.assertEqual(listing["parent"], "")
                self.assertEqual(listing["dirs"], [dict(name=sub.name, path=str(sub))])
                self.assertEqual(self.queue.browse(kind, str(sub))["parent"], str(root))

    def test_browser_filters_and_sorts_by_name(self):
        for name in ("amber.mp4", "B.MOV", ".private.mkv", "notes.txt", "photo.png"):
            (self.source / name).touch()
        (self.source / ".thumbnails").mkdir()
        (self.source / "shortcut.mkv").symlink_to(self.video)
        (self.source / "Other files").symlink_to(self.output, target_is_directory=True)
        (self.output / "Finished.mkv").touch()
        listing = self.queue.browse("source", str(self.source))
        self.assertEqual(listing["dirs"], [])
        self.assertEqual(
            [f["name"] for f in listing["files"]], ["amber.mp4", "B.MOV", self.video.name]
        )
        self.assertEqual(listing["files"][-1]["bytes"], self.video.stat().st_size)
        self.assertEqual(self.queue.browse("destination", str(self.output))["files"], [])

    def test_browser_rejects_unapproved_paths_and_links(self):
        hidden = self.source / ".other"
        hidden.mkdir()
        sibling = self.base / "media_extra"
        sibling.mkdir()
        link = self.source / "linked"
        link.symlink_to(sibling, target_is_directory=True)
        for path in (
            "relative",
            str(self.video),
            str(self.output),
            str(sibling),
            str(link),
            str(hidden),
            str(self.source / ".." / "renders"),
            12,
            None,
        ):
            with self.subTest(path=path), self.assertRaises(jobs.Invalid):
                self.queue.browse("source", path)
        with self.assertRaises(jobs.Invalid):
            self.queue.browse("unknown", "")

    def test_missing_paths_and_link_cycles_return_validation_errors(self):
        cycle = self.source / "cycle"
        cycle.symlink_to(cycle, target_is_directory=True)
        for path in (cycle, self.source / "missing"):
            with self.subTest(path=path), self.assertRaises(jobs.Invalid):
                self.queue.browse("source", str(path))
        with self.assertRaises(jobs.Invalid):
            self.add(directory=str(self.output / "missing"))
        with self.assertRaises(jobs.Invalid):
            self.add(source=str(self.source / "missing.mkv"))
        self.probe.assert_not_called()

    def test_invalid_uploads_and_unsupported_actions_have_no_side_effects(self):
        text_file = self.source / "record.txt"
        text_file.touch()
        link = self.source / "copy.mp4"
        link.symlink_to(self.video)
        for request in (
            None,
            [],
            "invalid",
            {},
            {"action": "upload", "data": "ignored"},
            {**self.request, "data": "ignored"},
            {"action": "add", "source": str(self.video)},
            {"action": "browse", "kind": "source", "path": "", "extra": False},
            {**self.request, "directory": str(self.source)},
            *({**self.request, "source": str(p)} for p in (text_file, self.source, link)),
        ):
            with self.subTest(request=request), self.assertRaises(jobs.Invalid):
                self.queue.request(request)
        self.probe.assert_not_called()
        self.assertFalse(self.queue.entries())

    def test_refuses_bad_names_and_existing_targets_including_broken_links(self):
        existing = self.output / "keep.mkv"
        existing.write_bytes(b"original")
        (self.output / "link.mkv").symlink_to(self.output / "missing.mkv")
        for filename in (
            None,
            "",
            "clip",
            ".mkv",
            "clip.mp4",
            " final.mkv",
            "clip.mkv ",
            "part\n2.mkv",
            "a/b.mkv",
            "a\\b.mkv",
            "../clip.mkv",
            ".private.mkv",
            "é" * 130 + ".mkv",
            "keep.MKV",
            "link.mkv",
        ):
            with self.subTest(filename=filename), self.assertRaises(jobs.Invalid):
                self.add(filename=filename)
        self.probe.assert_not_called()
        self.assertEqual(existing.read_bytes(), b"original")
        self.assertFalse(self.queue.entries())

    def test_add_persists_identity_and_exposes_basenames(self):
        folder = self.add(filename="Result.MKV")
        self.probe.assert_called_once_with(self.video, "flashvsr")
        record = jobs.read(folder / "request.json")
        self.assertEqual(record["destination"], str(self.output / "Result.mkv"))
        self.assertEqual(record["identity"], jobs.signature(self.video))
        self.assertEqual(record["directory_id"], jobs.signature(self.output)[:2])
        self.assertEqual(record["fps"], "25/1")
        self.assertEqual(self.queue.current(), folder)
        self.assertTrue(self.queue.awake.is_set())
        self.assertEqual(
            self.queue.listing(),
            [
                dict(
                    id=folder.name,
                    name=self.video.name,
                    output="Result.mkv",
                    state="queued",
                    message="",
                )
            ],
        )
        self.assertFalse(list(self.output.iterdir()))

    def test_reservation_is_atomic_across_concurrent_submissions(self):
        barrier = threading.Barrier(2, timeout=5)

        def probe(*args):
            barrier.wait()
            return "25/1", []

        def submit(name):
            try:
                self.add(filename=name)
                return "accepted"
            except jobs.Invalid:
                return "rejected"

        self.probe.side_effect = probe
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, ["same.MKV", "same.mkv"]))
        self.assertCountEqual(results, ["accepted", "rejected"])
        self.assertEqual(len(self.queue.entries()), 1)

    def test_failed_probes_do_not_exhaust_slots_or_create_jobs(self):
        self.probe.side_effect = jobs.Invalid("Unreadable media")
        for _ in range(3):
            with self.assertRaisesRegex(jobs.Invalid, "Unreadable media"):
                self.add()
        self.assertFalse(self.queue.entries())
        self.probe.side_effect = None
        self.assertEqual(self.add(), self.queue.current())

    def test_pause_cancel_and_retry_preserve_checkpoints(self):
        first = self.add()
        second = self.add(filename="Second.mkv")
        receipt = first / "saved-marker"
        receipt.write_bytes(b"verified")
        self.assertFalse(self.queue.act("pause")[0])
        self.assertFalse(self.queue.act("unknown")[0])
        self.queue.mark(first, "running")
        for action in ("pause", "scene"):
            self.assertTrue(self.queue.act(action)[0])
            self.assertEqual(jobs.read(first / "pause.json"), {"kind": action})
            self.assertTrue(self.queue.act("cancel")[0])
            self.assertFalse((first / "pause.json").exists())
            self.assertFalse(self.queue.act("cancel")[0])
        for state in ("paused", "waiting", "error"):
            self.queue.mark(first, state)
            self.queue.awake.clear()
            self.assertTrue(self.queue.act("resume")[0])
            self.assertTrue(self.queue.awake.is_set())
            self.assertEqual(jobs.read(first / "queue.json")["state"], "queued")
            self.assertEqual(self.queue.current(), first)
            self.assertEqual(receipt.read_bytes(), b"verified")
        self.queue.mark(first, "finished")
        self.assertEqual(self.queue.current(), second)

    def test_restart_reconciles_checkpoints_before_dispatch(self):
        expected = ("finished", "paused", "queued", "waiting", "error")
        folders = [self.add(filename=f"Result {i}.mkv") for i in range(len(expected))]
        for folder, state in zip(folders, ("running", "running", "preparing", "waiting", "error")):
            self.queue.mark(folder, state)
        (folders[0] / "done").touch()
        jobs.atomic(folders[1] / "status.json", {"phase": "paused"})
        self.queue.guard.close()
        reopened = self.open_queue()
        self.assertEqual([j["state"] for j in reopened.listing()], list(expected))
        self.assertEqual(reopened.current(), folders[1])

    def test_stale_controls_never_affect_the_next_job(self):
        first = self.add()
        second = self.add(filename="Next.mkv")
        self.queue.mark(first, "finished")
        self.queue.mark(second, "running")
        self.assertFalse(self.queue.act("pause", first.name)[0])
        self.assertFalse((second / "pause.json").exists())
        self.assertTrue(self.queue.act("pause", second.name)[0])
        self.assertFalse(self.queue.act("cancel", first.name)[0])
        self.assertTrue((second / "pause.json").exists())

    def test_changed_input_or_destination_prevents_worker_start(self):
        folder = self.add()
        with patch("jobs.scan") as scan, patch("jobs.sp.run") as launch:
            self.output.rename(self.base / "moved")
            self.output.mkdir()
            with self.assertRaises(jobs.Invalid):
                self.queue.render(folder, StringIO())
            self.output.rmdir()
            (self.base / "moved").rename(self.output)
            self.video.write_bytes(b"other")
            with self.assertRaises(jobs.Invalid):
                self.queue.render(folder, StringIO())
            scan.assert_not_called()
            launch.assert_not_called()

    def test_legacy_controls_do_not_change_pending_job(self):
        self.add()
        legacy = Mock()
        legacy.active.return_value = True
        legacy.act.return_value = True, "Accepted"
        self.queue.legacy = legacy
        self.assertFalse(self.queue.act("scene", self.queue.current().name)[0])
        self.assertEqual(self.queue.act("scene", "legacy"), (True, "Accepted"))
        legacy.act.assert_called_once_with("scene")
        self.assertEqual(self.queue.listing()[0]["state"], "queued")


class AccessTests(unittest.TestCase):
    """Exercise the POST handler with an in-memory request and a mock queue."""

    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(sandbox.cleanup)
        self.secret = Path(sandbox.name) / "key"
        self.token = secrets.token_urlsafe(24)
        self.secret.touch(mode=0o600)
        self.secret.write_text(self.token)
        self.manager = Mock()
        self.manager.act.return_value = (True, "Accepted")
        self.manager.request.return_value = {"id": "new"}
        self.access = Access(self.manager, self.secret)

    def handler(self, payload, endpoint="/api/control", remote=False):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        headers = Message()
        headers["Host"] = "example.invalid:8000"
        headers["Origin"] = "http://" + headers["Host"]
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(body))
        headers["X-Clear-View-Control"] = self.token if remote else "local"
        server = SimpleNamespace(
            hosts=["example.invalid"],
            server_port=8000,
            server_address=("192.0.2.1" if remote else "127.0.0.1", 8000),
        )
        return SimpleNamespace(
            path=endpoint,
            server=server,
            headers=headers,
            respond=Mock(),
            client_address=("192.0.2.2" if remote else "127.0.0.1", 12345),
            rfile=BytesIO(body),
        )

    def post(self, handler, expected):
        self.access.post(handler)
        handler.respond.assert_called_once()
        status, body, mime = handler.respond.call_args.args
        self.assertEqual(status, expected)
        self.assertTrue(mime.startswith("application/json"))
        reply = json.loads(body)
        self.assertEqual(reply["ok"], expected == 200)
        self.assertNotIn(self.token, body.decode())
        self.assertTrue(handler.close_connection)
        return reply

    def test_separate_motion_controls_require_auth_and_do_not_touch_renderer(self):
        root = self.secret.parent
        (root / "status.json").write_text('{"phase":"running"}')
        pause = root / "pause"

        def motion_request(action):
            return self.handler({"action": action}, "/api/motion", remote=True)

        with patch.dict("os.environ", {"CLEAR_VIEW_MOTION_STATE": str(root)}):
            wrong = motion_request("pause")
            wrong.headers.replace_header("X-Clear-View-Control", "local")
            self.post(wrong, 401)
            foreign = motion_request("pause")
            foreign.headers.replace_header("Origin", "http://foreign.invalid")
            self.post(foreign, 403)
            self.post(motion_request("scene"), 400)
            self.post(self.handler({"action": "pause", "job": "legacy"}, "/api/motion"), 400)
            self.assertFalse(pause.exists())
            self.post(motion_request("pause"), 200)
            self.assertTrue(pause.is_file())
            self.post(motion_request("pause"), 409)
            self.post(self.handler({"action": "resume"}, "/api/motion"), 200)
            self.assertFalse(pause.exists())
        self.manager.request.assert_not_called()
        self.manager.act.assert_not_called()

    def test_rejects_shared_and_malformed_secret_files(self):
        self.secret.chmod(0o644)
        with self.assertRaises(ValueError):
            Access(self.manager, self.secret)
        self.secret.chmod(0o600)
        self.secret.write_text("short")
        with self.assertRaises(ValueError):
            Access(self.manager, self.secret)

    def test_local_controls_and_authenticated_remote_jobs(self):
        self.post(self.handler({"action": "pause", "job": "current"}), 200)
        self.manager.act.assert_called_once_with("pause", "current")
        payload = {"action": "browse", "kind": "source", "path": ""}
        reply = self.post(self.handler(payload, "/api/jobs", remote=True), 200)
        self.manager.request.assert_called_once_with(payload)
        self.assertEqual(reply["id"], "new")

    def test_unauthenticated_paths_are_not_read_or_dispatched(self):
        for remote in (True, False):
            request = self.handler({"action": "browse"}, "/api/jobs", remote=remote)
            if remote:
                request.headers.replace_header("X-Clear-View-Control", "local")
            else:
                del request.headers["X-Clear-View-Control"]
            self.post(request, 401)
            self.assertEqual(request.rfile.tell(), 0)
        self.manager.request.assert_not_called()

    def test_rejects_mismatched_origin_duplicate_headers_and_wrong_content_type(self):
        for name, value in (
            ("Origin", "null"),
            ("Sec-Fetch-Site", "cross-site"),
            ("Content-Type", "text/plain"),
            ("Host", "example.invalid:8000"),
        ):
            with self.subTest(name=name):
                request = self.handler({"action": "resume"})
                if name != "Host":
                    del request.headers[name]
                request.headers[name] = value
                self.post(request, 403)
        self.manager.act.assert_not_called()

    def test_bad_requests_and_conflicts_report_errors(self):
        for payload in (b"{", [], {"action": "unknown"}, {"action": "pause", "extra": True}):
            self.post(self.handler(payload), 400)
        self.post(self.handler(b"x" * 16385, "/api/jobs"), 413)
        self.manager.request.assert_not_called()
        self.manager.act.assert_not_called()
        self.manager.act.return_value = False, "Job changed"
        self.assertEqual(
            self.post(self.handler({"action": "resume"}), 409)["message"], "Job changed"
        )
        self.manager.request.side_effect = jobs.Invalid("Choose a video")
        result = self.post(self.handler({"action": "add"}, "/api/jobs"), 400)
        self.assertEqual(result["message"], "Choose a video")

    def test_filesystem_error_does_not_return_private_paths(self):
        self.manager.request.side_effect = FileNotFoundError("sensitive-directory")
        result = self.post(self.handler({"action": "browse"}, "/api/jobs"), 400)
        self.assertNotIn("sensitive-directory", result["message"])


class MediaChecks(unittest.TestCase):
    def probe(self, profile="flashvsr", **changes):
        info = {
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "25/1",
            **changes,
        }
        response = json.dumps({"streams": [info]}).encode()
        with patch("jobs.sp.check_output", return_value=response):
            return jobs.probe(Path("input.mp4"), profile)[0]

    def test_profile_geometry_and_rate(self):
        self.assertEqual(self.probe(), "25/1")
        self.assertEqual(
            self.probe("demo", width=1280, height=720, r_frame_rate="30000/1001"), "30000/1001"
        )
        for changes in (
            {"width": 1280, "height": 720},
            {"height": 800},
            {"sample_aspect_ratio": "4:3"},
            {"side_data_list": [{"rotation": 90}]},
            {"field_order": "tt"},
            {"color_range": "pc"},
            {"color_transfer": "smpte2084"},
            {"color_space": "bt2020nc"},
            {"start_time": "1.5"},
            {"r_frame_rate": "0/0"},
        ):
            with self.subTest(changes=changes), self.assertRaises(jobs.Invalid):
                self.probe(**changes)
        with self.assertRaises(jobs.Invalid):
            self.probe("demo", width=160, height=91)

    def test_selects_video_when_audio_comes_first(self):
        audio = {"codec_type": "audio", "codec_name": "aac", "channels": 2}
        video = {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "24/1"}
        for streams in [[audio], [audio, video]]:
            response = json.dumps({"streams": streams}).encode()
            with patch("jobs.sp.check_output", return_value=response):
                if len(streams) == 1:
                    with self.assertRaises(jobs.Invalid):
                        jobs.probe(Path("audio-only.mkv"), "demo")
                else:
                    self.assertEqual(jobs.probe(Path("av.mkv"), "demo"), ("24/1", streams))

    def test_corrupt_and_missing_video_streams(self):
        for response in (b"unreadable", b"{}", b'{"streams":[]}'):
            with (
                patch("jobs.sp.check_output", return_value=response),
                self.assertRaises(jobs.Invalid),
            ):
                jobs.probe(Path("broken.mp4"), "demo")
        with patch("jobs.sp.check_output", side_effect=subprocess.TimeoutExpired("ffprobe", 12)):
            with self.assertRaises(jobs.Invalid):
                jobs.probe(Path("slow.mp4"), "demo")

    def test_scan_counts_frames_detects_scene_and_rejects_vfr(self):
        first = "[Parsed_showinfo_2] n: 0 pts: 0 pts_time:0\n"
        cut = "[Parsed_scdet_1] lavfi.scd.time:0.04\n"
        with patch("jobs.sp.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.wait.return_value = 0
            proc.stderr = StringIO(
                first + cut + "[Parsed_showinfo_2] n: 1 pts: 40000 pts_time:0.04\n"
            )
            self.assertEqual(jobs.scan(Path("test.mkv"), 25.0, StringIO()), (2, b"0.040000000\n"))
            proc.stderr = StringIO(first + "[Parsed_showinfo_2] n: 1 pts: 55000 pts_time:0.055\n")
            with self.assertRaises(jobs.Invalid):
                jobs.scan(Path("test.mkv"), 25.0, StringIO())
            proc.kill.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
