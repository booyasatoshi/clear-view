"""Same-origin action endpoint. Verify credentials before handling any user-supplied paths."""

from jobs import Invalid
from . import motion, outputs
import hmac
import json
import os
import re
import stat
import threading
import time
from collections import OrderedDict


class Access:
    def __init__(self, manager, secret):
        st = secret.lstat()
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
            or st.st_size > 100
        ):
            raise ValueError("Control code must be a private regular file")
        self.token = secret.read_text().strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{20,64}", self.token):
            raise ValueError("Invalid dashboard control code")
        self.manager = manager
        self.guard = threading.Lock()
        self.failures = OrderedDict()

    @staticmethod
    def local(handler):
        return (
            handler.server.server_address[0] == "127.0.0.1"
            and handler.client_address[0] == "127.0.0.1"
        )

    def authenticate(self, h):
        peer = h.client_address[0]
        value = h.headers.get("X-Clear-View-Control", "")
        expected = "local" if self.local(h) else self.token
        with self.guard:
            now = time.monotonic()
            count, until = self.failures.get(peer, (0, 0))
            if now >= until:
                count, until = 0, now + 60
            if count >= 8:
                return 429
            if value.isascii() and hmac.compare_digest(value, expected):
                self.failures.pop(peer, None)
                return 200
            self.failures[peer] = (count + 1, until)
            while len(self.failures) > 256:
                self.failures.popitem(last=False)
            return 401

    def post(self, h):
        h.close_connection = True

        def reply(status, msg):
            return h.respond(
                status,
                json.dumps(dict(ok=status == 200, message=msg)).encode(),
                "application/json; charset=utf-8",
            )

        if h.path not in ("/api/control", "/api/jobs", "/api/motion", "/api/outputs"):
            return reply(404, "Not found.")
        for key in ("Host", "Content-Length", "Content-Type", "Origin", "X-Clear-View-Control"):
            if len(h.headers.get_all(key, [])) != 1:
                return reply(
                    401 if key == "X-Clear-View-Control" else 403,
                    "An authenticated dashboard request is required.",
                )
        host = h.headers["Host"].lower()
        if (
            host not in {f"{item}:{h.server.server_port}" for item in h.server.hosts}
            or h.headers["Origin"] != "http://" + host
            or h.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"
            or h.headers.get_content_type() != "application/json"
            or "Transfer-Encoding" in h.headers
            or "Expect" in h.headers
            or not re.fullmatch("[1-9][0-9]{0,4}", h.headers["Content-Length"])
        ):
            return reply(403, "Use this dashboard on the trusted network.")
        code = self.authenticate(h)
        if code != 200:
            return reply(
                code,
                "Too many attempts. Wait a minute."
                if code == 429
                else "Check your dashboard control code.",
            )
        try:
            n = int(h.headers["Content-Length"])
            if n > 16384:
                return reply(413, "Request too large.")
            data = h.rfile.read(n)
            if len(data) != n:
                raise ValueError
            request = json.loads(data)
            if not isinstance(request, dict):
                raise ValueError
            if h.path == "/api/outputs":
                if request:
                    raise ValueError
                try:
                    result = outputs.collect(self.manager)
                    return h.respond(
                        200, json.dumps(dict(ok=True, **result), allow_nan=False).encode(),
                        "application/json; charset=utf-8",
                    )
                except (OSError, KeyError, TypeError, ValueError, RuntimeError, ArithmeticError):
                    return reply(503, "Output locations are currently unavailable.")
            if h.path == "/api/motion":
                if set(request) != {"action"} or request["action"] not in ("pause", "resume"):
                    raise ValueError
                return reply(*motion.control(request["action"]))
            if h.path == "/api/jobs":
                try:
                    result = self.manager.request(request)
                    return h.respond(
                        200,
                        json.dumps(dict(ok=True, **result)).encode(),
                        "application/json; charset=utf-8",
                    )
                except Invalid as exc:
                    return reply(400, str(exc))
                except (RuntimeError, OSError):
                    return reply(
                        400, "Cannot access that file or folder. Check the path and permissions."
                    )
            if set(request) not in ({"action"}, {"action", "job"}) or request["action"] not in (
                "pause",
                "scene",
                "cancel",
                "resume",
            ):
                raise ValueError
        except (OSError, ValueError, RecursionError):
            return reply(400, "Invalid control request.")
        try:
            ok, message = self.manager.act(request["action"], request.get("job"))
            return reply(200 if ok else 409, message)
        except Exception as exc:
            print("Controller error:", type(exc).__name__, flush=True)
            return reply(
                503, "Unable to confirm the requested change. Check the latest render status."
            )
