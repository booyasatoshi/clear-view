"""Bounded same-origin HTTP server with an optional private IPv4 listener."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ipaddress
import json
import subprocess
import threading
import time
from urllib.parse import urlsplit

from . import segments, media, auth, motion

HERE = Path(__file__).resolve().parent
access = None
snapshot_at = -1e6
snapshot_data = None
snapshot_lock = threading.Lock()


def snapshot(local):
    global snapshot_at, snapshot_data
    with snapshot_lock:
        if snapshot_data is None or time.monotonic() - snapshot_at >= 2:
            data = media.build_status(access.manager)
            if (report := motion.status()) is not None:
                data = dict(data, motion=report)
            snapshot_data = {
                k: json.dumps(
                    dict(data, control=dict(data["control"], local=k)),
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
                for k in (True, False)
            }
            snapshot_at = time.monotonic()
        return snapshot_data[local]


class Dashboard(BaseHTTPRequestHandler):
    server_version = "ClearView"
    sys_version = ""

    def log_message(self, *args):
        pass  # Avoid recording paths, query strings or other client input.

    def respond(self, code, data=b"", mime="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control", "private, max-age=30" if mime == "image/jpeg" else "no-store"
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; font-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if code == 503:
            self.send_header("Retry-After", "3")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_POST(self):
        global snapshot_at
        if not access:
            return self.respond(403)
        try:
            access.post(self)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if self.path in ("/api/control", "/api/jobs", "/api/motion"):
                with snapshot_lock:
                    snapshot_at = -1e6

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            port = self.server.server_port
            allowed = {f"{name}:{port}" for name in self.server.hosts}
            host = self.headers.get("Host", "").lower()
            # Allow links to the page. Keep API and image requests same-origin.
            navigation = (
                self.command == "GET"
                and self.path in ("/", "/index.html")
                and self.headers.get("Sec-Fetch-Mode") == "navigate"
                and self.headers.get("Sec-Fetch-Dest") == "document"
            )
            if (
                len(self.headers.get_all("Host", [])) != 1
                or host not in allowed
                or (
                    not navigation
                    and self.headers.get("Sec-Fetch-Site", "none") not in {"none", "same-origin"}
                )
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                return self.respond(403, b"Dashboard access denied")
            target = urlsplit(self.path)
            if target.scheme or target.netloc or target.fragment:
                return self.respond(400)
            if self.path in ("/", "/index.html"):
                index = HERE / "index.html"
                if not index.is_file() or index.is_symlink():
                    return self.respond(503, b"Dashboard unavailable")
                return self.respond(200, index.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/status":
                return self.respond(
                    200, snapshot(auth.Access.local(self)), "application/json; charset=utf-8"
                )
            if target.path.startswith("/api/segment/"):
                if access.manager.legacy and "/Clear-View-" not in self.path:
                    return access.manager.legacy.play(self)
                return segments.serve(self)
            if self.path == "/logo.png":
                return self.respond(200, (HERE / "logo.png").read_bytes(), "image/png")
            if self.path == "/favicon.ico":
                return self.respond(204)
            if target.path in (
                "/api/preview/source",
                "/api/preview/output",
                "/api/detail/source",
                "/api/detail/output",
            ):
                if access.manager.legacy and "?job=" not in self.path:
                    data = access.manager.legacy.thumbnail(self.path)
                else:
                    data = media.thumbnail(self.path)
                if data:
                    mime = "image/png" if target.path.startswith("/api/detail/") else "image/jpeg"
                    return self.respond(200, data, mime)
            return self.respond(404, b"Not found")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, OSError, TypeError, OverflowError, subprocess.SubprocessError):
            try:
                self.respond(503, b"Temporarily unavailable")
            except OSError:
                pass


class LocalServer(ThreadingHTTPServer):
    hosts = ("127.0.0.1", "localhost")
    daemon_threads = True
    request_queue_size = 12
    slots = threading.BoundedSemaphore(12)

    def process_request(self, request, client_address):
        request.settimeout(12)
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class LANServer(LocalServer):
    def verify_request(self, request, client_address):
        peer = ipaddress.IPv4Address(client_address[0])
        return peer in self.lan.network and peer not in (
            self.lan.network.network_address,
            self.lan.network.broadcast_address,
        )


def serve_lan(port, lan):
    while True:
        try:
            with LANServer((str(lan.ip), port), Dashboard) as listener:
                listener.hosts = (str(lan.ip),)
                listener.lan = lan
                print(f"Dashboard on http://{lan.ip}:{port}/ for {lan.network}", flush=True)
                listener.serve_forever()
        except OSError as exc:
            print(f"LAN listener unavailable ({exc}). Retrying in 30 seconds.", flush=True)
            time.sleep(30)
