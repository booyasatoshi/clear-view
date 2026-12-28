# SPDX-License-Identifier: Apache-2.0
"""The interpolation monitor has a separate, optional state directory.

The dashboard can only request a pause or withdraw one. It never changes a
checkpoint, signals a process or asks the upscaling queue to do either action.
"""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import stat
import threading
import time


MAX_SIZE = 65536
FINISHED = ("done", "finished", "complete")
guard = threading.Lock()


@contextmanager
def _directory(path):
    # Pin the directory for this operation, never traverse symlinks. None of
    # these components or the two leaf names come from an HTTP request.
    root = Path(path)
    if not root.is_absolute() or len(root.parts) < 2 or ".." in root.parts:
        raise ValueError
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for name in root.parts[1:]:
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError
        yield fd
    finally:
        os.close(fd)


def _regular(info):
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.getuid()
        and info.st_nlink == 1
    )


def _paused(fd):
    try:
        info = os.stat("pause", dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not _regular(info) or info.st_size:
        raise ValueError
    return True


def _public(record, numbers, strings):
    """Only share the documented display fields, excluding paths and debug data."""
    if not isinstance(record, dict):
        raise ValueError
    result = {}
    for key in numbers.split():
        n = record.get(key)
        if type(n) in (int, float) and math.isfinite(n) and 0 <= n <= 2**53 - 1:
            result[key] = n
    for key in strings.split():
        s = record.get(key)
        if isinstance(s, str):
            result[key] = s[:300]
    return result


def _document(fd, name):
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as f:
        info = os.fstat(f.fileno())
        if not _regular(info) or info.st_size > MAX_SIZE:
            raise ValueError
        raw = f.read(MAX_SIZE + 1)
        if len(raw) > MAX_SIZE:
            raise ValueError
    return json.loads(raw), info.st_mtime


def _read(fd):
    data, modified = _document(fd, "status.json")
    report = _public(data, "fps eta_seconds", "phase message updated")
    if not report.get("phase"):
        raise ValueError
    for key, fields, names in (
        ("parts", "part total completed ready completed_output total_output eta_seconds", "phase filename"),
        ("gpus", "index part start end through_frame fps gpu_pct used_mib temperature_c", "name phase message"),
    ):
        rows = data.get(key, [])
        if not isinstance(rows, list) or len(rows) > 128:
            raise ValueError
        report[key] = [_public(row, fields, names) for row in rows]
    for part in report["parts"]:
        if "filename" in part:
            part["filename"] = Path(part["filename"]).name
    report["pause_requested"] = _paused(fd)
    report["stale"] = report["phase"] not in FINISHED and time.time() - modified > 180
    report["controllable"] = not report["stale"] and report["phase"] not in FINISHED
    return report


def status():
    path = os.environ.get("CLEAR_VIEW_MOTION_STATE")
    if not path:
        return None
    try:
        with _directory(path) as fd:
            return _read(fd)
    except (OSError, ValueError, OverflowError, RecursionError):
        return dict(phase="offline", controllable=False, message="Waiting for interpolation status.")


def control(action):
    path = os.environ.get("CLEAR_VIEW_MOTION_STATE")
    if not path:
        return 404, "Interpolation is not configured."
    try:
        with guard, _directory(path) as fd:
            report = _read(fd)
            if not report["controllable"]:
                return 409, "Check the current interpolation status."
            if action == "pause" and not report["pause_requested"]:
                os.close(os.open("pause", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                                 0o600, dir_fd=fd))
                return 200, "Interpolation pause requested. Upscaling continues independently."
            if action == "resume" and report["pause_requested"]:
                os.unlink("pause", dir_fd=fd)
                return 200, "Interpolation resume requested."
            return 409, "The interpolation request has already changed."
    except (OSError, ValueError, OverflowError, RecursionError):
        return 503, "Interpolation controls are unavailable. Check the worker status."
