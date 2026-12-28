"""Authenticated destinations, separate from the public progress snapshot."""

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import stat

from jobs import read
from . import motion


def _row(label, path, fps, state, receipt, frames, *, variant="Original", identity=None, seal=None):
    """Only identify a finished output when its receipt still matches the file."""
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Invalid destination")
    row = dict(label=label, variant=variant, fps=float(Fraction(fps)), path=str(path),
               folder=str(path.parent), state=state)
    if not receipt:
        if state in ("finished", "done", "complete"):
            row["state"] = "unavailable"
        return row
    row["state"] = "unavailable"
    try:
        if (receipt["path"] != str(path) or receipt["frames"] != frames or not frames
                or path.resolve(strict=True) != path):
            return row
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_size != receipt["bytes"]:
            return row
        if identity is not None:
            parent = path.parent.stat()
            if (receipt["id"] != identity or receipt["file_id"] != [info.st_dev, info.st_ino]
                    or receipt["directory_id"] != [parent.st_dev, parent.st_ino]):
                return row
        if seal is not None and receipt.get("seal") != seal:
            return row
        row.update(state="ready", bytes=info.st_size)
    except (OSError, RuntimeError, KeyError, TypeError):
        pass
    return row


def _motion_rows():
    root = os.environ.get("CLEAR_VIEW_MOTION_STATE")
    if not root:
        return
    with motion._directory(root) as fd:
        parts = motion._read(fd)["parts"]
    for part in parts:
        number = part.get("part")
        if type(number) is not int or not 1 <= number <= 128:
            continue
        with motion._directory(Path(root) / f"Part-{number}") as fd:
            manifest, _ = motion._document(fd, "manifest.json")
            try:
                receipt, _ = motion._document(fd, "finished.json")
            except FileNotFoundError:
                receipt = None
        config = manifest["part"]
        seal = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        state = part.get("phase", "queued")
        if not part.get("ready") and state == "waiting":
            state = "queued"
        frames = (config["frames"] * 5 + 1) // 2
        yield config["checkpoints"], _row(
            f"Part {number}", config["destination"], "60000/1001", state, receipt, frames,
            variant="Interpolated", seal=seal,
        )


def collect(queue):
    # Use checkpoint directories as internal join keys only. Never return
    # input locations, checkpoint paths, or arbitrary file contents.
    groups = {}
    if queue.legacy and hasattr(queue.legacy, "outputs"):
        for item in queue.legacy.outputs():
            key = str(item["checkpoints"])
            groups[key] = [_row(item["label"], item["destination"], item["fps"],
                                item["state"], item["receipt"], item["frames"])]
    for folder in queue.entries():
        request = read(folder / "request.json")
        checkpoint = folder / "output/Part-1"
        config = read(folder / "job.json")
        dest = Path(request["destination"])
        if not any(dest.is_relative_to(root) for root in queue.roots["destination"]):
            continue
        groups[str(checkpoint)] = [_row(
            dest.stem, dest, request["fps"], read(folder / "queue.json").get("state", "queued"),
            read(checkpoint / "finished.json"), config.get("frames"), identity=folder.name,
        )]
    motion_unavailable = False
    try:
        for key, row in _motion_rows():
            group = groups.setdefault(key, [])
            if group:
                row["label"] = group[0]["label"]
            group.append(row)
    except (KeyError, OSError, RuntimeError, ValueError, TypeError, OverflowError, RecursionError):
        motion_unavailable = True
    return dict(outputs=[row for group in groups.values() for row in group],
                motion_unavailable=motion_unavailable)
