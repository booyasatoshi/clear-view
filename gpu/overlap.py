# SPDX-License-Identifier: Apache-2.0
"""Own one speculative CPU input and an optional staged attention cache.

The session owns this handoff. Only the render thread touches CUDA. All
FFmpeg work finishes before the caller can close its input file, retry an
encode, publish a checkpoint or start the next transformer pass.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

GIB = 1 << 30


def available():
    """Respect host and ancestor cgroup v2 limits. Unknown capacity means serial."""
    try:
        info = Path("/proc/meminfo").read_text().splitlines()
        free = (
            int(next(s for s in info if s.startswith("MemAvailable:")).split()[1])
            * 1024
        )
        root = Path("/sys/fs/cgroup")
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if not line.startswith("0::"):
                continue
            group = (root / line[3:].lstrip("/")).resolve()
            while group.is_relative_to(root):
                limit = group / "memory.max"
                if limit.is_file():
                    value = limit.read_text().strip()
                    if value != "max":
                        used = int((group / "memory.current").read_text())
                        free = min(free, int(value) - used)
                if group == root:
                    break
                group = group.parent
        return max(0, free)
    except (OSError, ValueError, IndexError, StopIteration):
        return 0


def can_prefetch(length):
    # Budget the reference FP32 representation even when RGB8 is enabled.
    # Include four lookahead frames, one packed group and the decoder tail.
    return available() >= (length + 4 + 16) * 3840 * 2176 * 3 * 4 + 16 * GIB


def signature(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def encode_attempt(out, encode):
    """A failed speculative encode must leave the reserved path untouched.

    NVENC can fail after creating its output. Keep any partial file private
    to this attempt and use a no-replace hard link on the same filesystem.
    """
    with TemporaryDirectory(dir=out.parent, prefix=".encode-") as private:
        stage = Path(private) / out.name
        result = encode(stage)
        if not result.returncode:
            out.hardlink_to(stage)
        return result


class Handoff:
    def __init__(self, path, first, end, total, carry, rate, frames, windows):
        self.request = (path, first, end, total, carry, rate)
        self.identity = signature(path)
        self.staged = None
        self.windows = None
        self.reader = ThreadPoolExecutor(1, thread_name_prefix="next-input")
        try:
            count = min(end - first + (4 if carry else 0), total - first)
            self.shot = frames(path, first, count, self.reader, rate)
            win = self.windows = windows(self.shot, end - first, True)
            win.future = win.pool.submit(win._pack, win.order[0])
        except BaseException:
            self.close()
            raise

    def matches(self, path, first, end, total, skip, carry, rate):
        if skip or self.request != (path, first, end, total, carry, rate):
            return False
        if signature(path) != self.identity:
            raise RuntimeError("Source changed during input prefetch")
        return True

    def close(self):
        try:
            if self.windows is not None:
                self.windows.pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self.reader.shutdown(wait=True)
            self.release()

    def release(self):
        if self.staged is not None:
            resident, model = self.staged[:2]
            if resident.storage is not self.staged[2]:
                raise RuntimeError("Staged attention allocation changed")
            self.staged = None
            resident.release(model)

    def claim(self, resident, model, source):
        """Return true only for the exact GPU allocation, views and CPU source."""
        if self.staged is None:
            return False
        owner, network, storage, saved, views = self.staged
        current = tuple(b.self_attn._kv for b in model.bundle.denoiser.blocks)
        if (
            owner is not resident
            or network is not model
            or saved is not source
            or storage is not resident.storage
            or len(views) != len(current)
            or any(a is not b for a, b in zip(views, current))
        ):
            raise RuntimeError("Continuation state changed during encode")
        # From here on, the ordinary inference path owns and releases storage.
        self.staged = None
        return True

    def encode(self, run, cuda, resident, model, history, source, metrics):
        if source is None or resident.storage is not None or self.staged is not None:
            raise RuntimeError("Expected inactive attention cache")
        if cuda.mem_get_info()[0] <= source.numel() * source.element_size() + 4 * GIB:
            metrics["stage"] = "serial_vram"
            return run()

        def timed_encode():
            start = monotonic()
            result = run()
            return result, start, monotonic()

        with ThreadPoolExecutor(1, thread_name_prefix="nvenc") as executor:
            job = executor.submit(timed_encode)
            start = monotonic()
            resident.reserve(model)
            views = tuple(b.self_attn._kv for b in model.bundle.denoiser.blocks)
            self.staged = resident, model, resident.storage, source, views
            del views  # Release the final reference before any serial NVENC retry.
            history.load(resident.storage, source)
            cuda.synchronize()
            stop = monotonic()
            result, a, b = job.result()
        metrics.update(
            stage="restored", overlap_s=round(max(0, min(stop, b) - max(start, a)), 6)
        )
        if result.returncode:
            self.release()
            cuda.empty_cache()
            metrics["stage"] = "serial_retry"
        return result
