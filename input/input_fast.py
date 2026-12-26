# SPDX-License-Identifier: Apache-2.0
"""CPU-only replacement for Frames.get. Run bash input/build.sh before use."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import mmap
from threading import Lock
from weakref import finalize
from pathlib import Path
import torch

_copy = ct.CDLL(str(Path(__file__).with_name("librgb_window.so"))).rgb_window
_copy.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p] + [ct.c_size_t] * 4
_copy.restype = None
_workers = 4
_pool = ThreadPoolExecutor(_workers, thread_name_prefix="flash_rgb")

# Only cache one common-size destination (~1.49 GiB). Its memoryview is
# retained by PyTorch's storage owner while any Tensor or view still uses it.
_idle = None
_lock = Lock()
_capacity = 16 * 2176 * 3840 * 3 * 4


def _recycle(mem):
    global _idle
    with _lock:
        if _idle is None:
            _idle = mem


def _empty(shape):
    global _idle
    count = 1
    for dim in shape:
        count *= dim
    if count * 4 != _capacity:
        return torch.empty(shape, dtype=torch.float32, device="cpu")
    with _lock:
        mem, _idle = _idle, None
    if mem is None:
        mem = mmap.mmap(-1, _capacity, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    owner = memoryview(mem)
    out = torch.frombuffer(owner, dtype=torch.float32).view(shape)
    cb = finalize(owner, _recycle, mem)
    cb.atexit = False
    return out


def _copy_part(frames, tensor, pixels, plane, start, end, parts):
    # Retain src and destination tensors in each future even on interruption.
    _copy(frames, tensor.data_ptr(), pixels, plane, start, end)


def get(shot, i, j):
    """Gather normalized input frames with tail padding and CTHW layout."""
    if not 0 <= i < j or shot.n <= 0:
        raise ValueError("Invalid temporal window")
    parts = []
    while i < j:
        if i >= shot.n:
            parts.append(
                shot.ready[-1].result()[:, :, -1:].expand(-1, -1, j - i, -1, -1)
            )
            break
        stop = min((i // 16 + 1) * 16, j, shot.n)
        parts.append(shot.ready[i // 16].result()[:, :, i % 16 : i % 16 + stop - i])
        i = stop
    if len(parts) <= 1:
        return parts[0]
    h, w = parts[0].shape[-2:]
    ptrs = []
    for x in parts:
        if (
            x.shape[:2] != (1, 3)
            or x.shape[-2:] != (h, w)
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.stride(1) != 1
            or x.stride(3) != 3 * w
            or x.stride(4) != 3
            or x.requires_grad
            or x.is_neg()
            or h * w == 0
        ):
            return torch.cat(parts, dim=2)
        ptrs.extend(x.data_ptr() + k * x.stride(2) * 4 for k in range(x.size(2)))
    frames = (ct.c_void_p * len(ptrs))(*ptrs)
    dst = _empty((1, 3, len(ptrs), h, w))
    pixels = h * w
    plane = pixels * len(ptrs)
    if plane < 2**18:
        _copy(frames, dst.data_ptr(), pixels, plane, 0, plane)
    else:
        step = ((plane + 64 * _workers - 1) // (64 * _workers)) * 64
        tasks = [
            _pool.submit(
                _copy_part,
                frames,
                dst,
                pixels,
                plane,
                start,
                min(plane, start + step),
                parts,
            )
            for start in range(0, plane, step)
        ]
        for t in tasks:
            t.result()
    return dst
