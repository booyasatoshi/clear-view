# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: upload resized RGB bytes and recover normalized values on CUDA.
"""Compact input for a streaming BF16 worker.

Preserve Pillow's resized RGB bytes until a projection or color reference needs
them. The two device tables keep the FP32 reference independent of BF16 rounding.
The preflight compares all three window layouts against the installed reader
before replacing either the reader or the window builder in this process.
"""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_frame(
    Src, Table, Dst, frames, P, LAYOUT: tl.constexpr, BLOCK: tl.constexpr
):
    # Dst points to [0, :, frame] inside the exact layout of the old .to().
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if LAYOUT == 0:  # packed C,T,H,W (multiple source batches)
        channel = tl.program_id(1)
        valid = index < P
        src_idx = index * 3 + channel
        dst_idx = channel * frames * P + index
    else:
        valid = index < 3 * P
        src_idx = index
        if LAYOUT == 1:  # T,H,W,C (one source batch)
            dst_idx = index
        else:  # H,W,T,C where a repeated last frame was the entire window
            dst_idx = (index // 3) * (3 * frames) + index % 3
    sample = tl.load(Src + src_idx, mask=valid, other=0).to(tl.int32)
    value = tl.load(Table + sample)
    tl.store(Dst + dst_idx, value, mask=valid)


class _InputMismatch(RuntimeError):
    """Keep the original input path if the candidate differs from its reference."""


_counts = dict(windows_uploaded=0, bf16_frames=0, fp32_frames=0, rgb8_h2d_bytes=0)


def stats():
    """Observed input requests and RGB payloads only, excluding preflight."""
    return _counts.copy()


def _lut_cpu():
    # Execute the pinned upstream routine's exact normalization on the CPU.
    # Never derive the FP32 color reference from rounded BF16 conditioning.
    values = torch.arange(256, dtype=torch.float32, device="cpu")
    values.div_(127.5).sub_(1.0)
    return {torch.float32: values, torch.bfloat16: values.to(torch.bfloat16)}


def _resize(frames, request, *, stream):
    # gpu.Frames.load still performs the same RGB24 decode and symmetric
    # border extension. Its ndarray already has the old np.stack shape.
    from inference.preprocessing.input import pil_center_crop_resize

    if (
        not stream
        or frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[-1] != 3
    ):
        raise ValueError("Expected an RGB8 batch in stream mode")
    resized = pil_center_crop_resize(
        frames, request.height, request.width, resample=Image.Resampling.BICUBIC
    )
    if resized.dtype != np.uint8 or resized.shape != (
        len(frames),
        request.height,
        request.width,
        3,
    ):
        raise _InputMismatch("Unexpected Pillow input geometry")
    return torch.from_numpy(np.ascontiguousarray(resized))


def _strides(layout, t, h, w):
    p = h * w
    if layout == 0:
        return (3 * t * p, t * p, p, w, 1)
    if layout == 1:
        return (3, 1, 3 * p, 3 * w, 3)
    # A tail consisting entirely of torch.expand() has a zero temporal
    # stride. PyTorch's copy into dense storage puts time next to RGB.
    if layout == 2:
        return (3, 1, 3 if t > 1 else 0, 3 * t * w, 3 * t)
    raise ValueError("Unsupported compact RGB layout")


class _Window:
    """The only operations used by projection, stream noise and decoding."""

    __slots__ = ("data", "layout", "tables", "shape")

    def __init__(self, data, layout, tables):
        n, h, w, channels = data.shape
        if not (
            0 < n <= 17
            and channels == 3
            and data.dtype == torch.uint8
            and data.device.type == "cpu"
            and data.is_contiguous()
        ):
            raise ValueError("Expected a compact THWC input window")
        self.data = data
        self.layout = layout
        self.tables = tables
        self.shape = torch.Size((1, channels, n, h, w))

    def __getitem__(self, key):
        # Projection requests one or four frames. Color requests one.
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or key[:2] != (slice(None),) * 2
            or not isinstance(key[2], slice)
            or key[2].step not in (None, 1)
        ):
            raise IndexError("Only contiguous temporal slices are supported")
        return _Window(self.data[key[2]], self.layout, self.tables)

    def to(self, device, dtype=None):
        dev = torch.device(device)
        dt = torch.float32 if dtype is None else dtype
        if (
            dev != torch.device("cuda:0")
            or dt not in self.tables
            or not self.data.is_pinned()
        ):
            raise RuntimeError("Expected pinned RGB input on the selected CUDA worker")
        _, _, n, h, w = self.shape
        p = h * w
        table = self.tables[dt]
        out = torch.empty_strided(
            self.shape, _strides(self.layout, n, h, w), dtype=dt, device=dev
        )
        # Stream order protects reuse of this single 23.9 MiB staging frame.
        # The pinned source belongs to PyTorch's host allocator, which records
        # the async copy's event before returning its storage to the pool.
        # A later color request uploads the byte frame again, avoiding a full
        # extra 382.5 MiB GPU batch across decode.
        staging = torch.empty((h, w, 3), dtype=torch.uint8, device=dev)
        grid = (
            (triton.cdiv(p, 1024), 3)
            if self.layout == 0
            else (triton.cdiv(3 * p, 1024),)
        )
        for j in range(n):
            staging.copy_(self.data[j], non_blocking=True)
            _unpack_frame[grid](
                staging,
                table,
                out[0, :, j],
                n,
                P=p,
                LAYOUT=self.layout,
                BLOCK=1024,
                num_warps=4,
            )
        _counts["windows_uploaded"] += 1
        _counts["bf16_frames" if dt == torch.bfloat16 else "fp32_frames"] += n
        _counts["rgb8_h2d_bytes"] += self.data.numel()
        return out


def _gather(source, first, end, tables, *, pin=True):
    if not (source.n > 0 and 0 <= first < end and end - first <= 17):
        raise ValueError("Unexpected input window range")
    pieces = []
    i = first
    while i < end:
        if i >= source.n:
            pieces.append(source.ready[-1].result()[-1:].expand(end - i, -1, -1, -1))
            break
        stop = min((i // 16 + 1) * 16, end, source.n)
        pieces.append(source.ready[i // 16].result()[i % 16 : i % 16 + stop - i])
        i = stop
    # The baseline Rust path materializes CTHW for multi-piece windows,
    # otherwise it returns a strided view of the original interleaved batch.
    layout = (
        0 if len(pieces) > 1 else (2 if first >= source.n and end - first > 1 else 1)
    )
    data = torch.empty(
        (end - first, *pieces[0].shape[1:]),
        dtype=torch.uint8,
        device="cpu",
        pin_memory=pin,
    )
    cursor = 0
    for piece in pieces:
        if piece.dtype != torch.uint8 or piece.device.type != "cpu":
            raise RuntimeError("Expected a CPU byte tensor from the compact reader")
        data[cursor : cursor + len(piece)].copy_(piece)
        cursor += len(piece)
    if cursor != end - first:
        raise RuntimeError("Incomplete input window")
    return _Window(data, layout, tables)


def _fixtures(reference_resize):
    """Two 16-frame batches, one containing all 256 codes, one resized."""
    request = SimpleNamespace(height=16, width=32)
    base, candidate = [
        SimpleNamespace(n=32, ready=[Future(), Future()]) for _ in range(2)
    ]
    for i, (h, w) in enumerate(((16, 32), (8, 16))):
        data = np.arange(16 * h * w * 3, dtype=np.uint8).reshape(16, h, w, 3)
        data += np.arange(16, dtype=np.uint8)[:, None, None, None] * 31 + i * 7
        base.ready[i].set_result(reference_resize(data, request, stream=True))
        candidate.ready[i].set_result(_resize(data, request, stream=True))
    return base, candidate


def _checks(base, candidate, tables, pin):
    import input_fast

    # P is dynamic. The tiny test and the real frame have identical Triton
    # alignment specializations. Cover 1, 4/13 and 16-frame launches, including
    # the less common non-aligned destination in a repeated tail.
    for i, j in ((0, 17), (0, 13), (15, 31), (16, 32), (28, 36), (32, 36), (32, 33)):
        ref = input_fast.get(base, i, j)
        window = _gather(candidate, i, j, tables, pin=pin)
        if window.shape != ref.shape:
            raise _InputMismatch("Unexpected compact RGB geometry")
        for span, dtype in (
            (slice(None), torch.bfloat16),
            (slice(0, 4), torch.bfloat16),
            (slice(0, 1), torch.bfloat16),
            (slice(-1, None), torch.float32),
        ):
            yield ref[:, :, span], window[:, :, span], dtype


@torch.inference_mode()
def _preflight(gpu, tables):
    base, candidate = _fixtures(gpu._frames_to_tensor)
    tests, values = 0, 0
    for ref, window, dtype in _checks(base, candidate, tables, pin=True):
        expected = ref.to(device=gpu.dev, dtype=dtype)
        bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
        actual = window.to(device=gpu.dev, dtype=dtype)
        if (
            expected.shape != actual.shape
            or expected.stride() != actual.stride()
            or expected.dtype != actual.dtype
            or not torch.equal(expected.view(bits), actual.view(bits))
        ):
            raise _InputMismatch(
                f"Compact RGB mismatch for layout {window.layout}, "
                f"{tuple(ref.shape)}, {dtype}, strides "
                f"{expected.stride()} vs {actual.stride()}"
            )
        if dtype == torch.bfloat16:
            gpu_cast = ref.to(gpu.dev).to(dtype)
            if not torch.equal(gpu_cast.view(bits), actual.view(bits)):
                raise _InputMismatch("Compact table differs from GPU BF16 cast")
        tests += 1
        values += actual.numel()
    return dict(
        passed=True,
        comparisons=tests,
        values=values,
        rgb_codes=256,
        layouts=["planar", "interleaved", "repeated"],
        staging_frames=1,
    )


def install(gpu):
    """Qualify once at startup, before creating a session or prefetching input.

    A mismatch leaves both worker hooks unchanged. CUDA and allocation errors
    propagate so a worker cannot continue with a damaged CUDA context.
    """
    if gpu.dev != torch.device("cuda:0") or gpu.dt != torch.bfloat16:
        return dict(
            passed=False, error="Compact input requires the CUDA:0 BF16 renderer"
        )
    if gpu._frames_to_tensor is _resize:
        raise RuntimeError("Compact transport is already installed")
    tables = {dt: value.to(gpu.dev) for dt, value in _lut_cpu().items()}
    try:
        result = _preflight(gpu, tables)
    except _InputMismatch as exc:
        return dict(passed=False, error=str(exc))
    finally:
        for key in _counts:
            _counts[key] = 0

    class CompactWindows(gpu.Windows):
        def _pack(self, key):
            with torch.inference_mode():
                return _gather(self.shot, *key, tables)

    gpu._frames_to_tensor = _resize
    gpu.Windows = CompactWindows
    return result
