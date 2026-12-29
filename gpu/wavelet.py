# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: combine replicated borders with dilated FP32 Gaussian convolution.
"""Single-frame 2176×3840 FP32 wavelet correction.

Call install(gpu) after stream86.install(). No CUDA work happens on import.
Only layouts matching the reference at all five levels use the fused path.
"""

import time

import torch
import triton
import triton.language as tl

_SHAPE = (1, 3, 2176, 3840)
_RADII = (1, 2, 4, 8, 16)
_GAUSSIAN = ((1 / 16, 1 / 8, 1 / 16), (1 / 8, 1 / 4, 1 / 8), (1 / 16, 1 / 8, 1 / 16))
_BLOCK = 128
LAST_PREFLIGHT = {}
CALLS = {"nchw": 0, "channels_last": 0, "legacy": 0}
_APPROVED = frozenset()


class _LayoutMismatch(RuntimeError):
    """Only numerical/layout mismatches can leave a different layout eligible."""


def stats():
    """Render call counts, excluding preflight launches."""
    return CALLS.copy()


@triton.jit
def _row(base, left, center, right):
    return tl.load(base + left), tl.load(base + center), tl.load(base + right)


@triton.jit
def _convolve(a, b, c, d, e, f, g, h, i, BLOCK: tl.constexpr):
    # Preserve the row-major depthwise accumulation order. Even though this
    # filter is separable, two 1D passes would round at different points.
    corner = tl.full((BLOCK,), 0.0625, tl.float32)
    edge = tl.full((BLOCK,), 0.125, tl.float32)
    center = tl.full((BLOCK,), 0.25, tl.float32)
    z = tl.fma(a, corner, tl.full((BLOCK,), 0.0, tl.float32))
    z = tl.fma(b, edge, z)
    z = tl.fma(c, corner, z)
    z = tl.fma(d, edge, z)
    z = tl.fma(e, center, z)
    z = tl.fma(f, edge, z)
    z = tl.fma(g, corner, z)
    z = tl.fma(h, edge, z)
    return tl.fma(i, corner, z)


@triton.jit(do_not_specialize=["radius"])
def _wavelet(
    X,
    Y,
    radius,
    STEP: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per physical float. For RGB-interleaved input, clamp pixels
    # while preserving the channel when the dilated window crosses an edge.
    stride: tl.constexpr = W * STEP
    plane = tl.program_id(2) * H * stride
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if STEP == 1:
        left = tl.maximum(x - radius, 0)
        right = tl.minimum(x + radius, stride - 1)
    else:
        channel = x % STEP
        left = tl.maximum(x - STEP * radius, channel)
        right = tl.minimum(x + STEP * radius, stride - STEP + channel)

    # For dilation r, interleave the r possible starting residues. Each
    # program writes 4 rows spaced r apart. H is divisible by 4*r and r is
    # a power of two. Sliding the window costs 18 loads for 4 outputs.
    group = tl.program_id(1)
    y = 4 * group - 3 * (group & (radius - 1))
    src = X + plane
    a, b, c = _row(src + tl.maximum(y - radius, 0) * stride, left, x, right)
    d, e, f = _row(src + y * stride, left, x, right)
    for t in tl.static_range(4):
        bottom = tl.minimum(y + (t + 1) * radius, H - 1)
        g, h, i = _row(src + bottom * stride, left, x, right)
        out = _convolve(a, b, c, d, e, f, g, h, i, BLOCK)
        tl.store(Y + plane + (y + t * radius) * stride + x, out)
        a, b, c = d, e, f
        d, e, f = g, h, i


def _candidate(value, radius, step):
    _, _, h, w = _SHAPE
    out = torch.empty_like(value, memory_format=torch.preserve_format)
    grid = (w * step // _BLOCK, h // 4, 3 // step)
    _wavelet[grid](
        value, out, radius, step, w, h, _BLOCK, num_warps=4, enable_fp_fusion=False
    )
    return out


def _layout(value, radius):
    if (
        value.device != torch.device("cuda:0")
        or value.dtype != torch.float32
        or value.shape != _SHAPE
        or value.requires_grad
        or value.is_neg()
        or type(radius) is not int
        or radius not in _RADII
        or torch.is_autocast_enabled()
    ):
        return None
    if value.is_contiguous():
        return 1
    if value.is_contiguous(memory_format=torch.channels_last):
        return 3
    return None


def _dispatch(value, radius):
    step = _layout(value, radius)
    if step not in _APPROVED:
        import exact_layout

        CALLS["legacy"] += 1
        return exact_layout.blur(value, radius)
    CALLS["nchw" if step == 1 else "channels_last"] += 1
    return _candidate(value, radius, step)


def _check_layout(legacy, device, generator, fmt, step, record):
    # Populate with normalized RGB, decoded BF16 and FP32 values. Stress
    # actual borders and signed zero. Follow the low-frequency chain all the
    # way through its fifth level, comparing every bit after every launch.
    value = torch.empty(_SHAPE, dtype=torch.float32, device=device, memory_format=fmt)
    value.random_(0, 256, generator=generator).div_(127.5).sub_(1.0)
    value[:, 0].uniform_(-1.0, 1.0, generator=generator)
    value[:, 1].copy_(value[:, 1].bfloat16())
    value[:, :, :4, :4].fill_(-0.0)
    value[:, :, -1, -1] = -1.0
    value[:, :, 0, -1] = 1.0
    for radius in _RADII:
        if _layout(value, radius) != step:
            raise _LayoutMismatch("Unexpected input layout, dtype, device or autocast")
        expected = legacy(value, radius)
        actual = _candidate(value, radius, step)
        if (
            expected.dtype != torch.float32
            or actual.dtype != torch.float32
            or expected.shape != actual.shape
            or not expected.is_contiguous(memory_format=fmt)
        ):
            raise _LayoutMismatch("Unexpected reference output layout, shape or dtype")
        reference_bits, candidate_bits = (
            expected.view(torch.int32),
            actual.view(torch.int32),
        )
        different = int(torch.count_nonzero(reference_bits != candidate_bits).item())
        record.append(
            dict(radius=radius, values=value.numel(), differing_values=different)
        )
        if different:
            raise _LayoutMismatch(
                f"FP32 mismatch at radius={radius}, {different} differing values"
            )
        value = expected
        del reference_bits, candidate_bits, actual, expected


@torch.inference_mode()
def preflight(gpu):
    """Compare both production layouts against the installed legacy implementation.

    Returns a JSON-friendly report. A mismatch removes that entire layout
    from consideration. Keep the reference blur for unsupported devices
    or layouts. Unexpected GPU failures still abort initialization.
    This function does not change the blur dispatch.
    """
    started = time.monotonic()
    report = dict(status="rejected", passed=False, shape=list(_SHAPE), layouts={})
    try:
        import exact_layout

        cc = exact_layout.cc
        if (
            cc._wavelet_blur not in (exact_layout.blur, _dispatch)
            or cc._GAUSSIAN_3X3 != _GAUSSIAN
            or gpu.WaveletColorCorrector is not cc.WaveletColorCorrector
        ):
            raise _LayoutMismatch(
                "Expected stream86.install() and the original FP32 Gaussian"
            )
        device = torch.device(gpu.dev)
        if (
            device != torch.device("cuda:0")
            or torch.cuda.current_device() != 0
            or torch.cuda.get_device_capability(device) != (8, 6)
            or "RTX 3090" not in torch.cuda.get_device_name(device)
        ):
            raise _LayoutMismatch(
                "Wavelet preflight requires RTX 3090 mapped to CUDA:0"
            )
        report["device"] = torch.cuda.get_device_name(device)
        generator = torch.Generator(device=device).manual_seed(42701)
        for name, fmt, step in (
            ("nchw", torch.contiguous_format, 1),
            ("channels_last", torch.channels_last, 3),
        ):
            record = report["layouts"][name] = dict(eligible=False, levels=[])
            try:
                _check_layout(
                    exact_layout.blur, device, generator, fmt, step, record["levels"]
                )
            except _LayoutMismatch as exc:
                record["error"] = str(exc)
            else:
                record["eligible"] = True
        eligible = [
            name for name, result in report["layouts"].items() if result["eligible"]
        ]
        if not eligible:
            errors = [
                f"{name}: {result['error']}"
                for name, result in report["layouts"].items()
            ]
            raise _LayoutMismatch("No bit-exact wavelet layout. " + " / ".join(errors))
        report["status"] = "full" if len(eligible) == 2 else "partial"
        report["eligible"] = eligible
        report["passed"] = True
    except _LayoutMismatch as exc:
        report["error"] = str(exc)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["elapsed_s"] = round(time.monotonic() - started, 4)
        LAST_PREFLIGHT.clear()
        LAST_PREFLIGHT.update(report)
    return report


def install(gpu):
    """Publish only layouts passing every full-resolution check."""
    global _APPROVED
    import exact_layout

    if exact_layout.cc._wavelet_blur is _dispatch:
        return LAST_PREFLIGHT
    result = preflight(gpu)
    if not result["passed"]:
        return result
    _APPROVED = frozenset(1 if name == "nchw" else 3 for name in result["eligible"])
    exact_layout.cc._wavelet_blur = _dispatch
    return LAST_PREFLIGHT
