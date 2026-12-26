# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: combine RMS normalization, rotary embedding, and window partitioning.
"""Exact RMSNorm output, 3D rotary transform and 2x8x8 window partition.

The baseline's
torch.float32 mean-square reduction and inverse square root remain unchanged.
No CUDA work at import. The caller supplies one pre-projected Q or K tensor.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, Y):
    pos = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = tl.load(X + pos).to(tl.float32)
    tl.store(Y + pos, v * v)


def squares(x):
    assert x.is_contiguous() and x.numel() % 1024 == 0
    out = torch.empty_like(x, dtype=torch.float32)
    _square[(x.numel() // 1024,)](x, out, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _fused(X, Inv, W, Cos, Sin, Out):
    # Each program handles four contiguous heads from the same token.
    p = tl.program_id(0)
    tok = p // 3
    base = (p % 3) * 512
    lane = tl.arange(0, 512)
    channel = base + lane
    inv = tl.load(Inv + tok)
    values = tl.load(X + tok * 1536 + channel).to(tl.float32)
    weights = tl.load(W + channel).to(tl.float32)
    # Exact cast boundaries of RMSNorm.forward: normalize in FP32, round,
    # multiply by the BF16 vector, round again before the rotary transform.
    n = (values * inv).to(tl.bfloat16, fp_downcast_rounding="rtne")
    scaled = (n.to(tl.float32) * weights).to(tl.bfloat16, fp_downcast_rounding="rtne")
    left, right = tl.split(tl.reshape(scaled, (256, 2)))
    a = left.to(tl.float64)
    b = right.to(tl.float64)
    angle = tok * 64 + tl.arange(0, 256) % 64
    c = tl.load(Cos + angle)
    s = tl.load(Sin + angle)
    # Exactly resident.rotate: separate FP64 multiplications, then FP32/BF16.
    r = (a * c - b * s).to(tl.float32).to(tl.bfloat16, fp_downcast_rounding="rtne")
    i = (b * c + a * s).to(tl.float32).to(tl.bfloat16, fp_downcast_rounding="rtne")
    rotated = tl.reshape(tl.join(r, i), (512,))
    # 4x136x240 tokens become 2x17x30 windows of 2x8x8 tokens.
    frame = tok // 32640
    row = (tok // 240) % 136
    col = tok % 240
    window = (frame // 2) * 510 + (row // 8) * 30 + col // 8
    inside = (frame % 2) * 64 + (row % 8) * 8 + col % 8
    head = channel // 128
    dest = ((head * 1020 + window) * 128 + inside) * 128 + lane % 128
    tl.store(Out + dest, rotated)


def proj(norm_module, x, shape, offset):
    """Return contiguous [1,12,1020,128,128] BF16 on CUDA:0, input unmodified."""
    import resident

    if not (
        tuple(shape) == (4, 136, 240)
        and x.shape == (1, 130560, 1536)
        and x.is_cuda
        and x.device.index == 0
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and norm_module.weight.shape == (1536,)
        and norm_module.weight.dtype == x.dtype
        and norm_module.weight.device == x.device
        and norm_module.weight.is_contiguous()
    ):
        raise ValueError(
            "RMS/RoPE kernel requires the resident CUDA:0 2176x3840 BF16 layout."
        )
    # Use the same 16,384-token split, dtype, axis and reduction as resident.norm.
    # Compute before allocating the output to keep peak transient storage small.
    inv = torch.cat(
        [
            torch.rsqrt(squares(part).mean(dim=-1, keepdim=True) + norm_module.eps)
            for part in x.split(16384, dim=1)
        ],
        dim=1,
    )
    c, s = resident.tables(tuple(shape), offset)
    out = x.new_empty((1, 12, 1020, 128, 128))
    _fused[(130560 * 3,)](
        x, inv, norm_module.weight, c, s, out, num_warps=4, enable_fp_fusion=False
    )
    return out
