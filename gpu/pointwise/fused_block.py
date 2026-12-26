# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: fuse BF16 modulation and gated residuals.
"""Bit-exact BF16 elementwise fusion for the resident FlashVSR+ Turbo driver.

Import and call install() *after* resident and the GPU worker are loaded.
The patch is process-local. No allocation, GPU initialization or patch on import.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rn(v):
    # Materialize each eager BF16 storage boundary. Compile without FP fusion.
    return v.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _linear(Branch, Param, Add, Out, MOD: tl.constexpr, BLOCK: tl.constexpr):
    # The channel dimension is 1536. Three 512-wide programs per row.
    p = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = p * BLOCK + lane
    col = (p % (1536 // BLOCK)) * BLOCK + lane
    val = tl.load(Branch + idx).to(tl.float32)
    param = tl.load(Param + col).to(tl.float32)
    if MOD:
        coeff = _rn(param + 1.0)
        bias = tl.load(Add + col).to(tl.float32)
    else:
        coeff = param
        bias = tl.load(Add + idx).to(tl.float32)
    prod = _rn(val * coeff)
    result = (prod + bias).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Out + idx, result)


@triton.jit
def _ct_gate(Branch, Gate, X, Out, N, XS, OS, BT: tl.constexpr, BC: tl.constexpr):
    # X and Out are channel-major (including views into a longer sequence).
    # Branch is token-major. Transpose the tile, not the full activation.
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    active = t < N
    val = tl.load(
        Branch + t[:, None] * 1536 + c[None, :], mask=active[:, None], other=0.0
    ).to(tl.float32)
    scale = tl.load(Gate + c).to(tl.float32)
    prod = (val * scale[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne")
    x = tl.load(X + c[:, None] * XS + t[None, :], mask=active[None, :], other=0.0).to(
        tl.float32
    )
    y = (x + tl.trans(prod).to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Out + c[:, None] * OS + t[None, :], y, mask=active[None, :])


def _row(x):
    return (
        x.ndim == 3
        and x.shape[0] == 1
        and x.shape[2] == 1536
        and x.shape[1] > 0
        and x.numel() < 2**31
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


def _param(x, ref):
    return (
        x.shape == (1, 1, 1536)
        and x.dtype == torch.bfloat16
        and x.device == ref.device
        and x.is_contiguous()
    )


def _mod(branch, shift, scale):
    if not (_row(branch) and _param(shift, branch) and _param(scale, branch)):
        return branch.mul_(1 + scale).add_(shift)
    _linear[(branch.numel() // 512,)](
        branch, scale, shift, branch, True, 512, num_warps=4, enable_fp_fusion=False
    )
    return branch


def _gate(x, branch, gate, inplace):
    ok = (
        _row(branch)
        and _param(gate, branch)
        and x.shape == branch.shape
        and x.dtype == branch.dtype
        and x.device == branch.device
    )
    trans = ok and x.stride(1) == 1 and x.shape[1] <= x.stride(2) < 2**31 // 1536
    if not ok or not (x.is_contiguous() or trans):
        return x.add_(branch.mul_(gate)) if inplace else x + branch.mul_(gate)
    out = (
        x
        if inplace
        else torch.empty_like(
            x,
            memory_format=(
                torch.contiguous_format if x.is_contiguous() else torch.preserve_format
            ),
        )
    )
    if x.is_contiguous():
        _linear[(branch.numel() // 512,)](
            branch, gate, x, out, False, 512, num_warps=4, enable_fp_fusion=False
        )
    else:
        _ct_gate[(triton.cdiv(x.shape[1], 32), 48)](
            branch,
            gate,
            x,
            out,
            x.shape[1],
            x.stride(2),
            out.stride(2),
            32,
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def block(self, x, context, time_modulation, runtime, context_mask=None):
    # Keep the original normalization, attention, cross-attention, projections,
    # FFN and FFN splitting. Only the pointwise operations change.
    a, b, g, u, v, h = (self.modulation.to(time_modulation) + time_modulation).chunk(
        6, dim=1
    )
    att_out, kv = self.self_attn.forward_stream(_mod(self.norm1(x), a, b), runtime)
    x = _gate(x, att_out, g, False)
    del att_out
    x.add_(self.cross_attn(self.norm3(x), context, context_mask))
    for s in x.split(16384, dim=1):
        _gate(s, self.ffn(_mod(self.norm2(s), u, v)), h, True)
    return x, kv


def install():
    from models.blocks import DiTBlock

    previous = DiTBlock.forward_stream
    DiTBlock.forward_stream = block
    return previous
