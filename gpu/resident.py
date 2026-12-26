# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: reserve KV storage and reuse validated attention layouts at fixed geometry.
"""Specialized for the unmodified Turbo TC4 2176x3840 graph. Batch=1, 12 heads."""
import torch, triton, triton.language as tl
import models.attention as att
from models.embeddings import rope_angles_3d
import flashvsr_attn.triton_kernel as tk
from functools import lru_cache


@triton.jit
def _rot(X, A, B, Y, BLOCK: tl.constexpr):
    # 12x128 channels, adjacent pairs. Same separate fp64 products as PyTorch.
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = (j // 768) * 64 + j % 64
    a = tl.load(X + 2 * j).to(tl.float64)
    b = tl.load(X + 2 * j + 1).to(tl.float64)
    c = tl.load(A + off)
    s = tl.load(B + off)
    tl.store(Y + 2 * j, (a * c - b * s).to(tl.float32).to(tl.bfloat16))
    tl.store(Y + 2 * j + 1, (b * c + a * s).to(tl.float32).to(tl.bfloat16))


@lru_cache(1)
def tables(shape, offset):
    angles = rope_angles_3d(
        shape, 128, torch.device("cuda:0"), temporal_offset=offset
    ).double()
    return angles.cos(), angles.sin()


def rotate(x, shape, offset):
    assert x.shape[-1] == 1536 and x.dtype == torch.bfloat16 and x.is_contiguous()
    c, s = tables(shape, offset)
    assert x.numel() % 512 == 0
    _rot[(x.numel() // 512,)](x, c, s, x, BLOCK=256, enable_fp_fusion=False)
    return x


def check_rotation():
    for t in (0, 4, 24):
        x = torch.randn(1, 4096, 1536, device="cuda", dtype=torch.bfloat16)
        shape = (4, 32, 32)
        ref = att.apply_rope_3d(
            x.view(1, -1, 12, 128).transpose(1, 2), shape, temporal_offset=t
        )
        y = rotate(x, shape, t).view(1, -1, 12, 128).transpose(1, 2)
        assert torch.equal(y, ref), ((y != ref).sum(), (y - ref).abs().max())
    tables.cache_clear()
    print("validated rotary transform")


oldnorm = att.RMSNorm.forward


def norm(self, x):
    if x.shape[1] <= 16384:
        return oldnorm(self, x)
    # These projections are fresh tensors, never used by a residual.
    for chunk in x.split(16384, dim=1):
        chunk.copy_(oldnorm(self, chunk))
    return x


masks = {}
rawpack = tk.block_mask_to_packed
packed = {}


def pack(mask, *, ensure_nonempty):
    assert not ensure_nonempty
    if mask not in packed:
        packed[mask] = rawpack(mask, ensure_nonempty=False)
    return packed[mask]


def mask_for(q, k, local, keep, rt):
    key = (q.shape[1], k.shape[2], local, keep)
    if key not in masks:
        args = dict(
            temporal_windows=2,
            spatial_grid=(17, 30),
            topk=rt.stream_topk,
            cache_temporal_groups=keep,
            temporal_block_size=rt.stream_block_size,
            local_range=local,
        )
        # At this geometry even the candidate count before clipping the edge
        # windows is smaller than topk, so the selected mask is independent of Q/K.
        assert k.shape[2] % 510 == 0 and local in (3, 11) and rt.stream_block_size == 2
        assert (
            1020 * (k.shape[2] // 510) * local**2 <= rt.stream_topk < 1020 * k.shape[2]
        )
        candidate = att.build_stream_sparse_layout(q, k, is_sparse=False, **args)
        actual = att.build_stream_sparse_layout(q, k, is_sparse=True, **args)
        assert torch.equal(candidate.block_mask, actual.block_mask) and torch.equal(
            candidate.cache_indices, actual.cache_indices
        )
        masks[key] = candidate.block_mask
        print("validated exact attention mask", key)
    return masks[key]


def forward(self, x, runtime, *, use_cache, cache_temporal_windows=None):
    rt = runtime
    shape = rt.token_shape
    assert shape == (4, 136, 240) and use_cache and x.shape == (1, 130560, 1536)
    keep = (
        rt.stream_cache_blocks
        if cache_temporal_windows is None
        else cache_temporal_windows
    )
    local = self._stream_local_range()

    def proj(y):
        return att.partition_heads(self._heads(y), shape, (2, 8, 8))[0]

    q = proj(rotate(self.norm_q(self.q(x)), shape, rt.temporal_offset))
    k = proj(rotate(self.norm_k(self.k(x)), shape, rt.temporal_offset))
    v = proj(self.v(x))
    old = rt.stream_cache
    size = 510 * keep
    buf = self._kv
    used = min(size, k.shape[2] + (old[0].shape[2] if old else 0))
    # Heads are independent. Operate on small groups, reuse the Q workspace
    # for results and replace the old cache only after reading it.
    for i in range(0, 12, 3):
        sl = slice(i, i + 3)
        qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
        if old:
            kh = torch.cat([old[0][:, sl], kh], 2)
            vh = torch.cat([old[1][:, sl], vh], 2)
        mask = mask_for(qh, kh, local, keep, rt)
        qh.copy_(
            att.stream_block_sparse_attention(
                qh, kh, vh, mask, ensure_nonempty=False, block_m=128
            )
        )
        if rt.stream_write_cache:
            buf[0][:, sl, :used].copy_(kh[:, :, -used:])
            buf[1][:, sl, :used].copy_(vh[:, :, -used:])
        del qh, kh, vh
    del k, v
    output = att.reverse_heads(q, shape, (2, 8, 8), shape)
    output = output.transpose(1, 2).reshape(1, 130560, 1536)
    return self.o(output), (
        tuple(z[:, :, :used] for z in buf) if rt.stream_write_cache else None
    )


def install():
    check_rotation()
    att.RMSNorm.forward = norm
    att.BlockSparseSelfAttention._forward_stream_impl = forward
    tk.block_mask_to_packed = pack


def reserve(model):
    global storage
    storage = torch.empty(
        (2, 40 * 12 * 510, 128, 128), device="cuda:0", dtype=torch.bfloat16
    )
    pos = 0
    for b in model.bundle.denoiser.blocks:
        a = b.self_attn
        keep = 1 if isinstance(a, att.SlidingLocalSelfAttention) else 3
        end = pos + 12 * 510 * keep
        a._kv = tuple(z[pos:end].view(1, 12, 510 * keep, 128, 128) for z in storage)
        pos = end
    assert pos == storage.shape[1]
    print("all KV reserved on GPU", storage.numel() * 2 / 2**30)


def release(model):
    global storage
    for b in model.bundle.denoiser.blocks:
        del b.self_attn._kv
    storage = None
    tables.cache_clear()
    torch.cuda.empty_cache()


def block(self, x, context, time_modulation, runtime, context_mask=None):
    # out-of-place residual for attention, then update the fresh residual in place
    a, b, g, u, v, h = (self.modulation.to(time_modulation) + time_modulation).chunk(
        6, dim=1
    )
    att_out, kv = self.self_attn.forward_stream(
        self.norm1(x).mul_(1 + b).add_(a), runtime
    )
    x = x + att_out.mul_(g)
    del att_out
    x.add_(self.cross_attn(self.norm3(x), context, context_mask))
    for s in x.split(16384, dim=1):
        s.add_(self.ffn(self.norm2(s).mul_(1 + v).add_(u)).mul_(h))
    return x, kv
