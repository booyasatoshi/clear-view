# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: fuse rotary projection and use a fixed SM86 attention schedule.
"""Specialize attention for the SM86 graph."""
import torch, paired
from resident import att, mask_for
from pointwise import fused_block, rope

# Strip width, query block rows, pipeline stages by spatial neighborhood.
config = {3: (3, 128, 2), 11: (3, 128, 2)}


def unpack(q):
    return (
        q.view(1, 12, 2, 17, 30, 2, 8, 8, 128)
        .permute(0, 2, 5, 3, 6, 4, 7, 1, 8)
        .reshape(1, 130560, 1536)
    )


def dispatch(local, q, k, v, mask):
    strip, m, stages = config[local]
    if not strip:
        return att.stream_block_sparse_attention(
            q, k, v, mask, ensure_nonempty=False, block_m=128
        )
    return paired.stream_block_sparse_attention(
        q, k, v, mask, ensure_nonempty=False, block_m=m, num_stages=stages, strip=strip
    )


def install():
    assert torch.cuda.get_device_capability(0) == (8, 6)
    att.BlockSparseSelfAttention._forward_stream_impl = forward
    fused_block.install()
    import exact_layout

    exact_layout.install()
    print(
        "SM86 fused BF16 modulation, residual, RMS+RoPE partition, direct unpack, attention scheduling",
        config,
        flush=True,
    )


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

    q = rope.proj(self.norm_q, self.q(x), shape, rt.temporal_offset)
    k = rope.proj(self.norm_k, self.k(x), shape, rt.temporal_offset)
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
        qh.copy_(dispatch(local, qh, kh, vh, mask))
        if rt.stream_write_cache:
            buf[0][:, sl, :used].copy_(kh[:, :, -used:])
            buf[1][:, sl, :used].copy_(vh[:, :, -used:])
        del qh, kh, vh
    del k, v
    output = unpack(q)
    return self.o(output), (
        tuple(z[:, :, :used] for z in buf) if rt.stream_write_cache else None
    )
