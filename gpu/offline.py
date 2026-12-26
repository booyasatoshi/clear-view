# SPDX-License-Identifier: Apache-2.0
"""Compile the production SM86 Triton kernels without initializing CUDA."""
import os
from pathlib import Path
import sys

import torch
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import AttrsDescriptor
import check_weights

root = Path(os.environ.get("CLEAR_VIEW_UPSTREAM") or check_weights.DEFAULT)
sys.path[1:1] = [str(root), str(root / "operators/flashvsr_attn")]
import paired
import stream86
from pointwise import fused_block, rope

TARGET = GPUTarget("cuda", 86, 32)


def check_pointwise(fn, signature, constants):
    src = ASTSource(fn, signature=dict(enumerate(signature)), constants=constants)
    compiled = triton.compile(
        src, target=TARGET, options=dict(enable_fp_fusion=False, num_warps=4)
    )
    asm = compiled.asm["ptx"]
    assert "fma." not in asm
    if fn != rope._square:
        assert "cvt.rn.bf16" in asm
    if fn == rope._fused:
        assert "mul.rn.f64" in asm


def check_attention():
    fn = paired._stream_block_sparse_fwd
    sig = ["*bf16"] * 3 + ["*i32"] * 2 + ["*bf16"] + ["i32"] * 20 + ["fp32"]
    for strip, m, stages in set(stream86.config.values()):
        constants = {9: 1, 13: 1, 17: 1, 21: 1, 27: 128, 28: m, 29: 128, 30: strip}
        src = ASTSource(
            fn,
            signature=dict(zip(fn.arg_names, sig)),
            constants={fn.arg_names[i]: v for i, v in constants.items()},
            attrs=AttrsDescriptor(
                divisible_by_16=(
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                    8,
                    10,
                    11,
                    12,
                    14,
                    15,
                    16,
                    18,
                    19,
                    20,
                ),
                equal_to_1=(9, 13, 17, 21),
            ),
        )
        compiled = triton.compile(
            src, target=TARGET, options=dict(num_warps=m // 16, num_stages=stages)
        )
        assert compiled.metadata.shared <= 101376 and "mma.sync" in compiled.asm["ptx"]
        indices = [
            p % 2 * 510
            + (p // 2 // strip % 17) * 30
            + p // 2 // (17 * strip) * strip
            + p // 2 % strip
            for p in range(1020)
        ]
        assert sorted(indices) == list(range(1020))


def check():
    assert not torch.cuda.is_initialized()
    for m in (True, False):
        check_pointwise(fused_block._linear, ["*bf16"] * 4, {4: m, 5: 512})
    check_pointwise(fused_block._ct_gate, ["*bf16"] * 4 + ["i32"] * 3, {7: 32, 8: 32})
    check_pointwise(rope._square, ["*bf16", "*fp32"], {})
    check_pointwise(
        rope._fused, ["*bf16", "*fp32", "*bf16", "*fp64", "*fp64", "*bf16"], {}
    )
    ids = torch.arange(130560)
    f = ids // 32640
    h = ids // 240 % 136
    w = ids % 240
    ptr = ((f // 2) * 510 + (h // 8) * 30 + w // 8) * 128 + (
        (f % 2) * 64 + (h % 8) * 8 + w % 8
    )
    ref = (
        ids.reshape(2, 2, 17, 8, 30, 8).permute(0, 2, 4, 1, 3, 5).contiguous().flatten()
    )
    assert torch.equal(ref[ptr], ids)
    check_attention()
    assert not torch.cuda.is_initialized()
    print("SM86 kernels compiled and token layouts checked without initializing CUDA.")


if __name__ == "__main__":
    check()
