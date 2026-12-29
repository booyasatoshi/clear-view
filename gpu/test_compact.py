# SPDX-License-Identifier: Apache-2.0
"""Run with CUDA_VISIBLE_DEVICES="" python -B gpu/test_compact.py.

Uses the FlashVSR+ Python environment, its source tree and the built Rust
input helper. No model, device, media or running job is needed.
"""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA devices first"
)
class InputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global compact, wavelet, np, torch
        import compact
        import wavelet
        import numpy as np
        import torch

        root = Path(__file__).resolve().parents[1]
        upstream = Path(
            os.environ.get("CLEAR_VIEW_UPSTREAM") or root / "vendor/FlashVSR"
        )
        cls.enterClassContext(
            patch.object(
                sys,
                "path",
                [
                    str(root / "input"),
                    str(upstream),
                    str(upstream / "operators/flashvsr_attn"),
                    *sys.path,
                ],
            )
        )

    def test_input_kernel(self):
        from inference.preprocessing.input import _frames_to_tensor

        # Execute the indexing and masking from the Triton kernel with CPU
        # arrays. Compare the actual FP32 and BF16 bit patterns, including
        # padded temporal windows and windows spanning two input batches.
        class Pointer:
            def __init__(self, values, offset=0):
                self.values, self.offset = values, offset

            def __add__(self, offset):
                return Pointer(self.values, self.offset + offset)

        class Array(np.ndarray):
            def to(self, kind):
                return self.astype(kind)

        def load(ptr, mask=None, other=None):
            if mask is None:
                return ptr.values[ptr.offset]
            result = np.full(len(mask), other, dtype=ptr.values.dtype).view(Array)
            result[mask] = ptr.values[ptr.offset[mask]]
            return result

        def store(ptr, value, mask):
            ptr.values[ptr.offset[mask]] = value[mask]

        ids = [0, 0]
        operations = SimpleNamespace(
            arange=np.arange,
            int32=np.int32,
            load=load,
            store=store,
            program_id=ids.__getitem__,
        )
        base, candidate = compact._fixtures(_frames_to_tensor)
        tables = compact._lut_cpu()
        count = values = 0
        with patch.object(compact, "tl", operations):
            for ref, window, dtype in compact._checks(
                base, candidate, tables, pin=False
            ):
                expected = ref.to(dtype=dtype, copy=True)
                bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                _, _, n, h, w = window.shape
                size = h * w if window.layout == 0 else 3 * h * w
                strides = compact._strides(window.layout, n, h, w)
                self.assertEqual(expected.stride(), strides)
                table = Pointer(tables[dtype].view(bits).numpy())
                dst = torch.zeros(expected.numel(), dtype=bits, device="cpu")
                for j in range(n):
                    src = Pointer(window.data[j].numpy().reshape(-1))
                    out = Pointer(dst.numpy(), j * strides[2])
                    for ids[0] in range((size + 1023) // 1024):
                        for ids[1] in range(3 if window.layout == 0 else 1):
                            compact._unpack_frame.fn(
                                src, table, out, n, h * w, window.layout, 1024
                            )
                self.assertTrue(
                    torch.equal(
                        dst.as_strided(window.shape, strides), expected.view(bits)
                    )
                )
                count += 1
                values += expected.numel()
        self.assertEqual((count, values), (28, 175104))

    def test_failed_input_preflight_keeps_reader_and_windows_together(self):
        reader, windows = object(), object()
        gpu = SimpleNamespace(
            dev=torch.device("cuda:0"),
            dt=torch.bfloat16,
            _frames_to_tensor=reader,
            Windows=windows,
        )
        with (
            patch.object(compact, "_lut_cpu", return_value={}),
            patch.object(
                compact, "_preflight", side_effect=compact._InputMismatch("stride")
            ),
        ):
            self.assertFalse(compact.install(gpu)["passed"])
        self.assertIs(gpu._frames_to_tensor, reader)
        self.assertIs(gpu.Windows, windows)

    def test_wavelet_fallback(self):
        original = SimpleNamespace(blur=lambda value, radius: (value, radius))
        original.cc = SimpleNamespace(_wavelet_blur=original.blur)
        value = torch.zeros((1, 3, 8, 8))
        with (
            patch.dict(sys.modules, {"exact_layout": original}),
            patch.object(wavelet, "preflight", return_value={"passed": False}),
            patch.object(wavelet, "CALLS", {"legacy": 0}),
        ):
            self.assertFalse(wavelet.install(object())["passed"])
            self.assertIs(original.cc._wavelet_blur, original.blur)
            self.assertIs(wavelet._dispatch(value, 1)[0], value)
            self.assertEqual(wavelet.stats()["legacy"], 1)


if __name__ == "__main__":
    unittest.main()
