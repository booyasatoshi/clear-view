# SPDX-License-Identifier: Apache-2.0
"""CPU tests for temporal windows. Build the native input library before running."""
from concurrent.futures import Future
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import torch
import input_fast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
from prefetch import Windows


def source(height, width, count=35):
    data = torch.arange(count * height * width * 3, dtype=torch.float32)
    # Distinct channel values, including one NaN payload, test bit preservation.
    data.view(torch.int32)[-5] = 0x7F801234
    original = data.view(count, height, width, 3).permute(3, 0, 1, 2).unsqueeze(0)
    chunks = []
    for chunk in original.split(16, dim=2):
        ready = Future()
        ready.set_result(chunk)
        chunks.append(ready)
    return SimpleNamespace(ready=chunks, n=count), original


class TestInput(unittest.TestCase):
    def test_crossing_and_padded(self):
        for h, w in ((3, 5), (119, 173)):
            shot, data = source(h, w)
            for i, j in ((0, 1), (4, 17), (13, 30), (14, 34), (32, 44), (35, 39)):
                result = input_fast.get(shot, i, j)
                expected = data[:, :, [min(k, shot.n - 1) for k in range(i, j)]]
                self.assertTrue(
                    torch.equal(result.view(torch.int32), expected.view(torch.int32))
                )
        self.assertFalse(torch.cuda.is_initialized())

    def test_no_reuse_while_view_alive(self):
        with mock.patch.object(input_fast, "_capacity", 3 * 16 * 9 * 17 * 4):
            shot, data = source(9, 17)
            view = input_fast.get(shot, 14, 30)[:, :, 1:]
            other = input_fast.get(shot, 2, 18)
            self.assertTrue(torch.equal(view, data[:, :, 15:30]))
            self.assertTrue(torch.equal(other, data[:, :, 2:18]))

    def test_lookahead(self):
        shot, _ = source(3, 5)
        for continuation, order in (
            (False, [(0, 17), (17, 33), (33, 49), (0, 13), (13, 29), (29, 37)]),
            (True, [(4, 20), (20, 36), (36, 52), (0, 16), (16, 32), (32, 36)]),
        ):
            with Windows(shot, shot.n, continuation) as windows:
                for pair in order:
                    self.assertEqual(windows.get(*pair).shape[2], pair[1] - pair[0])

    def test_invalid(self):
        shot, _ = source(3, 5)
        for pair in ((1, 1), (-1, 5), (5, 1)):
            with self.assertRaises(ValueError):
                input_fast.get(shot, *pair)


if __name__ == "__main__":
    unittest.main()
