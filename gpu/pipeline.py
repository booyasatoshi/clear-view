# SPDX-License-Identifier: Apache-2.0
"""Qualify the 3090 path once per worker before accepting any frames."""

import os


def install(gpu):
    cuda = gpu.torch.cuda
    if os.environ.get("CLEAR_VIEW_RTX3090", "1") == "0":
        return {"enabled": False, "reason": "disabled"}
    if cuda.get_device_capability(0) != (8, 6) or not cuda.get_device_name(0).endswith(
        "RTX 3090"
    ):
        return {"enabled": False, "reason": "other device"}

    # These imports compile no kernels on other devices or on the CPU demo.
    # stream86.install() must already have set up the reference blur.
    import compact
    import wavelet

    rgb = compact.install(gpu)
    blur = wavelet.install(gpu)
    cuda.synchronize()
    cuda.empty_cache()
    gpu.optimizations = Counters(compact, wavelet)
    return dict(enabled=True, compact=rgb, wavelet=blur, overlap=True)


class Counters:
    """Snapshot per-worker counters at each render boundary."""

    def __init__(self, rgb, blur):
        self.rgb = rgb
        self.blur = blur

    def read(self):
        pixels = self.rgb.stats()
        calls = self.blur.stats()
        return dict(
            rgb8_h2d_bytes=pixels["rgb8_h2d_bytes"],
            fused_blurs=calls["nchw"] + calls["channels_last"],
            standard_blurs=calls["legacy"],
        )


def next_range(task):
    """A scheduling hint can only describe the immediate in-shot continuation.

    Use the current source and end position implicitly. A hint never grants
    permission to encode or publish anything. Older engines omit it.
    """
    hint = task.get("next")
    if hint is None:
        return None
    if (
        not task["carry"]
        or not isinstance(hint, dict)
        or set(hint) != {"end", "carry"}
        or type(hint["end"]) is not int
        or type(hint["carry"]) is not bool
    ):
        raise ValueError("Invalid continuation hint")
    count = hint["end"] - task["end"]
    if (
        not 1 <= count <= 240
        or hint["end"] > task["total"]
        or (hint["carry"] and (count % 16 or hint["end"] == task["total"]))
    ):
        raise ValueError("Invalid continuation bounds")
    return hint["end"], hint["carry"]
