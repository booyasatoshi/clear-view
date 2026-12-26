# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: reuse wavelet coefficients and materialize a contiguous residual once.
"""Minimize repeated layout and constant uploads without changing any math."""
from models.dit import FlashVSRDiT
from inference.postprocessing import color_correction as cc

orig_patch = FlashVSRDiT.patchify
weights = {}


def patch(self, x):
    # Pay the token-major layout cost once for the residual, before 30 layers.
    t, shape = orig_patch(self, x)
    return t.contiguous(), shape


def blur(value, radius):
    channels = value.shape[1]
    key = value.device, value.dtype, channels
    if key not in weights:
        weights[key] = (
            value.new_tensor(cc._GAUSSIAN_3X3)
            .view(1, 1, 3, 3)
            .expand(channels, 1, 3, 3)
        )
    padded = cc.F.pad(value, (radius,) * 4, mode="replicate")
    return cc.F.conv2d(
        padded, weights[key], stride=1, padding=0, dilation=radius, groups=channels
    )


def install():
    FlashVSRDiT.patchify = patch
    cc._wavelet_blur = blur
