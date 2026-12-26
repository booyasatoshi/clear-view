# SPDX-License-Identifier: Apache-2.0
# Based on OpenImagingLab/FlashVSR_Plus, b515ffc6dba57fdc9ad84c66cadd87d05f27590a.
# Clear View changes: configure a single resident CUDA graph for the Turbo checkpoint.
"""Load the resident Turbo inference graph only after worker preflight."""

import time
import torch, os
from pathlib import Path

from inference.pipeline import (
    build_inference_pipeline,
    InferenceRequest,
    set_inference_seed,
)
from inference.presets import model_paths_for_mode, stream_config_for_mode
from inference.preprocessing.input import _frames_to_tensor
from inference.streaming import StreamState
from inference.postprocessing import WaveletColorCorrector
import resident

# These imports form the small API used by the session worker.
__all__ = [
    "model",
    "b",
    "r",
    "dev",
    "dt",
    "cfg",
    "resident",
    "StreamState",
    "set_inference_seed",
    "WaveletColorCorrector",
    "InferenceRequest",
    "stamp",
    "_frames_to_tensor",
]

torch.cuda.set_device(0)
cfg = stream_config_for_mode(
    "turbo",
    device="cuda:0",
    decode_every=28,
    attn_kernel="triton_block_sparse",
    color_correction=True,
    color_correction_chunk_size=1,
    temporal_compression=4,
    tiny_decoder_mode="serial",
    cache_offload_mode="never",
)
resident.install()
model = build_inference_pipeline(
    cfg, model_paths_for_mode(Path(os.environ["CLEAR_VIEW_UPSTREAM"]), "turbo")
)
dev = torch.device("cuda:0")
r = model.runner
b = model.bundle
dt = r._execution_dtype()
assert dt == torch.bfloat16

if any(
    p.device != dev for component in (b.denoiser, b.decoder.module) for p in component.parameters()
):
    raise RuntimeError("Model weights must be resident on the selected GPU")


def stamp():
    torch.cuda.synchronize()
    return time.monotonic()
