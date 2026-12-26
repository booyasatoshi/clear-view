# SPDX-License-Identifier: Apache-2.0
"""Verify all FlashVSR+ Turbo model artifacts before any checkpoint deserialization."""

import hashlib
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "vendor" / "FlashVSR"
SHA256 = {
    "ckpts/TCDecoder.ckpt": "e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161",
    "ckpts/turbo/dit.safetensors": "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b",
    "ckpts/turbo/lq_proj_in.safetensors": "e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496",
    "prompt_tensor/posi_prompt.pth": "4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef",
}


def verify():
    root = Path(os.environ.get("CLEAR_VIEW_UPSTREAM") or DEFAULT)
    if not root.is_absolute():
        raise ValueError("CLEAR_VIEW_UPSTREAM must be absolute")
    for relative, expected in SHA256.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing model artifact {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Model SHA256 mismatch for {relative}")
    return root.resolve(strict=True)


if __name__ == "__main__":
    verify()
    print("Verified the four FlashVSR+ Turbo model artifacts.")
