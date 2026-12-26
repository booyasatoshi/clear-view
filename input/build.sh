#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Compile to a new inode so readers of the previous library stay valid.
output="$(mktemp ./librgb_window.XXXXXXXX.so)"
trap 'rm -f -- "$output"' EXIT
rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C panic=abort \
    rgb_window.rs -o "$output"
mv -f -- "$output" librgb_window.so
