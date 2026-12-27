#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$(realpath -e -- "${VIDEO2X_USR:?set VIDEO2X_USR to the extracted Video2X usr directory}")"
test -r "$root/include/rife.h"
test -r "$root/lib/librife-ncnn-vulkan.so"
binary="$(mktemp ./.build.XXXXXXXX)"
trap 'rm -f -- "$binary"' EXIT
# RIFE has no public device getter. Read vkdev to reject CPU fallback
# before loading any weights. Compile only this translation unit with
# access checking disabled, using the header from the matching release.
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -fno-access-control \
    -isystem "$root/include" -isystem "$root/include/ncnn" rife59.cpp \
    -L"$root/lib" -Wl,-rpath,"$root/lib" -lrife-ncnn-vulkan -o "$binary"
chmod 755 "$binary"
mv -f -- "$binary" rife59
