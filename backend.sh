#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
if [[ $# -ne 1 || $1 != production || ${CLEAR_VIEW_JOB:-} != /* ]]; then
    echo "Usage: CLEAR_VIEW_JOB=/path/to/job bash backend.sh production" >&2
    exit 2
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONOPTIMIZE
profile=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["profile"])' "$CLEAR_VIEW_JOB/job.json")
case "$profile" in
    demo)
        exec /usr/bin/python3 -B -u "$repo/demo.py" production
        ;;
    flashvsr)
        py=${CLEAR_VIEW_PYTHON:-"$repo/.venv/bin/python"}
        export CLEAR_VIEW_UPSTREAM=${CLEAR_VIEW_UPSTREAM:-"$repo/vendor/FlashVSR"}
        if [[ $CLEAR_VIEW_UPSTREAM != /* || ! -f $CLEAR_VIEW_UPSTREAM/inference/pipeline.py ]]; then
            echo "Set CLEAR_VIEW_UPSTREAM to the absolute path of the FlashVSR_Plus checkout" >&2
            exit 2
        fi
        if [[ ! -x $py || ! -f $repo/input/librgb_window.so ]]; then
            echo "Install the GPU environment and run bash input/build.sh before rendering" >&2
            exit 2
        fi
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
        exec "$py" -B -u "$repo/gpu/backend.py" production
        ;;
    *)
        echo "Unknown backend profile" >&2
        exit 2
        ;;
esac
