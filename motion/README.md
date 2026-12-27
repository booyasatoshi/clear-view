# Full-resolution interpolation helper

This worker converts completed 3840 × 2160 frames from 24000/1001 to
60000/1001 fps. The scheduler owns the source checks, decoding, GPU reservations,
HEVC encoding, checkpoint receipts and final mux. This executable performs only
the RIFE step and streams raw frames through pipes.

## Build on Linux

Use an extracted, verified [Video2X 6.4.0 release](https://github.com/k4yt3x/video2x/releases/tag/6.4.0)
with its matching headers, shared objects and RIFE 4.26 weights. Install a
C++17 compiler, Python 3 and the NVIDIA driver with Vulkan support. No external
Python packages are required for device enumeration. From the project root run

```bash
export VIDEO2X_USR=/absolute/path/to/squashfs-root/usr
export RIFEMODEL="$VIDEO2X_USR/share/video2x/models/rife/rife-v4.26"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
./motion/build.sh
python3 -B motion/test_motion.py -v
python3 -B motion/devices.py
```

The executable's runtime search path points at the selected release's
`usr/lib`. Rebuild if moving the extracted release. The CPU-only tests check
arbitrary checkpoint boundaries, cuts, sample conversion and device selection
using simulated device IDs. The final command asks the Vulkan loader for the
actual physical device list. Use the same ICD environment for enumeration
and inference. Match the intended NVIDIA device by UUID with
`nvidia-smi --query-gpu=uuid,name --format=csv` and use its **Vulkan** index.
CUDA device filtering has no effect on this index. Multiple identical model
names are common.

The helper links the RIFE library supplied by Video2X. Its 6.4.0 header
provides no public backend query. The build uses the compiler's
`-fno-access-control` option in this helper alone to read the library's
`vkdev` pointer and reject CPU fallback before loading weights. Use a matching
header and binary. No external weights, shared objects or compiled binaries
are distributed in this directory. Review the upstream licenses before
redistributing binaries.

## Stream contract

```text
motion/rife59 START END VULKAN_INDEX CUTS_FILE [rgb24|rgb48le]
```

All indices are decimal and zero based. For a source interval [START, END),
feed the contiguous source frames START through END **inclusive** on stdin.
END is the real first frame of the following interval. Repeat the final frame
only at the end of the entire source. At a checkpoint boundary inside a shot,
wait for the following verified frame before dispatching the interval.

All frames are tightly packed, interleaved, full-range RGB. Input and output
use the same format. The default is rgb24. In rgb48le mode, source samples
that land exactly on the output timeline pass through unchanged. RIFE
receives rounded 8-bit input. Synthesized 8-bit values are expanded to the
full 16-bit range with multiplication by 257. Generated frames do not have
16-bit network precision.

On the shared 120000/1001 Hz clock, each source interval spans five ticks and
each output interval spans two. A checkpoint emits output indices from
`ceil(5*START/2)` up to but excluding `ceil(5*END/2)`. This preserves the
alternating RIFE fractions 0, 0.4, 0.8, 0.2, 0.6 across odd boundaries and
avoids cumulative timing drift. Intervals ending at a cut hold the outgoing
frame until the new shot starts. Supply a UTF-8 text file containing one
integer source index per line, marking the **first frame of the new shot**.
An empty file is valid. A conservative second check protects against large
unmarked scene differences. It samples RGB points across the image and
requires both a mean channel change of at least 40/255 and a color histogram
distance of at least 0.5. This heuristic can miss subtle cuts or trigger on
a strong flash. Explicit cut indices always take precedence.

Only the frame stream goes to stdout. Drain stderr continuously. After each
source interval the helper writes a line beginning with `progress ` followed
by JSON. Ignore unrelated library diagnostics. `through_frame` is the
absolute exclusive source index. `output_frames`, `generated`, `cuts`,
`inference_s` and `elapsed_s` are cumulative for this invocation. Check
all pipeline exit codes and the encoded file's actual frame count before
recording a completed checkpoint.
