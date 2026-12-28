# Interpolate a second 4K master

The optional Linux sidecar reads Clear View checkpoints as the upscaler publishes them. It can start with a backlog or wait for the first finished segment. It never controls the source worker, opens its checkpoints for writing, or decides which other applications may use a GPU.

## Prerequisites and setup

Use Python 3.11 or later, FFmpeg and ffprobe with libx265 Main 10 support, NVIDIA Vulkan, and a separate GPU for interpolation. Build the [RIFE helper](../motion/README.md) and follow its device discovery steps. Use the same driver configuration when running the worker. Keep the Video2X installation in place. The worker uses the exact device UUIDs listed in the configuration and checks the Vulkan mapping each time a helper starts. It does not fall back to CPU inference. FFmpeg uses CPU decoding and HEVC encoding.

Select a Clear View FlashVSR+ job with 3840 × 2160 progressive BT.709 HEVC Main 10 segments at 24000/1001 fps. The timeline must start at zero. The default job directory is `~/.local/state/clear-view/jobs/<id>/`. Wait for the initial scan and locate these files.

- `output/Part-1/source.json` identifies the render. Copy its `frames` and `sha256` fields into `frames` and `source_sha256` below. Use the surrounding directory for `checkpoints`. The engine writes numbered MP4 files, verification receipts and eventually `finished.json` there.
- `cuts.txt` in the job directory contains the original detector's timestamps in seconds. Use that exact file for `cuts`.

Save the example as `$HOME/.config/clear-view/motion.json` outside the checkout. Replace the placeholders with real values. JSON paths must be absolute. The worker does not expand environment variables or `~`. The `state` value must match the private directory you set for the dashboard. Keep it separate from the main state and media directories.

For two episodes, add a second object to `parts` using the second job's own directory, frame count, digest and cut list. Each dashboard job has its own `output/Part-1` directory. The order of the entries determines the part numbers on the interpolation panel. Give each part a unique new MKV path in an existing folder and keep the original output paths reserved. In `gpus`, use the full UUIDs of the interpolation cards only. The scheduler maps them to Vulkan indices.

```json
{
  "state": "/data/private/motion",
  "model": "/opt/video2x/usr/share/video2x/models/rife/rife-v4.26",
  "reserve_gib": 30,
  "gpus": ["GPU-REPLACE-WITH-FIRST-UUID", "GPU-REPLACE-WITH-SECOND-UUID"],
  "parts": [
    {
      "checkpoints": "/data/jobs/example/output/Part-1",
      "frames": 14400,
      "source_sha256": "REPLACE-WITH-64-HEX-DIGITS",
      "cuts": "/data/jobs/example/cuts.txt",
      "destination": "/data/video/example-2160p-59.94fps.mkv"
    }
  ]
}
```

Before starting the [dashboard](../README.md#start-interpolation), set its environment variable and create the directory. This example uses `/data/private/motion`. If you followed the README, substitute the absolute path to `$HOME/.local/state/clear-view-motion` here and in the JSON. Both processes must run under the same account. Use a directory owned by that account with mode `0700` and no symlinks in the path.

```sh
export CLEAR_VIEW_MOTION_STATE=/data/private/motion
mkdir -p -m 700 "$CLEAR_VIEW_MOTION_STATE"
```

In another terminal, start the worker from the repository root with the NVIDIA ICD variables set as in the helper guide. Use a service manager if the job must survive logout.

```sh
umask 077
nice -n 12 python3 -B motion_worker.py "$HOME/.config/clear-view/motion.json"
```

Open [the interpolation panel](../README.md#reading-the-interpolation-dashboard) at `/#motion`. Its independent pause and resume control uses the existing dashboard authorization mechanism. An empty file named `pause` in the state directory requests a pause, and removing it resumes work. Workers finish in-flight segments before releasing GPU resources. The controller continues to run while paused. If the operating system stops the worker mid-segment, the next startup recomputes only uncommitted work and verifies existing receipts.

Choose [Output files](../README.md#output-files) in the panel or open `/#outputs`. The dialog pairs each original-rate 4K movie with its 59.94 fps destination. Wait for **Ready** before copying a movie from the workstation. Remote viewers need the dashboard code to see full paths.

## Timing, quality and verification

A source interval beginning at frame i owns output frame numbers from ceil(5i/2) up to but excluding ceil(5(i+1)/2). Fractional positions repeat 0, 0.4, 0.8, 0.2, 0.6 across each pair of input intervals. The scheduler gives each GPU a distinct range of at most 120 source frames. The last interval in each checkpoint waits for the next verified source frame, even at odd boundaries. At the end of the episode it holds the last frame. At detected cuts it holds the outgoing image until the first output timestamp of the next shot. Detection can miss cuts and overreact to flashes. Fast occlusions and fine texture can still produce interpolation artifacts.

High-precision RGB pipes preserve aligned frames through the interpolation stage. RIFE itself consumes and generates 8-bit RGB. Predictions are expanded into the 16-bit pipeline before conversion to 10-bit YUV. The 59.94 fps version is a new, lossy x265 fast CRF 14 encode. The original 23.976 fps master remains untouched.

Each checkpoint undergoes a full decode and frame-by-frame timestamp check. An atomic directory rename publishes its receipt and video together. Queue progress counts verified frames even when the GPUs finish out of order. Estimates use measured source intervals per second and outstanding 4K frames. Allow additional time for assembly and verification. The output writer waits for the original `finished.json` receipt to copy all non-video streams. It checks video packet hashes and presentation timestamps, metadata, chapters, track order, dispositions and non-video packet hashes against the originals before publishing without replacing any file.

Keep space for both sets of checkpoints, both complete masters and muxing overhead. The worker reserves space for pending source work. Low space delays new work. Changes to model, helper, source identity or cuts require a separate state directory and fresh output names. Review the worker log if the dashboard reports an error. A forced shutdown can leave private `.work-*` or `.clear-view-motion-*` staging directories. They are never counted as verified output.
