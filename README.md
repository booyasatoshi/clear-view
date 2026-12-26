<p align="center">
  <img src="web/logo.png" width="116" height="116" alt="Clear View CV mark, from stepped pixels to a sharp edge">
</p>
<h1 align="center">Clear View</h1>
<p align="center"><strong>Upscale 1080p video to 4K, inspect the result in motion and resume from verified frames.</strong></p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="#install-flashvsr">GPU setup</a> · <a href="#examples">Examples</a> · <a href="#performance">Performance</a> · <a href="#how-the-rust-queue-verifies-and-resumes-a-render">Rust</a> · <a href="#how-the-gpu-worker-processes-a-shot">GPU internals</a></p>

![Clear View dashboard showing an original mountain sunset clip, both frames, throughput and the completed queue](docs/images/dashboard.png)

Clear View runs on your own Linux workstation. Choose a video and a destination in the browser, then watch the first 4K segment while the rest renders. The queue can pause at a verified checkpoint to release GPU memory. The final Matroska file keeps compatible audio, subtitles, attachments and chapters from the source.

The production profile runs [FlashVSR+ Turbo](https://github.com/OpenImagingLab/FlashVSR_Plus) with PyTorch and Triton. Rust schedules work, prepares overlapping input windows and verifies the encoded video. FFmpeg handles decoding, NVENC and final assembly. The interface uses plain HTML, CSS and JavaScript. It requires no Node build or cloud service.

**Project status** — experimental Linux software, tuned for a dedicated RTX 3090. Start with a clip you can inspect. Super-resolution can invent texture, alter lettering and introduce flicker. Keep your original video.

## Quick start

The explicit `demo` profile runs the whole queue on a CPU with Lanczos scaling and 8-bit software HEVC. Use it to verify your installation, storage permissions, playback and controls before downloading model files. The GPU profile never switches to this renderer automatically.

Use Ubuntu 24.04 or a similar Linux x86-64 installation, Python 3.11 or 3.12, FFmpeg 6.1 or newer with FFprobe, libx264 and libx265, Git, a C toolchain, and Rust 1.89 or newer. The scripts expect `/usr/bin/python3`, `/usr/bin/ffmpeg`, `/usr/bin/ffprobe` and `/usr/bin/nice`. On Ubuntu, the system packages are `git build-essential python3 python3-venv python3-dev ffmpeg`. Install a recent stable Rust toolchain using [rustup](https://rustup.rs/). The first Cargo build needs network access.

```bash
git clone https://github.com/booyasatoshi/clear-view.git
cd clear-view
rustc --version
cargo build --locked --release --manifest-path verifier/Cargo.toml
cargo build --locked --release --manifest-path engine/Cargo.toml
python3 -B tests/smoke.py

mkdir -p "$HOME/Videos/ClearView/Input" "$HOME/Videos/ClearView/Output"
cp -n docs/images/demo-input.mp4 "$HOME/Videos/ClearView/Input/Orbit.mp4"
python3 -B clearview.py --profile demo \
  --source-root "$HOME/Videos/ClearView/Input" \
  --output-root "$HOME/Videos/ClearView/Output" \
  --state "$HOME/.local/state/clear-view-demo"
```

Open [127.0.0.1:17860](http://127.0.0.1:17860/). Keep this process running. Open **New upscale**, use **Browse** to select `Orbit.mp4`, then browse to the output folder and select **Use this folder**. Enter `Orbit UHD.mkv` and press **Add to queue**. Watch for **Complete** and open the resulting file in a local player. Stop the idle demo with Ctrl+C before using the same port for the GPU profile.

<img src="docs/images/new-job.png" width="830" alt="New upscale form filled with a source, destination folder and custom MKV filename">

The picker shows folders on the **server**. It never uploads a file from a remote browser. Repeat `--source-root` or `--output-root` for additional existing directories. You can paste an absolute path inside an allowed root. Hidden paths, links, traversal, conflicting filenames and duplicate output reservations are rejected. Each job has its own checkpoint directory. An existing video is never overwritten.

## Examples

| Clip | Format | What to look for |
| --- | --- | --- |
| [Orbit · source](docs/images/demo-input.mp4) | 1920 × 1080 H.264, 24 fps, 120 frames | Thin rigging, layers of pine trees and the moving reflection |
| [Orbit · 4K output](docs/images/demo-output.mp4) | 3840 × 2160 HEVC, 24 fps, 120 frames | The same camera move and silhouette edges after Lanczos scaling |
| [FlashVSR+ research comparisons](https://flashvsr.tech/) | Examples published by the model authors | How neural reconstruction handles natural footage and motion |

Both bundled videos are silent, original animation. The screenshots show the CPU demo. The downloadable 4K MP4 contains the verified video segments joined by stream copy. The application delivers an MKV. To make a fresh input with FFmpeg built with librsvg, run `python3 examples/make_demo.py "$HOME/Videos/ClearView/Input/Sunset.mp4"`. To compare the two renderers, run the same source through the GPU profile below with a new output name such as `Orbit Turbo.mkv`.

![Matched frame wipe at the same presentation timestamp](docs/images/compare.png)

<details>
<summary>View the dashboard on a phone</summary>
<p><img src="docs/images/mobile.png" width="320" alt="Phone layout with stacked source and verified output and a completed progress bar"></p>
</details>

## Install FlashVSR+

The reference target is an RTX 3090 with 24 GiB of VRAM, NVIDIA drivers compatible with CUDA 12.4, working HEVC Main 10 NVENC and native BF16 support. Allow **23,550 MiB of free VRAM**, **76 GiB of available host RAM**, and **14 GiB free in /dev/shm** at startup. The encoder must accept P010 and preset P7. A card with CUDA support alone may lack this encoder. Use a local filesystem supporting hard links and directory fsync for output. Plan for the verified segments plus a separate full MKV, including all audio tracks. The 6 GiB checkpoint reserve is only a stop threshold.

```bash
nvidia-smi --query-gpu=index,name,memory.free,temperature.gpu --format=csv
df -h /dev/shm "$HOME"
free -h
ffmpeg -hide_banner -h encoder=hevc_nvenc
```

Start in the cloned repository with the release binaries built. Use a Python virtual environment with matching Python development headers and a C compiler. The following commands pin both the upstream code and the model snapshot. Review third-party code before running it. The worker imports Python from the upstream checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r gpu-requirements.txt
mkdir -p vendor
git clone https://github.com/OpenImagingLab/FlashVSR_Plus.git vendor/FlashVSR
git -C vendor/FlashVSR checkout --detach b515ffc6dba57fdc9ad84c66cadd87d05f27590a
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="ruchangyao/FlashVSR_plus",
    revision="1168fe35adad72cd7d4d51a0289591d6b0186f3e",
    allow_patterns=["TCDecoder.ckpt", "turbo/dit.safetensors", "turbo/lq_proj_in.safetensors"],
    local_dir="vendor/FlashVSR/ckpts",
)
PY
bash input/build.sh
python -B gpu/check_weights.py
python -B gpu/offline.py
python -B input/test_input.py
```

The launcher defaults to `.venv/bin/python` and `vendor/FlashVSR`. To use an existing installation, set `CLEAR_VIEW_PYTHON` and `CLEAR_VIEW_UPSTREAM` to absolute paths. The latter must contain the pinned code, `prompt_tensor/posi_prompt.pth` and the `ckpts` tree. The worker removes `PYTHONPATH` and disables user site packages. Its dependencies must be in the selected environment.

```bash
python3 -B clearview.py --profile flashvsr --gpu 0 \
  --source-root "$HOME/Videos/ClearView/Input" \
  --output-root "$HOME/Videos/ClearView/Output"
```

Replace `0` with the physical index from `nvidia-smi` or a full GPU UUID. Before model loading, the worker encodes a temporary black frame with the selected NVENC settings and verifies its dimensions, frame count, profile and pixel format. When resources are unavailable, check the worker log and retry from the dashboard. Clear View leaves other processes alone.

### Input and output contract

- Use trusted local MKV, MP4, MOV, M4V or WebM files. The first video stream must start at zero, be progressive SDR with square pixels, no rotation, and limited-range BT.709. Missing color tags are treated as BT.709. HDR, tone mapping, variable frame rates and interlaced material are outside this profile.
- FlashVSR+ takes 1920 × 1080. The CPU demo also takes smaller even 16:9 sizes and supports inputs up to 3840 × 2160. Both produce 3840 × 2160. Accepted rates are `24000/1001`, 24, 25, `30000/1001`, 30, 50, `60000/1001` and 60 fps. A CPU scan checks presentation times against that cadence within 2 ms and records likely cuts from a 320 × 180 analysis stream.
- The first video is replaced. Audio, subtitles and attachments are copied when Matroska supports them. MOV text subtitles are converted to SubRip, which can lose styling. Additional video tracks and data streams are omitted. Conversion or verification failures stop publication. Only the final MKV includes sound.

## Monitoring and control

**Compare frame** opens a wipe at the latest verified frame. The separate live input panel can be ahead of that output. **Inspect 1:1** requests lossless PNGs at source and output resolution. The default JPEG previews are for navigation. **Play latest 4K** pins a completed, silent HEVC segment. Use **Play H.264 copy** for browsers without HEVC decoding. This 8-bit preview adds a lossy conversion. Download the original segment to judge the encode.

**Pause processing** lets the current work finish verification. Choose the scene option when motion continuity matters most. Wait for **Paused** before using the GPU for another task. **Resume** checks saved work and continues. Jobs are processed in order. A paused or failed job holds later work until resumed or resolved.

### Optional LAN access

The default listener is loopback. To add a trusted private subnet, append `--lan` followed by the workstation's IPv4 interface address and prefix, for example `--lan 10.1.2.3/24`. Open `http://10.1.2.3:17860/` using the actual address. Other private subnets and public addresses are rejected. Use the private code from `$HOME/.local/state/clear-view/control-code.txt`, or the file under your custom state directory, for remote browsing, queueing and controls.

**Security boundary** — anyone on the allowed subnet can see status, video names, frames and available clips. HTTP provides no encryption. Local users on the same host can control the dashboard through loopback. Use a trusted single-user machine, keep the port off the internet and restrict each root to media you intend to share. For encrypted remote access, leave LAN mode disabled and use an SSH tunnel from a trusted client. Never share the control code, job directory or worker logs publicly.

[The HTTP server](web/httpd.py) bounds concurrent requests, checks the Host and Origin, and serves a fixed set of routes. [The controller](web/auth.py) requires an explicit header and a same-origin POST, compares the remote code in constant time and limits failed attempts. The server revalidates submitted paths and checks source identity and destination reservations again before work begins.

### Preview and playback overhead

[The monitor](web/media.py) reads contiguous receipt pairs, caches unchanged records by file identity and refreshes status at most once every two seconds. It calculates speed from verified frames divided by their processing time. Warm-up segments are excluded from the main forecast where possible. The ETA excludes future jobs and final assembly. Percent complete reflects verified frames, so a long inference step can leave that number unchanged.

Frame URLs are short-lived grants for advertised timestamps. A single CPU decoder feeds bounded JPEG and PNG caches. [Playback](web/segments.py) reopens the receipt and segment with no-follow descriptors, verifies their identities and serves HTTP ranges with `sendfile`. A compatibility request can create one temporary H.264 MP4 in anonymous memory. It is capped at 256 MiB and checked for duration, format and frame count. Preview generation does not run a second inference job.

## Performance

A matched **109-frame** experiment on an RTX 3090 compared the original and tuned kernels in the workstation pipeline from which this repository was extracted. Both runs used the Rust controller, a 61-frame segment and a 48-frame continuation, 1080p input at 24000/1001 fps, and the same 4K Main 10 settings.

| Kernel configuration | Active elapsed | Frames per second | Cold start, measured separately |
| --- | ---: | ---: | ---: |
| Reference | 176.397 s | 0.618 | 13.38 s |
| SM86 optimizations | 157.576 s | 0.692 | 14.19 s |

Throughput rose **11.9%** and elapsed processing time fell **10.7%**. All 109 pre-encode and decoded frame hashes agreed across the two runs. Both pairs of encoded MP4 files were byte-identical. Timing included input, inference, color correction, hashing, encoding and checkpoint verification. It excluded final assembly. This short historical result does not establish the performance of a fresh install, other clips or other cards. The portable release was tested end to end with the CPU demo and compiled for SM86 offline. Its GPU path still needs a fresh hardware run.

To estimate your own render, divide the number of remaining frames by verified fps. At 0.692 fps, one minute of 23.976 fps footage takes about 35 minutes of processing. Short inputs have proportionally higher startup costs. Use consecutive shots and log the GPU, driver, model revision, warm-up, elapsed time and output checks when comparing changes.

## How the Rust queue verifies and resumes a render

[Jobs](jobs.py) counts decoded frames, checks cadence and detects scene cuts in one CPU pass. The [Rust engine](engine/src/main.rs) locks one job directory, checks SHA-256 digests of the source and cut list, then starts a persistent [backend](backend.sh). The backend keeps the model loaded between segments. The engine exchanges small JSON messages over pipes. Video frames stay out of the control channel.

### Build and inspect a job

Use Linux with Rust 1.89 or newer, Python 3.11 or newer, FFmpeg and FFprobe. Run these commands from the repository root. Add `--offline` to Cargo commands if the locked dependencies are cached.

```bash
cargo build --release --locked --manifest-path verifier/Cargo.toml
cargo build --release --locked --manifest-path engine/Cargo.toml
cargo test --release --locked --manifest-path verifier/Cargo.toml
cargo test --release --locked --manifest-path engine/Cargo.toml
```

For a prepared job outside the running dashboard queue, set `JOB` to the absolute directory containing `job.json` and `cuts.txt`. A dry run takes the job lock and reports checkpoint state or pending recovery without loading the model. The same `run` command starts or resumes processing.

```bash
engine/target/release/clear-view-engine dry-run "$JOB"
engine/target/release/clear-view-engine run "$JOB"
```

The FlashVSR+ startup checks require at least 23,550 MiB of free GPU memory and a temperature of 78 °C or below. The engine also checks for 76 GiB of available host RAM, 14 GiB free in `/dev/shm` and 6 GiB free for checkpoints. Exit code 75 indicates a resource wait. The explicit `demo` profile uses software scaling and encoding to exercise the queue without CUDA.

For FlashVSR+, run `bash input/build.sh` to build the [Rust RGB window helper](input/rgb_window.rs). It copies interleaved RGB floats directly into channel planes, using AVX2 on supported x86-64 CPUs and scalar copies elsewhere. It rearranges pixels without changing their numerical values.

### Scheduling, overlap and pauses

`Plan::choose` uses zero-based frame ranges with an exclusive end. It caps the first segment at 93 frames, a continuation at 240 and a fresh scene at 237. These lengths align with the model’s initial 13 frames and subsequent groups of 16. The planner prefers the last eligible scene cut near the end of a segment. Shorter segments reduce the amount of work at risk but increase verification and encoding overhead.

Within a continuous shot, the engine sends the next render request before verifying the previous segment on the CPU. Only one completed segment can await verification. At a scene cut, the engine finishes verification before starting the next shot. Receipts record `render_seconds`, `verification_s` and `overlap`. The throughput estimate excludes concurrent verification time to avoid double counting. Startup, recovery and final assembly add wall time.

A `pause` request stops after a verified checkpoint and releases the backend. Resuming mid-shot replays up to 61 preceding frames to rebuild context without duplicating output. The replay cannot guarantee identical motion history. Choose `scene` to wait for a boundary where the model would reset naturally. Both pauses exit successfully with `phase` set to `paused` and leave the job unfinished.

### What gets verified

The [verifier](verifier/src/main.rs) pins a seekable file descriptor and checks file identity before and after validation. FFprobe checks a single 3840 × 2160 HEVC stream, 10-bit 4:2:0 for FlashVSR+ or optionally 8-bit for demo. For a rate of `N/D`, each packet must last `D` ticks at time base `1/N`. Sorting presentation timestamps accommodates reordered frames while exposing gaps and duplicates. The first verified checkpoint establishes the HEVC configuration hash for all subsequent segments.

FFmpeg decodes every frame on the CPU while another thread hashes the file using positional reads. This saves elapsed time at the cost of CPU and disk bandwidth. The [queue tests](engine/src/tests.rs) exercise locking, scheduling, damaged receipts and recovery. Verifier tests cover all eight supported frame rates, malformed metadata and file replacement.

To inspect an individual checkpoint, supply its actual frame count, rational frame rate and profile. For example, a 93-frame FlashVSR+ segment at 23.976 fps uses this command.

```bash
verifier/target/release/clear-view-verify "$SEGMENT" 93 24000/1001 flashvsr
```

### Recovering a publication

Under `output/Part-1/.pending`, `rendered.json` records a flushed encode and `commit.json` records verified data ready for publication. Restarting rechecks contiguous checkpoints and recovers unfinished transactions. Partial encodes are preserved separately.

The [finalizer](finalize.py) derives segment durations from differences between rounded absolute frame times to prevent cumulative drift. It stream-copies video and compatible source tracks, converts MOV text subtitles to SubRip and checks final cadence, streams and chapters. Keep space for both checkpoints and the assembled MKV.

Before linking the verified MKV into place, the finalizer persists `mux.json` with the digest and file and directory identities. Recovery can finish the link or recognize an already published file. A conflicting destination stops the job. The engine rechecks the result, writes `finished.json` and retires the journal. Use filesystems supporting hard links and directory synchronization.

## How the GPU worker processes a shot

The FlashVSR+ profile takes 1920×1080 progressive BT.709 video to 3840×2160 at the source frame rate. It uses the Turbo checkpoint, BF16 inference, temporal compression of four and five levels of wavelet color correction. A single worker owns the model for the job. It runs the transformer, temporal decoder and encoder in separate phases so their largest allocations can share a 24 GiB GPU.

### Device selection and startup

[The launcher](backend.sh) starts the selected profile. [The GPU worker](gpu/backend.py) resolves a physical device index or full UUID with `nvidia-smi` and exposes only that UUID to CUDA before importing PyTorch. Both PyTorch and FFmpeg address this single visible device as GPU zero. The worker polls NVML directly for memory, utilization, temperature and power. It refuses CPU inference and stops on a failed device check.

[Weight verification](gpu/check_weights.py) checks SHA-256 digests for the denoiser, input projection, temporal decoder and prompt tensor before loading any of them. This reads several gigabytes at startup. Use a trusted, pinned upstream checkout and keep its files protected from modification. The digests cover the artifacts, while the upstream Python code runs with the worker's permissions.

### Preparing overlapping windows

[Input and output commands](gpu/video_io.py) seek a quarter frame before each requested start to tolerate millisecond timestamp rounding on constant-rate sources. FFmpeg decodes RGB on the CPU. [The frame reader](gpu/gpu_opt.py) adds four mirrored lines above and below the picture, then uses the upstream bicubic preprocessing at 3840×2176. This makes the token grid fit complete attention windows. The writer removes eight lines from each edge of the doubled image.

[The Rust input routine](input/rgb_window.rs) separates interleaved RGB into three channel planes without changing float values. It selects AVX2 at runtime on supported x86-64 CPUs and uses a scalar implementation elsewhere. [The Python adapter](input/input_fast.py) avoids a copy for windows within a single batch. It divides large copies among four workers and keeps the source tensors alive until all copies finish. One reusable buffer limits repeated allocation. [Lookahead](gpu/prefetch.py) prepares one window while the model works on the preceding window.

### Keeping attention on the GPU

[The model loader](gpu/fast.py) keeps weights on the selected GPU. [The resident implementation](gpu/resident.py) reserves about 15 GiB of BF16 storage for transformer keys and values. It processes three heads at a time, reuses the query workspace for results and updates the cache after reading the preceding context. At this exact geometry the sparse selection budget covers every valid local candidate. The implementation checks the candidate and upstream sparse masks for equality before reusing a layout. A changed shape or selection rule can invalidate that shortcut.

[The SM86 schedule](gpu/stream86.py) invokes a [Triton attention kernel](gpu/paired.py) that visits corresponding temporal windows together in strips of three spatial windows. It uses 128 query rows, two pipeline stages and FP32 softmax accumulation. [Fused modulation and residual updates](gpu/pointwise/fused_block.py) preserve intermediate BF16 rounding. [Rotary projection](gpu/pointwise/rope.py) combines normalization, rotation and partitioning, retaining the upstream reduction order and separate double-precision products. [Layout helpers](gpu/exact_layout.py) make the token residual contiguous once and reuse wavelet coefficients. Other supported CUDA architectures use the resident implementation without the SM86 specializations. Their performance and output require independent validation.

### Checkpoint boundaries and encoding

The first transformer group produces 13 frames. Later groups produce 16, with four frames of lookahead and repeated edge frames at the end of a shot. A continuous shot can span multiple segments. Between segments, two pinned 128 MiB buffers move the attention history to host memory and back. The decoder's temporal state also survives a continuous boundary. A cold restart within a shot rebuilds context from 61 earlier frames and discards their output. This can differ from uninterrupted inference because the original live state is gone.

[The session](gpu/gpu_opt.py) decodes serially, corrects color and transfers 10-bit planar RGB through a bounded queue. An anonymous file in `/dev/shm` holds at most 240 output frames, about 11.1 GiB. NVENC starts after temporary decoder allocations are released. FFmpeg converts to limited-range BT.709 P010 and encodes HEVC Main 10 at preset P7 and constant QP 13. This is a lossy, high-bitrate 4K encode. Allow capacity for both segment storage and the final output.

### Reproducing the build

Use Python 3.11, a CUDA 12.4 PyTorch 2.5.0 wheel, Triton 3.1.0 and [the GPU requirements](gpu-requirements.txt). The reference build used NumPy 2.1.2, einops 0.8.2, ImageIO 2.39.0, imageio-ffmpeg 0.8.2, opencv-python-headless 5.1.0.95, Pillow 13.0.0, safetensors 0.8.0, tqdm 4.66.5 and huggingface_hub 0.29.3. Use a recent Rust compiler and FFmpeg with 10-bit HEVC NVENC. Run the following from the repository root with the GPU environment active.

```bash
bash input/build.sh
python -B gpu/check_weights.py
python -B gpu/test_worker.py
python -B input/test_input.py
python -B gpu/offline.py
```

[Offline compilation](gpu/offline.py) checks SM86 kernel generation and token indexing without initializing CUDA. A successful compile does not measure throughput or validate the installed driver, hardware encoder or rendered pixels.

## Operations and troubleshooting

| Symptom | What to check |
| --- | --- |
| Picker is empty | Confirm the server user can read the directory, the video has a supported extension and the path contains no symbolic links. Remote browsing requires a control code. |
| Job is preparing | The source digest and the full cadence and scene scan run before inference. A long clip can take several minutes to prepare. |
| Waiting or retry requested | Check GPU availability, temperature, available RAM, shared memory and both filesystems. Read the local worker log, correct the cause, then use **Retry job**. |
| Original clip will not play | Request the H.264 copy or download the HEVC checkpoint. H.264 compatibility encoding uses CPU and may take a few seconds. |
| Output never appears | The final MKV is linked into place after muxing and verification. Check free space and hard-link support in the destination folder. A conflicting file blocks publication. |
| Dashboard stopped | Start it again with the same state directory, roots, profile and device. A previous engine may still hold the dashboard lock until it exits. Keep both source and checkpoints in place. |

The default state directory is `~/.local/state/clear-view`. Each `jobs/<id>/` includes the private request, queue state, worker log and, after preparation, the source fingerprint, cut list and segment files. Source paths remain in these local records. Keep the state directory private and outside the media roots. Each state directory permits one dashboard worker. Do not run two state directories on the same GPU concurrently.

To retire a failed job or archive completed checkpoints, first stop the idle dashboard after confirming no engine is running. Move that job's entire directory outside `jobs/`, retaining a backup. Restart the dashboard with the same options. The final video in the chosen destination is independent of the queue.

## Contributing and license

See [Contributing](CONTRIBUTING.md) for the test matrix, hardware comparisons and privacy guidelines. The [CI workflow](.github/workflows/check.yml) builds both locked Rust crates and runs CPU checks, including a 4K render with audio and a caption.

Clear View is licensed under [Apache 2.0](LICENSE). Read the [attribution notice](NOTICE) for the modified components. Credit goes to the [FlashVSR+ authors](https://github.com/OpenImagingLab/FlashVSR_Plus) for the model and original implementation. Download the [weights](https://huggingface.co/ruchangyao/FlashVSR_plus) separately. Use footage you have the right to process and share.
