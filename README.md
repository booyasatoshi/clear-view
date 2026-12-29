<p align="center">
  <img src="web/logo.png" width="116" height="116" alt="Clear View CV mark, from stepped pixels to a sharp edge">
</p>
<h1 align="center">Clear View</h1>
<p align="center"><strong>Turn a 1080p film or episode into a 4K HEVC movie on your own Linux workstation.</strong></p>
<p align="center">
  <a href="#battlestar-galactica-face-comparisons">Face comparisons</a> · <a href="#quick-start">Quick start</a> · <a href="#choose-audio-tracks">Audio</a> · <a href="#install-flashvsr">GPU setup</a> · <a href="#reading-the-interpolation-dashboard">Motion dashboard</a> · <a href="#output-files">Output files</a><br>
  <a href="#rendering-pipeline">Pipeline</a> · <a href="#where-the-rust-code-lives">Rust source</a> · <a href="#how-the-rtx-3090-kernels-work">RTX 3090 kernels</a> · <a href="#dual-gpu-frame-interpolation">59.94 fps</a> · <a href="#performance">Benchmarks</a> · <a href="#production-rtx-3090-optimizations">3090 pipeline</a>
</p>

Clear View is an open-source application for **upscaling long videos with AI**. It runs [FlashVSR+ Turbo](https://github.com/OpenImagingLab/FlashVSR_Plus) on a local NVIDIA GPU. The model uses neighboring frames to reconstruct detail as people and objects move. You get a 3840 × 2160 Matroska file at the original frame rate, with your choice of audio tracks, compatible subtitles, attachments and chapters.

For smoother playback, [add a second 4K master at 59.94 fps](#dual-gpu-frame-interpolation). One or two additional GPUs can generate intermediate frames as soon as the upscaler verifies a segment. You can keep both versions and decide which motion you prefer on your display. Open [Output files](#output-files) to see which version is ready and copy its full path.

The project started with the two parts of *Battlestar Galactica*’s 2003 miniseries. A familiar face makes a good test. Can you see more detail around the eyes? Does that detail still look like the same person when they turn their head? And if a single episode ties up a GPU for two days, how soon can you decide whether the result is worth it?

We built Clear View so you can **judge the first shots while the rest of the episode renders**. The browser dashboard lines up the source and output, plays completed segments and estimates time from verified frames. A Rust worker checks every segment before recording progress. You can pause to free the GPU and resume from a checkpoint, even after restarting the application.

For a home theater, keep the original DTS mix, add bass-enhanced Dolby Digital 5.1 and make it the default, or add a dialogue-focused stereo version for a second device. [Choose the tracks](#choose-audio-tracks) when you queue the job. Video and audio stay on your machine. The dashboard works locally or across a trusted LAN.

## Battlestar Galactica face comparisons

These three **same-frame crops** come from Part 1 of the miniseries. The left column shows the 1080p source enlarged 2× with bicubic interpolation. The right column shows the corresponding pixels from the verified 4K HEVC output. Open either PNG for a full-size view.

| 1080p source · bicubic 2× | Clear View · FlashVSR+ Turbo 4K |
| :---: | :---: |
| ![Starbuck at the card table, softer highlights and hair in the enlarged source](docs/images/bsg-16999-source.png) | ![The same frame with separated hair strands and more defined eyes in the 4K output](docs/images/bsg-16999-turbo.png) |
| ![Close-up of Adama’s eyes and brow in the enlarged source](docs/images/bsg-14122-source.png) | ![Adama at the same instant with sharper brows, eyelids and fine lines in the 4K output](docs/images/bsg-14122-turbo.png) |
| ![Boomer in the hangar, enlarged from the 1080p frame](docs/images/bsg-35029-source.png) | ![The same hangar frame with more distinct eyes and a smoother cheek in the 4K output](docs/images/bsg-35029-turbo.png) |

- **Starbuck · 00:11:49.000 · frame 16,999** — The bright patch across her bangs separates into strands. Look at the shadow around the eyes and the small mark on the cheek. Some of that texture is a model prediction.
- **Adama · 00:09:49.005 · frame 14,122** — The eyelids and lines across the brow are much more distinct. The original gives little evidence for the exact shape of the finest lines.
- **Boomer · 00:24:21.001 · frame 35,029** — The hairline and lips have clearer edges. The cheek is also smoother, with less visible grain.

**What to check in motion** — Watch a blink, a turn of the head or the cut to a new shot. Fine detail can shimmer or change shape between frames. Stills show the differences in texture, but only playback can tell you whether they hold up. Keep the source as your reference.

<details>
<summary>How the frames were matched</summary>

The source runs at 24000/1001 fps. Frame numbers start at zero. For each frame we checked its source presentation time, verified the segment against its SHA-256 receipt and decoded the frame at the matching offset within that segment. The render used the RTX 3090 workstation pipeline behind this project, FlashVSR+ Turbo in BF16, five levels of wavelet color correction and HEVC Main 10 NVENC P7 at QP 13.

| Frame | Source crop, x and y | Width × height in the source | Width × height of each PNG |
| ---: | ---: | ---: | ---: |
| 16,999 | 518, 114 | 416 × 352 | 832 × 704 |
| 14,122 | 704, 212 | 416 × 288 | 832 × 576 |
| 35,029 | 1100, 122 | 416 × 352 | 832 × 704 |

The output crop uses twice the source coordinates and dimensions. FFmpeg converted both sides from limited-range BT.709 to RGB and saved lossless PNGs. No extra sharpening, denoising or face retouching was applied to the crops.

</details>

The cropped frames from *Battlestar Galactica* (2003) appear here for technical comparison and commentary. Rights remain with their respective owners. The project’s Apache license excludes these stills.

## The dashboard

![Clear View dashboard showing the Orbit demo, matched previews, throughput and a finished render](docs/images/dashboard.png)

Choose a file on the server, set an output folder and filename, and watch the queue from a desktop or phone. The browser uses plain HTML, CSS and JavaScript. Python handles the local server and PyTorch inference, Triton accelerates the GPU calculations, Rust manages checkpoints, and FFmpeg decodes and assembles the movie.

**Project status** — experimental Linux software tuned for an RTX 3090 with 24 GiB of VRAM. Try a short clip with both dialogue and movement before committing to a long render. The [CPU demo](#quick-start) exercises queueing, playback and controls without installing the AI model. The optional [interpolation panel](#reading-the-interpolation-dashboard) appears when you configure the separate motion worker.

## Quick start

The `demo` profile runs the whole queue on a CPU with Lanczos scaling and 8-bit software HEVC. Use it to verify your installation, storage permissions, playback and controls before downloading model files. The GPU profile never switches to this renderer automatically.

Use Ubuntu 24.04 or a similar Linux x86-64 installation, Python 3.11 or 3.12, FFmpeg 6.1 or newer with FFprobe, libx264, libx265, AC-3 and AAC encoders, Git, a C toolchain, and Rust 1.89 or newer. The scripts expect `/usr/bin/python3`, `/usr/bin/ffmpeg`, `/usr/bin/ffprobe` and `/usr/bin/nice`. On Ubuntu, the system packages are `git build-essential python3 python3-venv python3-dev ffmpeg`. Install a recent stable Rust toolchain using [rustup](https://rustup.rs/). The first Cargo build needs network access.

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

The picker shows folders on the **server**. It never uploads a file from a remote browser. Repeat `--source-root` or `--output-root` for additional existing directories. You can paste an absolute path inside an allowed root. Hidden paths, links, traversal, conflicting filenames and duplicate output reservations are rejected. Each job has its own checkpoint directory. An existing video is never overwritten.

## Choose audio tracks

Open **New upscale** and pick the source video. Clear View reads its streams and lists the available choices under **Audio tracks**. Each row shows which original it comes from, including the language when tagged. Check **Include in MKV** for the tracks you want, then use the **Default** column to choose what plays first.

<img src="docs/images/new-job.png" width="830" alt="New upscale form with original DTS, bass-enhanced Dolby Digital and clear-dialogue AAC selected, with Dolby Digital marked as the default">

| Option | What goes into the final MKV | When to use it |
| --- | --- | --- |
| **Originals only** | All compatible source audio, copied without re-encoding. The source default is selected when available. | Keep the existing mix, commentary or language tracks. This is the initial selection. |
| **Bass enhanced · Dolby Digital 5.1** | A separate six-channel AC-3 track at 640 kbps and 48 kHz, with additional low bass and independent peak control. | Try it for action scenes on a surround system with a subwoofer. |
| **Clear dialogue · AAC stereo** | A two-channel mix at 48 kHz with a 320 kbps target, a stronger center contribution and gentle compression. | Listen on TV speakers or headphones, or at lower volume. |
| **All tracks · Dolby default** | All originals and both mixes for every eligible track. The first suitable Dolby mix is selected, preferring the source’s default language track. | Keep the original available for comparison and start playback in enhanced surround. |

For example, on a source with one English DTS 5.1 track, **All tracks · Dolby default** produces **Dolby Digital 5.1 → original DTS 5.1 → AAC stereo**. To start with stereo instead, select its radio button. Clear View writes the chosen default first and sets only its Matroska default flag. A player’s saved language or track preference can override that flag.

- The two enhancements require a continuous **48 kHz 5.1** track with side or back surrounds and a start time within 1 ms of zero. Other audio layouts remain available for stream copy. Clear View checks timing during preparation.
- Remove any unwanted track individually. Removing the current default moves the selection to another included track. Clearing all boxes produces a silent file. Selecting **Originals only** resets the choices.
- Each job saves its selections when added. The dashboard shows the track count and default for new jobs. Existing jobs retain their settings. **Play latest 4K** plays a silent checkpoint. Audio is assembled once, in the final MKV.
- The bundled Orbit MP4 is silent. The screenshot uses a local copy with a synthetic DTS 5.1 stream so you can see all three choices. To run a self-contained test with a bass signal, a center-channel impulse and subtitles, build the Rust binaries and run `python3 -B tests/audio_smoke.py`.

### How Clear View builds the soundtrack

[Audio processing](audio_tracks.py) uses FFmpeg on the CPU. The server inspects the source again when a job is submitted and rejects stale selections, unknown tracks and excluded defaults. For enhanced tracks, it counts decoded samples and checks timestamps against the 48 kHz sample clock before video rendering starts. A discontinuity greater than 2 ms stops preparation. The Rust checkpoint signature and the final publication record include the selection and sample counts.

**Surround.** The preset applies two low-frequency EQ bands, +3.3 dB at 32 Hz (Q 1.15) and +1.35 dB at 58 Hz (Q 1.55). It also sends a small amount of deep bass from each main channel to the low-frequency effects channel. The send uses a coefficient of 0.05 per channel and a linear-phase filter with a 22–48 Hz passband. The filter’s 80 ms delay is removed before the signal is mixed with the existing LFE. The five main channels and the LFE have separate 96 kHz peak limiters, so a loud subwoofer effect does not pull down the dialogue.

**Stereo.** Each side combines its front channel with 0.89 of the center and 0.60 of the corresponding surround. The downmix omits the dedicated LFE channel. A linked 1.75:1 compressor reduces the difference between quiet speech and loud effects. A 192 kHz limiter catches peaks before resampling to 48 kHz and AAC encoding. The actual AAC bitrate varies with the signal.

**Sync and verification.** The [finalizer](finalize.py) copies selected originals, creates the new mixes directly from their source channels and compensates for filter and encoder delay. It checks the stream order, codecs, channel counts, enhanced track metadata, default flags and enhanced packet timing. The last compressed packet can include less than one block of padding, 32 ms for AC-3 or about 21.3 ms for AAC. Both enhanced tracks together add about 432 MB per hour of source audio at the target rates.

To check a finished file, set `OUTPUT` to the path of the MKV and run the following command. The chosen default should appear first with `default=1`.

```bash
ffprobe -v error -select_streams a \
  -show_entries stream=index,codec_name,channels,sample_rate,bit_rate,start_time:stream_tags=title,language:stream_disposition=default \
  -of compact "$OUTPUT"
```

## Examples

| Clip | Format | What to look for |
| --- | --- | --- |
| [Orbit · source](docs/images/demo-input.mp4) | 1920 × 1080 H.264, 24 fps, 120 frames | Thin rigging, layers of pine trees and the moving reflection |
| [Orbit · 4K output](docs/images/demo-output.mp4) | 3840 × 2160 HEVC, 24 fps, 120 frames | The same camera move and silhouette edges after Lanczos scaling |
| [FlashVSR+ research comparisons](https://flashvsr.tech/) | Examples published by the model authors | How neural reconstruction handles natural footage and motion |

Both bundled videos are silent, original animation. The dashboard screenshots show the CPU demo. The downloadable 4K MP4 contains the verified video segments joined by stream copy. The application delivers an MKV. To make a fresh input with FFmpeg built with librsvg, run `python3 examples/make_demo.py "$HOME/Videos/ClearView/Input/Sunset.mp4"`. To compare the two renderers, run the same source through the GPU profile below with a new output name such as `Orbit Turbo.mkv`.

![Matched frame wipe at the same presentation timestamp](docs/images/compare.png)

<details>
<summary>View the dashboard on a phone</summary>
<p><img src="docs/images/mobile.png" width="320" alt="Phone layout with stacked source and verified output and a completed progress bar"></p>
</details>

## Rendering pipeline

**Rust schedules and verifies work on the CPU. Triton compiles the RTX 3090 kernels that run on the GPU.** Python connects the dashboard to the queue, prepares the video and runs FlashVSR+ through PyTorch. To follow a render in the code, start with the [three Rust components](#where-the-rust-code-lives) or the [SM86 kernel walkthrough](#how-the-rtx-3090-kernels-work).

<p align="center">
  <a href="docs/diagrams/01-Pipeline.png"><img src="docs/diagrams/01-Pipeline.png" width="680" alt="Clear View scans a 1080p source, upscales it with FlashVSR+ and verifies each 4K segment. These feed the original-rate MKV and an optional 59.94 fps copy that inherits its tracks. Output files shows their paths."></a>
</p>

[View all six diagrams as a PDF](docs/diagrams/Clear-View-Flowcharts.pdf) · [Full-resolution images](docs/diagrams) · [Editable SVG files](docs/diagrams/sources)

### Follow one segment through Clear View

1. **Prepare the job.** The [dashboard](web/index.html) records your source, destination and audio choices. [`jobs.py`](jobs.py) checks the source timestamps, detects likely scene cuts and writes the job description and cut list. The [Rust engine](engine/src/main.rs) checks the source identity and chooses a frame range.
2. **Render the picture.** The [GPU worker](gpu/backend.py) keeps one model loaded. FFmpeg decodes the requested 1080p frames, FlashVSR+ reconstructs detail across time, and NVENC produces a silent 4K HEVC segment at the input frame rate.
3. **Publish a checkpoint.** The [Rust verifier](verifier/src/main.rs) checks the encoded stream, decodes every frame and computes a file digest. The engine publishes a receipt with the frame range, size, digest and timings. The dashboard can now [play the segment](#monitoring-and-control) while the next one renders.
4. **Create the files.** The [finalizer](finalize.py) joins verified segments without re-encoding the video and adds the [chosen soundtrack](#choose-audio-tracks), subtitles and chapters. The optional [RIFE worker](#dual-gpu-frame-interpolation) can start from those same checkpoints before the first movie is complete. Its final assembly waits for the first MKV so both versions carry the same tracks.
5. **Locate the movies.** Open [Output files](#output-files) to see the destination, frame rate and readiness of each version. Copy the full path or just the folder.

The example shows a 23.976 fps source. The upscaler preserves [other supported input rates](#input-and-output-contract) too. The optional 59.94 fps conversion currently requires 23.976 fps 4K checkpoints.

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

On an RTX 3090 the [production worker](#production-rtx-3090-optimizations) automatically checks the compact RGB and wavelet kernels during startup. Rebuild the Rust engine when updating an older checkout so the worker also receives the next segment’s frame range. To compare against the earlier SM86 path, set `CLEAR_VIEW_RTX3090=0` in the environment that launches Clear View. Choose a separate output folder for comparisons. For a job already in progress, pause at a verified **scene boundary** before changing worker versions. Keep the existing job folder and original render settings when resuming.

### Input and output contract

- Use trusted local MKV, MP4, MOV, M4V or WebM files. The first video stream must start at zero, be progressive SDR with square pixels, no rotation, and limited-range BT.709. Missing color tags are treated as BT.709. HDR, tone mapping, variable frame rates and interlaced material are outside this profile.
- FlashVSR+ takes 1920 × 1080. The CPU demo also takes smaller even 16:9 sizes and supports inputs up to 3840 × 2160. Both produce 3840 × 2160. Accepted rates are `24000/1001`, 24, 25, `30000/1001`, 30, 50, `60000/1001` and 60 fps. A CPU scan checks presentation times against that cadence within 2 ms and records likely cuts from a 320 × 180 analysis stream.
- The first video is replaced. Clear View copies the selected original audio, subtitles and attachments when Matroska supports them, and encodes any [requested enhancements](#choose-audio-tracks). MOV text subtitles are converted to SubRip, which can lose styling. Additional video tracks and data streams are omitted. Conversion or verification failures stop publication. The original and interpolated MKVs include your selected audio. Checkpoint videos are silent.

## Monitoring and control

**Compare frame** opens a wipe at the latest verified frame. The separate live input panel can be ahead of that output. **Inspect 1:1** requests lossless PNGs at source and output resolution. The default JPEG previews are for navigation. **Play latest 4K** pins a completed, silent HEVC segment. If the browser reports that it cannot decode HEVC, the player checks that the original is still available and automatically tries a 4K H.264 copy once. You can also choose **Play H.264 copy** or **Play HEVC original** yourself. The H.264 preview is an 8-bit, lossy conversion. Use **Download original** to judge the verified HEVC encode.

**Pause processing** lets the current work finish verification. Choose the scene option when motion continuity matters most. Wait for **Paused** before using the GPU for another task. **Resume** checks saved work and continues. Jobs are processed in order. A paused or failed job holds later work until resumed or resolved.

### Output files

Choose **Output files** in the dashboard toolbar or the interpolation panel. On narrow screens the toolbar button reads **Files**. You can also open [Output files on the workstation](http://127.0.0.1:17860/#outputs) or add `/#outputs` to your [LAN dashboard address](#optional-lan-access).

<p align="center">
  <a href="docs/images/output-files.png"><img src="docs/images/output-files.png" width="740" alt="Output files showing both 4K versions of Part 1 ready, Part 2 rendering and a second Part 2 file planned, with full paths and copy buttons."></a>
</p>

The screenshot uses illustrative names, paths, sizes and job states. **The first two rows are the same episode.** Read the part name first, then choose the motion you want.

| Version in this example | What you get |
| --- | --- |
| **Original · 23.976 fps** | The 4K upscale at the source frame rate. “Original” refers to motion timing. The 1080p input stays in its original location. |
| **Interpolated · 59.94 fps** | A second 4K movie with [RIFE-generated frames](#where-the-extra-frames-come-from). It copies the first movie’s audio tracks and their default flags, subtitles, attachments and chapters. |

**File size alone cannot identify the version.** The original-rate FlashVSR+ output uses NVENC HEVC Main 10 at constant QP 13. The interpolated version uses a separate x265 Main 10 encode at CRF 14 with the fast preset. These encoders use different rate controls. The higher frame rate can produce a smaller file if the average bitrate is lower.

- **Ready** shows a completed file and its current size. **Planned**, **Rendering**, **Waiting** and **Finalizing** show where the file will appear. **Missing or changed** means Clear View could not confirm the finished file at the saved destination. Check the mount and filename before starting another render.
- **Copy path** includes the filename. **Copy folder** gives you just its parent directory. If the browser blocks automatic copying, the dashboard selects the text so you can use your device’s **Copy** command.
- **Paths belong to the workstation.** Paste one into its file manager, or open the corresponding location on a share mounted on your viewing device. Copying a path does not transfer the movie. [Play latest 4K](#monitoring-and-control) previews one silent checkpoint.

#### How Clear View locates the files

[The output collector](web/outputs.py) reads the destination recorded in each job’s `request.json` and the interpolation worker’s `manifest.json`. It pairs versions by checkpoint directory, so the filenames and folders can differ. It lists scheduled destinations even before the final MKVs exist.

To show **Ready**, the collector checks the `finished.json` receipt against the expected path and frame count, then checks that the destination resolves directly to a regular file of the recorded size. For a queued upscale it also compares the job ID and the device and inode of both the file and its parent. For interpolation it checks the manifest’s SHA-256 digest and expects `ceil(5 × source frames / 2)` frames. These checks avoid rereading a multi-gigabyte movie every time you open the dialog. A same-size edit in place can escape detection.

The public `/api/status` response omits full destinations. The dialog requests them separately with a [same-origin, authenticated POST](web/auth.py) to `/api/outputs`. The endpoint accepts an empty JSON object and has no path parameter. Loopback access works automatically. On another device, enter your private dashboard code and select **Show paths**. **Remember for this tab** is optional.

### Optional LAN access

The default listener is loopback. To add a trusted private subnet, append `--lan` followed by the workstation's IPv4 interface address and prefix, for example `--lan 10.1.2.3/24`. Open `http://10.1.2.3:17860/` using the actual address. Other private subnets and public addresses are rejected. Use the private code from `$HOME/.local/state/clear-view/control-code.txt`, or the file under your custom state directory, for remote browsing, inspecting audio, viewing output paths, queueing and controls.

**Security boundary** — anyone on the allowed subnet can see status, video names, frames and available clips. HTTP provides no encryption. Local users on the same host can control the dashboard through loopback. Use a trusted single-user machine, keep the port off the internet and restrict each root to media you intend to share. For encrypted remote access, leave LAN mode disabled and use an SSH tunnel from a trusted client. Never share the control code, job directory or worker logs publicly.

[The HTTP server](web/httpd.py) bounds concurrent requests, checks the Host and Origin, and serves a fixed set of routes. [The controller](web/auth.py) requires an explicit header and a same-origin POST, compares the remote code in constant time and limits failed attempts. The server revalidates submitted paths and checks source identity and destination reservations again before work begins.

### Preview and playback overhead

[The monitor](web/media.py) reads contiguous receipt pairs, caches unchanged records by file identity and refreshes status at most once every two seconds. It calculates speed from verified frames divided by their processing time. Warm-up segments are excluded from the main forecast where possible. The ETA excludes future jobs and final assembly. Percent complete reflects verified frames, so a long inference step can leave that number unchanged.

Frame URLs are short-lived grants for advertised timestamps. A single CPU decoder feeds bounded JPEG and PNG caches. [Playback](web/segments.py) reopens the receipt and segment with no-follow descriptors, verifies their identities and serves HTTP ranges with `sendfile`. A compatibility request can create one temporary H.264 MP4 in anonymous memory. It is capped at 256 MiB and checked for duration, format and frame count. Preview generation does not run a second inference job.

## Dual-GPU frame interpolation

**Keep the original 4K motion and make a smoother second copy.** The optional [interpolation worker](motion_worker.py) reads completed 4K segments while FlashVSR+ continues upscaling. You can start it midway through an episode. The first MKV keeps the original 23.976 fps timing. A separate 59.94 fps MKV plays for the same length of time and carries the same soundtrack and subtitles.

### Which GPU does what?

The dual-GPU setup refers to **two interpolation cards**. Our reference workstation uses three GPUs in total. One GPU runs the upscale, and the two others share the work of generating intermediate frames. With only two GPUs in the machine, assign one to each stage.

<p align="center">
  <a href="docs/diagrams/04-Motion.png"><img src="docs/diagrams/04-Motion.png" width="680" alt="Two input frame intervals become five 59.94 fps output frames. Two GTX 1070s handle separate RIFE ranges, then the CPU encodes and verifies them before assembly."></a>
</p>

1. **Read verified work.** The Rust queue publishes each 4K segment with a receipt recording the source range, size and SHA-256 digest. The motion worker validates its inputs before decoding. A segment still being written stays out of the queue.
2. **Split the work.** Each available GPU takes a different range of up to 120 source frames. The first card to finish takes the next available range. Both can work on the same episode, and a faster card can finish more ranges. The scheduler matches each configured GPU UUID to its Vulkan device index, which matters when the cards have identical names.
3. **Generate frames.** [RIFE 4.26](motion/README.md) runs on the selected GPUs at 3840 × 2160 through ncnn and Vulkan. FFmpeg decodes and encodes on the CPU. The helper rejects CPU inference fallback. Adding a card also increases CPU and memory bandwidth demand.
4. **Verify and resume.** Each range gets a full decode, a presentation timestamp check and a checksum. The worker publishes the video and receipt together. Completed ranges can arrive out of order. On restart it checks saved work and schedules only missing ranges.
5. **Assemble in timeline order.** Once the original MKV is verified, the [finalizer](motion_mux.py) copies the selected audio tracks, default flags, subtitles, attachments and chapters. It verifies timestamps and packet contents before publishing under a new filename. Keep the original MKV and both sets of checkpoints until both files are ready.

### Where the extra frames come from

The conversion from `24000/1001` to `60000/1001` fps is exactly 2.5×. For example, 120 source frame intervals span 5.005 seconds and produce 300 output frames. In a continuous moving shot, 60 output timestamps coincide with a source frame. RIFE estimates the other 240 images from adjacent frames. Starting at frame zero, the first interval contributes samples at 0%, 40% and 80% of its duration. The next contributes samples at 20% and 60%. This pattern repeats every two intervals.

Clear View uses the **absolute source frame number** across the whole episode. A range starting at frame `i` begins at output index `ceil(5 × i / 2)`. For example, the first 93 input intervals produce 233 frames. The next GPU starts at output index 233 and keeps the fractional timing. Inside a shot, the worker waits for the first verified frame of the next segment so it can interpolate across the join. At a detected cut it holds the outgoing image until the new shot begins. At the end of the movie it holds the final image.

**Quality tradeoffs.** The second encode uses HEVC Main 10, x265 `fast`, CRF 14. Original samples at matching timestamps stay in the higher-precision RGB path until encoding. RIFE processes 8-bit RGB and its predictions are expanded for the 10-bit encode. Fine grain can soften, and quick occlusions or flashes can expose motion errors. Compare a face turning, someone crossing the camera and a fast pan with TV motion smoothing disabled. Keep the original-cadence version for comparison.

### Start interpolation

This worker currently accepts **Clear View FlashVSR+ checkpoints at 3840 × 2160, 23.976 fps, progressive BT.709 HEVC Main 10**. The CPU demo produces 8-bit footage. A standalone movie file lacks the source receipts and cut list required by this worker.

1. Follow the [helper build instructions](motion/README.md#build-on-linux) using the extracted Video2X 6.4.0 release. List the GPUs with `nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv`. Choose one or more interpolation UUIDs and leave the upscale GPU out of that list.
2. Set `CLEAR_VIEW_MOTION_STATE` in the dashboard's environment **before launching Clear View**. Use a dedicated private directory outside the main job state and media roots. Keep the same path in your motion configuration.
3. Queue the original upscale. After its scan, use the [configuration example](docs/motion.md#prerequisites-and-setup) to identify the checkpoint folder, cuts file and output filename for each part. Start the worker in a separate terminal with the same Vulkan driver environment used for the build checks.

```bash
# Dashboard terminal, before running the FlashVSR+ launch command above
export CLEAR_VIEW_MOTION_STATE="$HOME/.local/state/clear-view-motion"
mkdir -p -m 700 "$CLEAR_VIEW_MOTION_STATE"

# Worker terminal, from the repository root after filling in the configuration
nice -n 12 python3 -B motion_worker.py "$HOME/.config/clear-view/motion.json"
```

The dashboard monitors a separately launched worker. Selecting **New upscale** creates the original render. List each job you want to interpolate in the motion configuration. The two processes can start at different times.

### Reading the interpolation dashboard

[![Clear View showing a completed first part and two GTX 1070s working on different ranges of Part 2](docs/images/interpolation.png)](docs/images/interpolation.png)

The screenshot uses illustrative job names and readings. Open [Frame interpolation](http://127.0.0.1:17860/#motion) on the workstation, or append `/#motion` to the dashboard address on your trusted LAN.

| Display or control | What it tells you |
| --- | --- |
| **Verified** | The share of all configured source intervals with verified interpolation output. A progress bar can stay still while a GPU works or a checkpoint is being checked. |
| **Source frames pending** | Verified upscale frames that still need interpolation. Future frames the upscaler has yet to produce are excluded. A shrinking count means interpolation is catching up. |
| **Source fps** | How many source intervals the active cards process per second. Compare this with the upscale rate to see which stage sets the pace. The finished movie plays at 59.94 fps. |
| **Part rows** | Each part's verified output frame count, expected total, filename and estimated finish. **Waiting for 4K** means the worker needs verified upstream footage. |
| [**Output files**](#output-files) | See each part’s full 4K destinations, frame rates and file status. Copy a path or folder directly from the dialog. |
| **GPU rows** | Each card's current range, progress, speed, utilization, VRAM and temperature. Utilization and memory readings cover the entire card, including other applications. |
| **No update** | The active worker has gone more than three minutes without reporting. The dashboard keeps the last readings and disables interpolation controls until a fresh report arrives. |
| **Pause interpolation** | Finish the current ranges and release the interpolation GPUs. You can cancel a pending pause. Wait for **Paused** before reusing those GPUs. The upscale continues. |
| **Resume interpolation** | Continue from verified ranges. Remote actions use the same private control code as the rest of the dashboard. |

**Pause processing** controls the original upscale. Interpolation can keep working through its backlog while the upscale is paused. **Play latest 4K** still plays a silent segment from the original upscale. To judge the interpolated result with all audio tracks, open the **Interpolated · 59.94 fps** MKV when [Output files](#output-files) marks it **Ready**.

### Measured throughput and completion time

During a 12-hour run on Ubuntu 24.04 with NVIDIA driver 560.28.03 and FFmpeg 6.1.1, we counted only checkpoints that finished verification within the window. The interpolators began with a backlog of 4K footage. One GTX 1070 shared its GPU with another workload.

| Stage | Verified source frames in 12 hours | Source frames per second |
| --- | ---: | ---: |
| RTX 3090 upscale | 32,616 | 0.755 |
| GTX 1070 A interpolation | 30,718 | 0.711 |
| GTX 1070 B interpolation | 41,269 | 0.955 |
| **Both interpolation cards** | **71,987** | **1.666** |

The two cards produced **179,968 verified output frames across 647 checkpoints**. In the same window the backlog fell by 39,371 source frames. To estimate catch-up time, divide the pending source frames by the difference between the two stages' rates. At these measured rates, a 10,000-frame backlog takes about three hours to clear. Once caught up, the interpolation cards can idle until the next verified 4K frames arrive.

The dashboard estimates completion from recent processing rates and remaining work in both stages. The stages overlap, so adding their runtimes would overestimate the wait. Allow extra time for final assembly and verification. Scene complexity, shared workloads, disk space and paused jobs can change the estimate.

## Performance

Three comparisons used the same **109 source frames** on one RTX 3090. The [Rust and host changes](#where-the-rust-code-lives) increased throughput by **7.36%** in test A. With the optimized host pipeline on both sides, [SM86 kernels and tensor layouts](#how-the-rtx-3090-kernels-work) added **11.94%** in test B. These two paths are part of Clear View.

[Test C](#test-c-on-the-rtx-3090) measured **7.88% higher throughput** against a fresh SM86 control by changing transfers, color correction and scheduling. The [production worker](#production-rtx-3090-optimizations) now includes all three changes. This figure comes from the original controlled benchmark. Each comparison has its own baseline, so the percentages do not add up to a release-wide speedup.

<p align="center">
  <a href="docs/diagrams/05-Benchmarks.png"><img src="docs/diagrams/05-Benchmarks.png" width="680" alt="Three matched tests. Rust cut active time from 190.740 to 177.669 seconds, GPU tuning from 176.397 to 157.576 seconds and the combined experiment from 157.227 to 145.749 seconds."></a>
</p>

### Results on the RTX 3090

| Test and configuration | Active time | Source frames/s | Cold start |
| --- | ---: | ---: | ---: |
| A · Original input and verification | 190.740 s | 0.5715 | 13.779 s |
| A · Optimized host pipeline | 177.669 s | 0.6135 | 16.608 s |
| B · Optimized host, reference kernels | 176.397 s | 0.6179 | 13.381 s |
| B · Optimized host, SM86 kernels | 157.576 s | 0.6917 | 14.186 s |

**Test A saved 13.071 seconds of active time (6.85%).** The Rust benchmark driver timed both runs. The reference used the original Python input and verification path and polled `nvidia-smi`. The optimized run combined Rust RGB packing, one-window prefetch, buffered transfers of attention history, direct NVML telemetry and CPU verification that overlaps rendering. The model math stayed the same. The measurement covers the whole set of changes, so it cannot isolate the contribution of any one component or language.

**Test B saved 18.821 seconds of active time (10.67%).** Both runs used the optimized host pipeline. The reference used the existing GPU implementation with attention history in VRAM. The tuned run changed the attention schedule, fused elementwise operations, and reduced repeated tensor rearrangements. Its baseline was a fresh run, which explains the small timing difference from the last row of test A.

### Test C on the RTX 3090

**The combined experiment saved 11.479 seconds per 109 frames**, or **7.30% less active time**. Both combined runs finished faster than either control. The largest individual gain came from keeping resized RGB pixels in byte form until they reached the GPU.

| Change from the SM86 control | Active seconds per run | Mean seconds | Source frames/s | Throughput change |
| --- | ---: | ---: | ---: | ---: |
| Fresh control | 158.282, 156.172 | 157.227 | 0.6933 | — |
| Upload RGB8 and reconstruct values on the GPU | 147.715 | 147.715 | 0.7379 | +6.44% |
| Fuse border handling and wavelet blur | 155.478 | 155.478 | 0.7011 | +1.12% |
| Prefetch input and overlap encoding with cache restoration | 151.042 | 151.042 | 0.7217 | +4.10% |
| **All three changes** | **144.982, 146.515** | **145.749** | **0.7479** | **+7.88%** |

The [seven-run CSV](docs/benchmarks/rtx-3090-experiment.csv) gives run order, startup, active time, input wait, GPU readings and match counts. Blank cells mark counters specific to other configurations. Rates use total verified source frames divided by total active seconds for each configuration. Each percentage compares that rate with the pooled control rate, using unrounded times.

The two control times differed by **1.34%** of their mean. Each individual change ran once. The blur result falls inside that observed spread, so its speed benefit is inconclusive. The changes also reduce some of the same waiting time. The combined result comes from two measured runs. See [how the three changes work](#production-rtx-3090-optimizations) for the transfer sizes, memory checks and scheduling limits.

#### Verification after production integration

The integrated 3090 worker repeated the same 61-frame segment and 48-frame continuation. It took **147.541 s** of active time (**0.7388 source frames/s**) plus **15.444 s** at startup. That single run delivered **6.57% higher throughput** than the original two-control average. The table above retains the earlier seven runs so the comparison remains reproducible from the CSV.

The worker uploaded 8,297,349,120 RGB bytes, used the fused blur 920 times and retained the reference blur for 170 calls. Cache restoration overlapped 1.701 s of encoding. All 109 raw frame hashes, 109 decoded frame hashes and timestamps, both stream headers and both complete MP4 files matched the archived SM86 reference. This check exercised the integrated GPU modules through the workstation’s production worker protocol, using the original FFmpeg commands and the Rust verifier. A full episode can have different scene lengths, wait times and throughput.

### What the tests measured

- **Workload.** Each run used zero-based source frames 13,446 through 13,554 inclusive. A 61-frame segment followed by a 48-frame continuation exercised a checkpoint inside a shot. The 1920 × 1080 source ran at `24000/1001` fps. All runs used FlashVSR+ Turbo, BF16, seed 1, five levels of wavelet color correction and 3840 × 2160 HEVC Main 10 with NVENC P7 HQ at constant QP 13.
- **Clock.** Active time ran from the first render request through the last segment verification. It includes input preparation, inference, color correction, diagnostic frame hashing, encoding and verification. Startup is separate. In test C it averaged 15.517 s for the control and 14.360 s for the combined configuration. Shutdown, offline comparisons and final MKV assembly are outside that window.
- **Output checks.** Each comparison matched all 109 frame hashes before encoding and after decoding. In test C, each of the seven runs matched the archived SM86 reference from test B at four points — SHA-256 digests of 10-bit planar GBR frames, decoded 10-bit YUV frames and presentation timestamps, HEVC stream metadata, and both complete MP4 files byte for byte. This establishes bit identity for these two segments only. It says nothing about how closely the model reconstructed the scene or whether a different shot will match.
- **Scope.** Tests A and B used one run per configuration on the development workstation. Test C ran in an isolated process with the same Rust verifier. The published timing table records those runs. It does not measure an entire episode or include startup on a fresh installation. The [CPU demo](#quick-start) and [offline SM86 compilation](#reproducing-the-build) exercise different parts of the software.

### Estimate a render

Use **remaining source frames ÷ verified source frames per second**. For example, one minute at 23.976 fps contains about 1,439 frames. At the test B sample rate of 0.6917 source frames/s, the upscale takes roughly 35 minutes of active processing. Allow extra time for startup, interruptions and final assembly. For a longer run, compare your dashboard rate with the [12-hour measurements](#measured-throughput-and-completion-time), which include two interpolation GPUs working alongside the upscaler.

When comparing configurations, use the same shots, frame boundaries, model revision, seed and encoding settings. Record the GPU and driver, startup time, active wall time, verified frame count and output checks. Report throughput gain as `(new fps / baseline fps − 1) × 100` and time saved as `(1 − new seconds / baseline seconds) × 100`.

## How the Rust queue verifies and resumes a render

### Where the Rust code lives

The Rust build produces **two executables and one shared library**. The executables plan and verify work. The shared library runs inside the Python worker and prepares the data that goes to CUDA. Looking only in [`gpu/`](gpu/) will show the inference code.

| Rust source | Build output | Responsibility |
| --- | --- | --- |
| [`engine/src/main.rs`](engine/src/main.rs) | `clear-view-engine` | Lock the job, choose ranges, drive the backend, commit verified checkpoints and recover after interruption. |
| [`input/rgb_window.rs`](input/rgb_window.rs) | `input/librgb_window.so` | Pack the reference floating-point RGB windows, using AVX2 on supported x86-64 CPUs. The 3090 also uses this path during input qualification. |
| [`verifier/src/main.rs`](verifier/src/main.rs) | `clear-view-verify` | Check the format and timeline with FFprobe, run a full CPU decode with FFmpeg and compute a SHA-256 digest. |

<p align="center">
  <a href="docs/diagrams/02-Rust.png"><img src="docs/diagrams/02-Rust.png" width="680" alt="Three Rust components schedule ranges, prepare RGB planes and verify encoded segments. The CPU checks segment A while the GPU renders segment B, with at most one verification pending."></a>
</p>

[`jobs.py`](jobs.py) counts decoded frames, checks cadence and detects scene cuts in one CPU pass. After checking the source and cut list digests, the engine launches [`backend.sh`](backend.sh) once for the active render. The launcher selects the CPU demo or [FlashVSR+ worker](gpu/backend.py). The engine sends JSON requests with the source path, frame bounds, context settings and output path. The worker reads the video directly and returns progress and timing messages. Keeping pixels out of these pipes lets the engine manage the queue while the model stays loaded between requests.

### How frames reach the GPU

On an RTX 3090, [compact input](gpu/compact.py) normally keeps the pixels as bytes until the GPU reconstructs the values. The Rust input helper provides the reference for startup comparisons and packs windows when the worker uses the original path. The Rust queue and verifier run in either case.

A model window can span multiple 16-frame input batches. [`input/input_fast.py`](input/input_fast.py) returns a view when the whole window fits in one batch. When it needs to join compatible batches, the adapter calls the Rust `rgb_window` function through Python’s `ctypes` interface. It passes frame pointers directly to the compiled library, which writes the red, green and blue planes into one destination buffer. This changes memory layout without resampling the image or altering the floating-point values.

The adapter divides large copies among up to four threads and keeps the input tensors alive until the work finishes. Rust selects vectorized AVX2 instructions at runtime or uses scalar copies on other CPUs. Unsupported tensor layouts go through `torch.cat`. [`gpu/prefetch.py`](gpu/prefetch.py) prepares one window ahead so the GPU can process the current group while the CPU prepares the next one.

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

The FlashVSR+ startup checks require at least 23,550 MiB of free GPU memory and a temperature of 78 °C or below. The engine also checks for 76 GiB of available host RAM, 14 GiB free in `/dev/shm` and 6 GiB free for checkpoints. Exit code 75 indicates a resource wait. The `demo` profile uses software scaling and encoding to exercise the queue without CUDA.

For FlashVSR+, run `bash input/build.sh` as well. The [build script](input/build.sh) calls `rustc` directly to produce the shared library that the GPU worker loads. Building the two Cargo projects alone leaves that library unbuilt.

### Scheduling, overlap and pauses

[`Plan::choose`](engine/src/main.rs#L417-L440) uses zero-based ranges with an exclusive end. The first segment can contain 93 frames. A fresh shot can contain up to 237 frames, and a continuation can contain 240. The first two limits fit a 13-frame opening group followed by five or fourteen groups of 16. A continuation fits fifteen full groups. The planner prefers the last eligible cut near the end of the range so the next request can start with fresh motion history.

For example, in a long opening shot with no cuts or pause requests, the [render loop](engine/src/main.rs#L932-L973) works as follows.

1. **Render A.** The GPU worker writes frames 0–92 to a temporary MP4. The engine records the completed encode in `.pending/rendered.json`.
2. **Start B, then verify A.** The engine sends the request for frames 93–332 to the same worker. While the GPU renders B, the CPU verifies A. Only one completed segment can await verification.
3. **Commit A.** After the checks pass, the engine publishes A and its receipt. A becomes available for playback, interpolation and recovery. At a planned shot boundary or when stopping for a pause, the engine finishes pending verification before proceeding.

Receipts record `render_seconds`, `verification_s` and `overlap`. The engine counts verification time separately only when it ran outside the next render. Adding every verification duration to elapsed render time would count overlapping work twice.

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

The [finalizer](finalize.py) derives segment durations from differences between rounded absolute frame times to prevent cumulative drift. It copies the video and selected compatible tracks, renders any enhanced mixes, converts MOV text subtitles to SubRip and checks final cadence, streams and chapters. Keep space for both checkpoints and the assembled MKV.

Before linking the verified MKV into place, the finalizer persists `mux.json` with the digest and file and directory identities. Recovery can finish the link or recognize an already published file. A conflicting destination stops the job. The engine rechecks the result, writes `finished.json` and retires the journal. Use filesystems supporting hard links and directory synchronization.

## How the GPU worker processes a shot

The FlashVSR+ profile takes 1920×1080 progressive BT.709 video to 3840×2160 at the source frame rate. It uses the Turbo checkpoint, BF16 inference, temporal compression of four and five levels of wavelet color correction. A single worker owns the model for the job. It runs the transformer, temporal decoder and encoder in separate phases so their largest allocations can share a 24 GiB GPU.

### Device selection and startup

[The launcher](backend.sh) starts the selected profile. [The GPU worker](gpu/backend.py) resolves a physical device index or full UUID with `nvidia-smi` and exposes only that UUID to CUDA before importing PyTorch. Both PyTorch and FFmpeg address this single visible device as GPU zero. The worker polls NVML directly for memory, utilization, temperature and power. It refuses CPU inference and stops on a failed device check.

[Weight verification](gpu/check_weights.py) checks SHA-256 digests for the denoiser, input projection, temporal decoder and prompt tensor before loading any of them. This reads several gigabytes at startup. Use a trusted, pinned upstream checkout and keep its files protected from modification. The digests cover the artifacts, while the upstream Python code runs with the worker's permissions.

### Preparing overlapping windows

The [FFmpeg decoder](gpu/video_io.py) seeks a quarter frame before the requested start to tolerate millisecond timestamp rounding on constant-rate sources. It decodes RGB on the CPU. The [frame reader](gpu/gpu_opt.py#L39-L74) mirrors four rows above and below the 1080p image, then uses the upstream bicubic preprocessing to reach 3840 × 2176. The extra rows allow complete attention windows. A [prefetch thread](#how-frames-reach-the-gpu) prepares the next group while inference runs, using the qualified RGB8 path or the reference packer.

### How the RTX 3090 kernels work

**Why are the kernels in `.py` files?** PyTorch runs the model and launches GPU work from Python. Functions decorated with `@triton.jit`, such as [`_stream_block_sparse_fwd`](gpu/paired.py#L23-L60), describe parallel work in Triton. Triton compiles each specialization into NVIDIA device code. For example, the GPU runs the `tl.dot` matrix operations inside the attention kernel. The [Rust controller](#where-the-rust-code-lives) schedules the video segments around that work.

<p align="center">
  <a href="docs/diagrams/03-RTX-3090.png"><img src="docs/diagrams/03-RTX-3090.png" width="680" alt="The RTX 3090 path selects SM86 kernels, combines elementwise operations, pairs attention windows across time and restores token order before decoding and NVENC encoding."></a>
</p>

[`gpu/backend.py`](gpu/backend.py#L248-L276) checks the visible CUDA device and native BF16 support. On compute capability **8.6** (SM86), it calls [`stream86.install()`](gpu/stream86.py#L32-L44) to select the specialized attention, elementwise and layout routines for this worker process. Other supported CUDA devices use the resident path. The ready message identifies the selection as `sm86` or `resident`. The [RTX 3090 timings](#performance) apply only to the tested hardware and configuration.

#### From pixels to attention windows

The transformer represents the padded video as a grid of **4 × 136 × 240 tokens** across time, height and width. A token represents model features, so those dimensions differ from the video’s frame count and pixel dimensions. Each group contains 130,560 tokens. Dividing it into `2 × 8 × 8` windows gives two temporal positions, each with a `17 × 30` grid. That is 1,020 windows of 128 tokens each.

Attention lets a region use information from nearby regions and earlier frames. Each **query** scores a set of **keys** and uses the resulting weights to combine their **values**. FlashVSR+ divides these features into 12 attention heads of 128 channels each. The worker processes three heads at a time, reuses the query buffer for their results and overwrites old history only after reading it.

#### Where the kernel work goes

| Source | What changes on the RTX 3090 |
| --- | --- |
| [`gpu/exact_layout.py`](gpu/exact_layout.py) | Make the token tensor contiguous once before the transformer blocks. Cache the small wavelet filter by device, data type and channel count so color correction reuses it. |
| [`gpu/pointwise/fused_block.py`](gpu/pointwise/fused_block.py) | Combine scaling and shifting, and combine gating with the residual addition. These kernels avoid writing full intermediate tensors to VRAM and reading them back. Explicit BF16 rounding preserves the original intermediate precision. |
| [`gpu/pointwise/rope.py`](gpu/pointwise/rope.py) | Keep the original FP32 mean-square reduction and reciprocal square root. Apply normalization and rotary position information to queries and keys, then write directly into window order. The rotation uses separate FP64 products and preserves the BF16 rounding steps. |
| [`gpu/stream86.py`](gpu/stream86.py) | Choose three-column strips, 128 query rows and two pipeline stages for both supported local ranges. After attention, restore token order for the output projection. |
| [`gpu/paired.py`](gpu/paired.py) | Assign neighboring Triton program IDs to the two temporal windows at the same spatial location. This puts requests with shared neighborhoods close together while keeping the order of keys inside each query unchanged. |

The [attention kernel](gpu/paired.py#L90-L136) walks packed lists of selected key blocks. For each 128-row query tile it updates a running maximum, normalization sum and weighted result as blocks arrive. This **online softmax** avoids storing a full matrix of scores for every query and key. The tuned path uses BF16 matrix operands and FP32 accumulators. Changing the access order across windows can improve memory reuse while preserving the calculation inside each row.

### Keeping attention on the GPU

[`gpu/fast.py`](gpu/fast.py) keeps the model weights on the selected GPU. During the transformer phase, [`resident.reserve`](gpu/resident.py#L159-L173) allocates about 14.94 GiB for the BF16 key and value history. This lets the current group use preceding context without repeatedly fetching it from system RAM.

The [mask cache](gpu/resident.py#L71-L102) exploits a property of this specific grid. The model’s selection budget covers every valid local candidate. Before reuse, the worker checks that the candidate mask and cache indices agree with the upstream sparse selection. A different grid or selection budget requires revalidation.

### Checkpoint boundaries and encoding

[The session](gpu/gpu_opt.py) runs the transformer, the temporal decoder and NVENC in phases to fit the 24 GiB card. Model weights stay on the GPU. The worker stores intermediate latent tensors in host memory until the decoder needs them.

- **Inside a shot**, the first group produces up to 13 frames and subsequent groups up to 16. The reader supplies four frames of lookahead and repeats the last available frame for end padding. If the shot continues across a checkpoint, the worker saves its attention history to system RAM through [two alternating 128 MiB pinned buffers](gpu/prefetch.py). CUDA events guard buffer reuse. It also retains the input projection and decoder state. The next segment restores that context before continuing.
- **At a scene boundary**, the worker can discard previous context. After a cold restart inside a shot, the [Rust queue](#scheduling-overlap-and-pauses) requests up to 61 earlier frames to rebuild it. The worker discards the replayed output. The reconstructed history may differ from an uninterrupted run.
- **During output**, the decoder processes groups serially and the worker applies five levels of wavelet color correction. The [writer](gpu/gpu_opt.py#L75-L107) crops eight rows from the top and eight from the bottom, packs 10-bit planar GBR and stages up to 240 frames in an anonymous file in `/dev/shm` (about 11.1 GiB). After decoder workspaces are released, [FFmpeg](gpu/video_io.py) converts to limited-range BT.709 P010 and starts NVENC in HEVC Main 10 mode, preset P7 HQ, constant QP 13. This is a lossy, high-bitrate encode.

**Why GPU utilization varies.** CUDA inference, host transfers, CPU preparation, fixed-function video encoding and verification use different resources. A dip in GPU utilization can coincide with useful work, especially during a phase change. To locate a bottleneck, compare verified frames per second with the worker’s `window_wait`, `state_save`, `state_load`, `inference` and `decode_encode` timings. The wait and transfer counters sit inside the larger phases, so summing all five would double-count time.

### Production RTX 3090 optimizations

The production worker uses the three changes measured in [test C](#test-c-on-the-rtx-3090). They keep the same FlashVSR+ Turbo weights, resize filter, BF16 model inputs, FP32 color reference, five wavelet levels, frame order and NVENC settings.

[Device selection](gpu/pipeline.py) checks for an RTX 3090 with compute capability 8.6. Before the first render, the worker compares RGB conversions and tensor strides against the reference implementation. It checks the blur separately at full resolution for each memory layout. A numerical mismatch keeps that operation on the reference path. A CUDA execution error stops the worker. Other cards retain their previous kernel selection.

The worker reports the qualification results in its `ready` message. After a render, inspect the segment’s JSON receipt for `rgb8_h2d_bytes`, `fused_blurs` and `standard_blurs`. The `prefetched` flag records whether this segment prepared input for its successor. The successor records `used_prefetch` when it consumes that input. The `stage` field shows whether the worker restored attention during encoding, stayed serial or retried. A segment ending at a scene cut has no continuing attention state to restore.

<p align="center">
  <a href="docs/diagrams/06-Experiments.png"><img src="docs/diagrams/06-Experiments.png" width="680" alt="The trial uploaded byte RGB, fused 920 of 1,090 blur calls and restored attention history during encoding. Combined throughput rose from 0.6933 to 0.7479 source frames per second."></a>
</p>

#### 1. Upload RGB bytes and rebuild the exact values on the GPU

The [reader](gpu/gpu_opt.py) decodes RGB24 with FFmpeg, adds four rows above and below the 1080p image and uses Pillow bicubic resizing to reach 3840 × 2176. The control normalizes these pixels on the CPU and moves floating-point data to the GPU. A single three-channel frame occupies **95.625 MiB as FP32**. The [compact reader](gpu/compact.py) keeps the resized bytes in pinned host memory and reuses a **23.906 MiB RGB8** staging buffer on the GPU.

Each channel has only 256 possible byte values. [The input adapter](gpu/compact.py) computes `x / 127.5 − 1` in the same FP32 operation order on the CPU for all 256, then copies two lookup tables to the device. One table holds BF16 values for the model. The second keeps FP32 values for the color reference. The worker can upload the same bytes again for color correction without introducing BF16 rounding into the reference.

Before inference, 28 CUDA comparisons checked 175,104 values and the tensor strides, including windows crossing a batch boundary and repeated end frames. The trial counted 222 model input requests and 109 color reference requests. With repeated frames included, `331 × 3840 × 2176 × 3` gives **8,297,349,120 bytes** of RGB payload per compact run. This count excludes other PCIe traffic, including attention history.

#### 2. Combine replicated borders and Gaussian blur

The [existing wavelet path](gpu/exact_layout.py) caches the filter coefficients. At each level it creates a padded image by repeating edge pixels, then applies a 3 × 3 convolution independently to each color channel. The sample required **1,090 blur calls** across 109 frames, two images per frame (prediction and reference) and five dilation radii (1, 2, 4, 8 and 16 pixels).

The [fused Triton kernel](gpu/wavelet.py) clamps each sample coordinate to the image bounds as it reads, eliminating the padded allocation. It applies the nine Gaussian weights in the reference order with FP32 fused multiply-adds. Four output rows spaced one dilation apart share input rows. This reduces the logical reads for four outputs from 36 to 18. Actual memory traffic also depends on caching.

Only the planar NCHW layout passed the full-resolution checks at all five radii. The channels-last path failed a layout check before numerical comparison. The worker used the fused path **920 times** and the existing implementation **170 times**. The matching output covers that mixture. The small timing difference needs more repetitions.

#### 3. Prepare a continuation during encoding

When the shot continues, the [Rust scheduler](engine/src/main.rs) uses the same cut list and segment limits to send the next end frame and carry flag with the current render request. The [session](gpu/gpu_opt.py) can prepare input and restore attention while FFmpeg encodes. The [Rust queue’s verification overlap](#scheduling-overlap-and-pauses) begins later, once an encoded segment exists.

1. Near the end of the first segment’s decoder pass, the CPU starts preparing input for the next range. A host memory check budgets for full FP32 input plus 16 GiB of headroom. The worker accepts prepared data only for the expected session and frame range.
2. After releasing decoder workspaces, a background thread runs the unchanged FFmpeg and NVENC command. The main CUDA thread uses the [two pinned buffers](gpu/prefetch.py) to restore the next segment’s BF16 attention keys and values from RAM. The 15,300 MiB cache plus 4,096 MiB of headroom requires **more than 19,396 MiB free** before reservation. The measured handoff had 19,878 MiB free.
3. The next transformer pass waits for both the transfer and a successful encode. Insufficient memory keeps the operation serial. The [handoff](gpu/overlap.py) uses a private directory for each encoding attempt. If NVENC runs out of memory it releases the staged cache and retries serially. Only a successful attempt can publish the reserved file, and the Rust verifier still checks it before committing the checkpoint.
4. A pause closes the pending reader and releases the GPU allocation. A different requested range discards the speculative input. If the source file changes under the reader, the worker stops. At a cut the model starts a new shot, so footage with many short shots gives fewer opportunities for overlap.

In the combined runs, cache restoration overlapped **1.707 s of 2.624 s** and **1.735 s of 3.189 s** of FFmpeg process time. These intervals include process overhead. They measure concurrency. The effect on total time depends on how much other work can proceed. Mean input wait also fell from **9.691 s to 4.645 s**. The active clock already includes these effects.

The combined runs peaked at **24,139 MiB** of device memory and **83 °C** in two-second, device-wide samples. Those readings include other GPU clients and can miss brief peaks. For a new workload, compare verified throughput and output hashes over several shots before drawing conclusions from utilization alone.

### Reproducing the build

Use Python 3.11, a CUDA 12.4 PyTorch 2.5.0 wheel, Triton 3.1.0 and [the GPU requirements](gpu-requirements.txt). The reference build used NumPy 2.1.2, einops 0.8.2, ImageIO 2.39.0, imageio-ffmpeg 0.8.2, opencv-python-headless 5.1.0.95, Pillow 13.0.0, safetensors 0.8.0, tqdm 4.66.5 and huggingface_hub 0.29.3. Use a recent Rust compiler and FFmpeg with 10-bit HEVC NVENC. Run the following from the repository root with the GPU environment active.

```bash
bash input/build.sh
python -B gpu/check_weights.py
python -B gpu/test_worker.py
CUDA_VISIBLE_DEVICES="" python -B gpu/test_compact.py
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
| Original clip will not play | Keep the player open while the CPU prepares the H.264 preview. The first request can take a minute or more. If a clip expires, close the player and open the latest clip. Use **Download original** for a local HEVC player. |
| Output never appears | The final MKV is linked into place after muxing and verification. Check free space and hard-link support in the destination folder. A conflicting file blocks publication. |
| Only original audio appears | Check for a 48 kHz 5.1 stream that starts at zero. The bundled Orbit video has no audio. |
| The wrong track plays first | Inspect the default flag with FFprobe and check the player’s preferred language and saved track. |
| Interpolation panel missing | Set `CLEAR_VIEW_MOTION_STATE` in the environment of the dashboard process and open `/#motion`. Use the same absolute state path in the worker configuration. |
| Interpolation is waiting | Check for the next verified 4K segment, available disk space and GPU headroom. A card waits before starting another range at 80 °C or higher or with less than 4,352 MiB free. |
| Dashboard stopped | Start it again with the same state directory, roots, profile and device. A previous engine may still hold the dashboard lock until it exits. Keep both source and checkpoints in place. |

The default state directory is `~/.local/state/clear-view`. Each `jobs/<id>/` includes the private request, queue state, worker log and, after preparation, the source fingerprint, cut list and segment files. Source paths remain in these local records. Keep the state directory private and outside the media roots. Each state directory permits one dashboard worker. Do not run two state directories on the same GPU concurrently.

To retire a failed job or archive completed checkpoints, first stop the idle dashboard after confirming no engine is running. Move that job's entire directory outside `jobs/`, retaining a backup. Restart the dashboard with the same options. The final video in the chosen destination is independent of the queue.

## Contributing and license

See [Contributing](CONTRIBUTING.md) for the test matrix, hardware comparisons and privacy guidelines. The [CI workflow](.github/workflows/check.yml) builds both locked Rust crates and runs CPU checks, including 4K renders with original, enhanced and silent soundtracks, timing checks and captions.

Clear View’s code is licensed under [Apache 2.0](LICENSE). The *Battlestar Galactica* comparison stills are excluded. Read the [attribution notice](NOTICE) for the modified components. Credit goes to the [FlashVSR+ authors](https://github.com/OpenImagingLab/FlashVSR_Plus) for the model and original implementation. Download the [weights](https://huggingface.co/ruchangyao/FlashVSR_plus) separately. Use footage you have the right to process and share.
