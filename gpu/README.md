# Clear View GPU worker

This directory contains the FlashVSR+ worker and its CUDA kernels. The **Rust code runs on the CPU** in three sibling directories. Start with the [rendering pipeline](../README.md#rendering-pipeline) for the complete flow.

| Follow the work | Source |
| --- | --- |
| Schedule a range and start the worker | [Rust engine](../engine/src/main.rs) → [launcher](../backend.sh) → [Python backend](backend.py) |
| Prepare frames | [One-window lookahead](prefetch.py) → [Python adapter](../input/input_fast.py) → [Rust RGB packing](../input/rgb_window.rs) |
| Run the model | [Session](gpu_opt.py) → [resident attention](resident.py) with [SM86 dispatch](stream86.py) on the RTX 3090 |
| Inspect compiled GPU math | [Paired attention](paired.py), [modulation and residuals](pointwise/fused_block.py), [rotary projection](pointwise/rope.py) |
| Encode and verify | [FFmpeg and NVENC](video_io.py) → [Rust verifier](../verifier/src/main.rs) |

Look for `@triton.jit` to find functions that Triton compiles for execution on the GPU. The [kernel walkthrough](../README.md#how-the-rtx-3090-kernels-work) explains the schedule, precision and memory layout. The [matched benchmarks](../README.md#performance) measure the host and GPU changes separately.
