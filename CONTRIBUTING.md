# Contributing to Clear View

For a first change, start with the [CPU demo](README.md#quick-start). You can test the dashboard, recovery, verifier and muxer without GPU hardware. Issues and focused pull requests are welcome. Explain what failed or what you measured and the expected behavior. Please use only licensed or original media in public reports.

## Run the checks

Use a new state directory for test jobs. Keep your live queue and output separate from development. From the project root, run the following commands.

```bash
for crate in verifier engine; do
  cargo fmt --manifest-path "$crate/Cargo.toml" --check
  cargo build --locked --release --manifest-path "$crate/Cargo.toml"
  cargo test --locked --release --manifest-path "$crate/Cargo.toml"
  cargo clippy --locked --release --manifest-path "$crate/Cargo.toml" --all-targets -- -D warnings
done
python3 -B -m unittest discover -s tests
python3 -B gpu/test_worker.py
python3 -B motion/test_motion.py -v
python3 -B tests/smoke.py
python3 -B tests/audio_smoke.py
```

The smoke test creates an isolated server, temporary media with silent audio and a caption, and a 4K render. It checks both the API and the actual file. The audio smoke test uses generated channels to check default selection, bass response, timing, original packet preservation and silent output. Use synthetic test sources for audio changes.

Run the player regression tests with `node --test tests/player.test.mjs` on Node.js 18 or newer. They use built-in modules only. For UI changes, test narrow and large screens, keyboard navigation, the local form, rejected remote authentication and a successful job. Verify that the selected frame and playing segment stay pinned when new progress arrives.

## Interpolation changes

The CPU suite exercises the scheduler, joining odd-length segments, verifying audio and subtitle packets, and independent dashboard authorization. The helper tests compile the C++ cadence code with a C++17 compiler and simulate Vulkan device enumeration. Neither suite needs RIFE weights or GPU access. For a hardware check, follow the [motion guide](docs/motion.md) with a separate state directory and two distinct output names. Record elapsed wall time and verified input and output frame counts separately. Inspect a cut, an occlusion and a moving object across a checkpoint boundary.

## Changes to rendering

Build the native input library and run the [offline tests](README.md#reproducing-the-build) in the GPU environment. For hardware results include driver, GPU, relevant dependency versions, checkpoint revision, frame count and cadence. Compare the same shots and settings and report startup separately. Measure a cold start, a continuous boundary and a restart within a shot. Compare frame hashes before encoding when possible, decoded frames and timestamps, then inspect motion, fine detail and cut boundaries. Describe any differences, even if the new path is faster.

Do not overwrite old checkpoints when changing model, precision or encode settings. Bump the pipeline identifier when compatibility changes. Keep existing output protected during interrupted writes and test recovery from a partial segment and an interrupted final publication.

## Privacy and licensing

Never commit credentials, model weights, job records, production footage or private paths. Strip logs and screenshots of machine and media details. Report security concerns privately to the maintainer before posting sensitive reproduction details. Contributions use the project's [Apache 2.0 license](LICENSE). Preserve attribution and identify upstream changes in modified files.
