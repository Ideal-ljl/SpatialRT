<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Metal CLI and dynamic buffer validation

Validated on 2026-12-15 against `test/pr-4-metal` at `cdb6641`.

## Changes

- `spatialrt smoke-test` supports `--device metal`, `--device auto` (the default),
  and explicit CUDA devices. Auto selects native Metal on macOS and CUDA elsewhere.
  Metal uses CPU tensors for baking and poses, synchronous native Metal rendering,
  and reports the recommended Metal working-set budget instead of CUDA memory.
- The default camera batch is 64 for Metal and 1,024 for CUDA. Metal's smoke
  capsule has 32-pixel cubemap faces; CUDA retains 160-pixel faces. Both render at
  128×128. `--capsule` reuses an existing scene and skips baking.
- Dynamic light-field and G-buffer rendering reuse input and scratch Metal
  buffers, growing them only when needed. Inputs are copied into those buffers
  every call so in-place edits to meshes, backgrounds, poses, and cameras still
  take effect. Tile counters are cleared for each active batch.
- RGB and RGB-D have separate persistent output bindings. Python output arrays
  are page-aligned and padded, allowing the GPU to write directly into the memory
  exposed by the returned CPU tensor. Unaligned C ABI output retains copy-back.
- Native buffer capacity is retained until renderer destruction or `close()`.
  Returned frames share output storage; use `clone()` to keep a previous frame.

## Correctness

- Apple M4 Pro: 11 tests passed; 8 CUDA-only tests skipped.
- Linux / NVIDIA H100: 12 tests passed; 7 Metal-only tests skipped.
- New regressions cover batch growth/shrinkage, multi-camera worlds, RGB/RGB-D
  switching, camera and object movement, mutable probe/background data, background
  selection, dynamic/static path switching, and unaligned output copy-back.
- Both `metal` and `auto` CLI paths render successfully without CUDA calls on Mac.
  Default `auto` completed a fresh CPU bake and a 64-camera Metal smoke run.
  Server `auto` completed a fresh CUDA bake and an 8-camera H100 smoke run.
- All 12 old/new benchmark configurations below produced identical RGB-D bit
  patterns, checked by viewing FP16 output as `uint16`.
- Ruff and `git diff --check` passed.

These checks cover the buffer optimization's tested scenes. The subsequent
[render-quality and visual-control validation](render_quality_validation.md)
found failures in light-field depth, near-plane clipping, tile overflow, and
complex-scene RGB repeatability. Performance and limited exact-match results
should not be read as a general rendering-quality pass.

## Performance

Device: Apple M4 Pro; macOS 26.4 arm64; PyTorch 2.15.0. Resolution: 128×128.
The two native libraries run in separate spawned processes because Objective-C
class names are process-global. Only one process renders at a time. Each case
uses three rounds, 12 warmups before each measured block, and 60 timed render
calls per round; old/new order alternates between rounds. The table reports
median latency and aggregate camera frames per second (FPS).

Timings include Python pose conversion, native uploads, GPU computation,
synchronous completion, and output readback. They exclude offline scene baking,
sensor creation, MuJoCo physics stepping, and G-buffer background generation.
These are render-throughput measurements for the existing procedural benchmark
scenes, not full simulation-step throughput or a universal speedup guarantee.

| Render path | Batch | Before (ms) | After (ms) | Before FPS | After FPS | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dynamic light-field | 1 | 0.755 | 0.521 | 1,325 | 1,918 | 1.45× |
| Dynamic light-field | 16 | 2.121 | 0.897 | 7,542 | 17,840 | 2.37× |
| Dynamic light-field | 64 | 6.710 | 1.661 | 9,538 | 38,525 | 4.04× |
| Dynamic light-field | 128 | 9.581 | 2.646 | 13,360 | 48,379 | 3.62× |
| G-buffer | 1 | 0.242 | 0.187 | 4,132 | 5,339 | 1.29× |
| G-buffer | 16 | 0.954 | 0.298 | 16,774 | 53,635 | 3.20× |
| G-buffer | 64 | 4.517 | 0.761 | 14,167 | 84,075 | 5.93× |
| G-buffer | 128 | 8.151 | 1.046 | 15,703 | 122,312 | 7.79× |
| MuJoCo adapter | 1 | 0.625 | 0.369 | 1,599 | 2,710 | 1.69× |
| MuJoCo adapter | 16 | 1.911 | 0.845 | 8,374 | 18,943 | 2.26× |
| MuJoCo adapter | 64 | 6.661 | 1.685 | 9,608 | 37,983 | 3.95× |
| MuJoCo adapter | 128 | 9.828 | 2.605 | 13,024 | 49,137 | 3.77× |

## Reproduce

From `~/SpatialRT` on the test Mac:

```bash
.venv/bin/python -m spatialrt.cli smoke-test --device metal
.venv/bin/python -m spatialrt.cli smoke-test --device auto
.venv/bin/python -m pytest
.venv/bin/python -m benchmarks.benchmark_metal_buffer_reuse \
  --baseline-library "$PWD/spatialrt/build/metal/libspatialrt_metal_212ecb561170.dylib" \
  --output outputs/codex_metal_followup/comparison.json
```

The baseline library was compiled before changes. Its source backup remains in
`~/SpatialRT/outputs/codex_metal_followup/baseline_source/` on the Mac. The measured
optimized library is `libspatialrt_metal_181a4403d9f7.dylib`.

Raw samples and smoke logs are retained on the Mac in
`~/SpatialRT/outputs/codex_metal_followup/`; copies are in the server checkout at
`outputs/metal_buffer_reuse/`. The comparison script is
[`benchmarks/benchmark_metal_buffer_reuse.py`](../benchmarks/benchmark_metal_buffer_reuse.py).
