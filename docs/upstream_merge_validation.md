<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA v4 and Metal integration validation

Validated on 2026-12-15 after merging upstream `main` at
`5a60058f2c97fb695c91cd1cb6b8d1ceb1d96663` into the Metal/clipping/color branch.
The upstream CUDA v4 architecture and license requirements are retained.

## Integration changes

- Port near-plane clipping and perspective-correct RGB to both CUDA v4
  compositors, while retaining the fixes in legacy CUDA and Metal.
- Keep v4's precomputed triangle planes and early inverse-depth rejection.
  Planes carry `RGB/z`; the winning depth recovers RGB with one reciprocal.
- Allocate tile capacity for up to two clipped pieces per triangle. The compact
  index format supports at most 32,768 original triangles; larger meshes use
  int32 indices. Tests cover the 32,768/32,769 boundary in both compositors.
- Normalize the v4 key/fill directions from the same constants as legacy CUDA,
  Metal and the independent lighting reference. Incorrect precomputed directions
  caused absolute-color regression failures for glossy near-plane geometry.
- Resolve dynamic depth ties within approximately two parts per million by
  lower encoded triangle ID. This avoids different coplanar colors caused by
  atomic bin order or FP32 roundoff. Background occlusion remains strict.
  Tests cover both primitive orders, repeated draws and a genuinely nearer
  surface separated by 0.1 mm at one meter.
- Keep Metal's simulator-state entrypoint on CPU pose conversion and native
  Metal rendering, rather than inheriting CUDA-only camera preparation.
- Add the upstream license headers to new files and run the full CPU test suite
  in the Python 3.10/3.12 GitHub Actions workflow.

## Results

| Check | Result |
| --- | --- |
| Merged branch, H100 CUDA, `python -m pytest` | 37 passed, 7 platform skips; 362 subtests passed |
| Merged branch, M4 Pro Metal, unittest discovery | 32 passed, 12 platform skips |
| Unmodified upstream `5a60058`, H100 unittest discovery | 15 passed |
| CLI smoke test, CUDA before and after merge | Passed: RGB-D output and ESDF query |
| CLI smoke test, Metal after merge | Completed: RGB-D output and ESDF query |
| Near-plane, vertex-color and absolute-color regressions | Passed on CUDA and Metal |
| New/legacy CUDA 6-DoF and multi-view G-buffer parity | Passed without relaxing upstream thresholds |
| Python compileall and `git diff --check` | Passed |
| Ruff on changed integration Python/test files | Passed |

The native color tests include 128 absolute-color configurations and 96
sRGB/linear representation-equivalence configurations per backend. The upstream
tests also cover the 65,535-camera boundary, Visual DR, strided simulator states,
nadir camera orientation, texture pitch and multi-view G-buffers.

Full-repository `ruff check .` still reports 43 existing findings: 40 are present
in upstream, and the other three are existing lazy Metal exports from the branch
being merged. Comparing both parents found no new lint findings. This report
does not claim the entire repository is lint-clean or hosted CI has completed.

## Scope

This validates the integration and the tested rendering contracts. It does not
re-run or resolve the previously documented LF reprojection and tile-overflow
stress failures. The coplanar tie policy is a floating-point rendering rule,
not physical blending or a universal guarantee for arbitrary overlapping meshes.
Smoke-test throughput is not a controlled performance comparison.

Local logs are in the ignored `outputs/pr8_merge/` directory:

- `cuda_pytest.log`
- `metal/metal_tests.log`
- `upstream_tests.log`
- `cuda_smoke.log`, `upstream_smoke.log`, `metal/metal_smoke.log`
- `ruff_comparison.json`
