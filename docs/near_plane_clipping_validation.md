<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Near-plane clipping fix

Validated on 2026-12-15 on native Metal (Apple M4 Pro) and CUDA (NVIDIA H100).

Triangles intersecting the 1.2 cm near plane now retain their visible portion.
The previous implementation discarded the entire triangle if any vertex was at
or behind that plane. The fix applies to dynamic geometry in both the G-buffer
and light-field compositors.

## Implementation

Projected vertices behind the near plane retain homogeneous screen numerators
instead of sentinel coordinates. This supports vertices behind the eye or at
zero forward depth without dividing by zero, and retains the 32-byte vertex
scratch layout. CUDA's randomized camera principal point is included in these
numerators.

The binning kernel clips each triangle to the near half-space, obtaining zero,
three, or four polygon vertices. A quad becomes two fan triangles. Tile entries
encode the original triangle ID and the fan piece; the rasterizer reconstructs
only the clipped pieces. Intersections use canonical edge order and interpolate
vertex colors while preserving the procedural-material tag. Fully visible
triangles retain their original projected vertices. Screen bounds are clamped
before integer conversion.

No new global scratch allocation or public API is required. A clipped quad can
consume two tile entries, so the existing 4,096-entry tile-capacity limit still
applies. The separate LF depth and overflow issues from the previous quality
report are outside this fix.

## Results

| Original near-plane reproduction | Before | After, Metal | After, CUDA |
| --- | ---: | ---: | ---: |
| Missing reference foreground pixels | 8,046 / 8,046 | 0 | 0 |
| Silhouette IoU | 0 | 1.0 | 1.0 |
| Whole-image depth MAE | 6,297.04 mm | 0.03988 mm | 0.03987 mm |
| Maximum depth error | 9,734.18 mm | 0.13459 mm | 0.13459 mm |
| Gate | Fail | Pass | Pass |

The independent reference intersects the original triangles with rays; it does
not copy the shader's clipping algorithm.

Four new integration tests cover 55 configurations per backend, including both
windings, one/two outside vertices, negative/zero forward depth, vertices exactly
on the plane, fully hidden/visible and degenerate triangles, shared edges,
background occlusion, camera/link transforms, and the oak material tag. Both
RGB-D and uint8 RGB outputs are checked through both compositors.

- Full suite on CUDA: **16 passed, 7 skipped**.
- Full suite on Metal: **15 passed, 8 skipped**.
- A triangle moving from fully behind the camera through the near plane to fully
  visible: **96/96 frames pass on each backend**. Worst frame depth MAE is
  0.05354 mm; maximum pixel depth error is 0.48459 mm.
- All five ordinary geometry cases and the 96-frame moving-occlusion sequence
  retain their quality passes. All five Metal static images are bit-exact with
  the pre-fix images. Four CUDA static images are exact; the 100-box scene changes
  one silhouette pixel. Its >20 mm error count changes from two to three pixels
  out of 12,288, with IoU 0.99706; this boundary variation is not hidden by the
  aggregate pass.
- Ruff formatting/checks and `git diff --check` pass.

## Performance check on unaffected geometry

Before/after shader sources were loaded into separate renderer contexts using
the same current native host library. Tests use 64 cameras at 128×128, three
alternating rounds, 12 warmups and 60 timed synchronous calls per round. Scene
creation, baking and MuJoCo physics are excluded. All three output comparisons
are bit-exact.

| Render path | Before median | After median |
| --- | ---: | ---: |
| Dynamic LF | 1.580 ms | 1.606 ms |
| G-buffer | 0.512 ms | 0.483 ms |
| MuJoCo render adapter | 1.607 ms | 1.594 ms |

These small timing changes do not establish a general speedup. Raw samples and
the comparison driver are retained under `outputs/near_clip_fix/`.

## Reproduce and inspect

```bash
python -m unittest discover -s tests -v
python -m benchmarks.validate_near_clip_motion --backend metal --out outputs/near_clip_fix/metal
python -m benchmarks.validate_render_quality --backend metal --out outputs/near_clip_fix/metal --frames 96
```

Use `--backend cuda:0 --out outputs/near_clip_fix/cuda` on the CUDA machine.
The broader quality command still records failures for unrelated LF/overflow
cases; inspect the individual `near_plane_crossing` result.

Server artifacts:

```text
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/near_clip_fix/near_plane_before_after.png
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/near_clip_fix/metal/near_plane_crossing.png
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/near_clip_fix/metal/near_clip_motion.mp4
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/near_clip_fix/comparison.json
```

The before/after figure shows original GPU output above and repaired output
below, with an independent RGB reference and depth-error heatmaps. White in the
depth panels means the far background is masked; white in the error panels
means at least 1 mm error. Mac copies use the prefix
`/Users/pingrui/SpatialRT/outputs/near_clip_fix/` and retain the `metal/` subfolder.
Artifacts are gitignored; regression tests, the motion validator and this report
are repository files.
