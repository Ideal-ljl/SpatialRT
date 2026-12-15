<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Render quality and visual control validation

Follow-up: the dynamic-triangle near-plane failure below has now been fixed on
Metal and CUDA. See [near-plane clipping validation](near_plane_clipping_validation.md)
for the change and new results. This document preserves the original measurements;
its LF, overflow and other limitations remain separate findings.

A subsequent [color validation](color_validation.md) fixes perspective vertex
color interpolation and the shaded-material test's display-RGB/linear-albedo
input mismatch. It improves that test's colors but does not establish MuJoCo
photometric parity. Original measurements below are retained for comparison.

Validated on 2026-12-15, branch `test/pr-4-metal`, base commit `cdb6641`, with the
uncommitted Metal buffer/CLI changes described in
[the performance report](metal_buffer_reuse_validation.md).

**The quality suite does not pass overall.** Ordinary dynamic geometry and the
simple G-buffer visual control baseline pass. Light-field depth, partial
near-plane clipping, tile overflow, and complex-scene RGB repeatability have
failures. Material/shadow checks also expose approximation limits. No renderer
fixes were made as part of this validation.

## Reference and acceptance criteria

- Apple M4 Pro, macOS 26.4, Python 3.12.16, PyTorch 2.15.0, MuJoCo 4.1.0;
  NVIDIA H100, Linux, PyTorch 2.8.0+cu128 for CUDA checks.
- Independent NumPy float64 ray/box and ray/triangle intersections, plus an
  analytic sphere, check planar depth and silhouettes. MuJoCo's OpenGL renderer
  cross-checks the projection and two box scenes on the Mac.
- Main image size: 128×96, horizontal FOV 74°. Tile overload: 64×48. Light-field
  capsule: 25 probes, 96×96 pixels per cubemap face. Unlit meshes isolate geometry
  from differences in lighting. The sphere reference is analytic, so edge error
  includes mesh tessellation error.
- Before running: fewer than 1% of pixels may exceed 20 mm depth error;
  silhouette IoU must exceed 0.98; unlit RGB MAE must be below 1/255;
  stable-surface temporal residual P95 must stay below 20 mm. Frozen images must
  be bit-exact. These are validation gates for these fixtures, not application
  requirements or a fidelity guarantee.
- Temporal residual is `abs((actual[t]-actual[t-1])-(reference[t]-reference[t-1]))`
  on reference surfaces with small depth changes and no local depth edge. The
  reported worst value is the maximum of each frame pair's P95, not the global
  P95 of the video. The moving-box mask excludes background pixels.
- Scripts preserve failures in JSON; successful process exit means the suite
  completed. It does **not** mean all quality gates passed.

## Geometry, visibility, and independent OpenGL reference

Metal and CUDA produced the same measurements in the ordinary geometry cases.
Depth MAE includes the entire image; foreground interior P95 avoids diluting
error with the constant background.

| Case | Depth MAE (mm) | Foreground interior P95 (mm) | Silhouette IoU | Result |
| --- | ---: | ---: | ---: | --- |
| Two boxes with mutual occlusion | 0.0092 | 0.1953 | 1.0000 | Pass |
| Thin geometry: widths 5, 10, 20, 50 mm | 0.0019 | 0.1953 | 1.0000 | Pass |
| Rotated boxes | 0.0574 | 0.9320 | 1.0000 | Pass |
| 100 small boxes | 1.3244 | 0.3905 | 0.9980 | Pass, with edge outliers |
| Sphere with 9,024 triangles | 5.3335 | 0.8191 | 0.9934 | Pass, with edge outliers |
| Triangle crossing the near plane | 6,297.0 | No surviving foreground | 0.0000 | **Fail** |

The dense boxes have two >20 mm edge pixels and an 8.02 m maximum error; the
sphere has eight such pixels and an 8.11 m maximum. Aggregate passes do not
erase these silhouette outliers. The thin-object test samples only one pose and
resolution; it cannot establish universal subpixel visibility.

Against MuJoCo OpenGL, the two box scenes have silhouette IoU 1.0 and maximum
depth differences of 0.245 mm and 1.072 mm. The unlit RGB MAEs are 0.00153 and
0.00149. MuJoCo reported unavailable `ARB_clip_control` for its requested depth
mode; the independent analytic reference remains the primary depth check.

The near-plane fixture expects 8,046 visible pixels; all are missing on both
backends. Both shaders discard a triangle when **any** vertex lies at or behind
1.2 cm, instead of clipping the visible portion. See
[`splitspace_kernels.metal`](../csrc/splitspace_kernels.metal) and
[`splitspace_kernels.cu`](../csrc/splitspace_kernels.cu).

## Motion, probe transitions, and capacity

- A simple frozen box scene: 120 repeated renders per backend, zero changes.
- Moving camera, fast box rotation, occlusion and disocclusion: all 96 frames
  pass on both backends; average depth MAE 0.0263 mm, worst stable-foreground
  temporal residual P95 1.800 mm.
- Light-field camera path: x from −2.3 to +2.3 m, y = −2.3 m, z = 1.35 m,
  looking at (0, 2, 0.7). The camera remains outside the room's solid objects.
  All 96 frames fail the combined gates on both backends. Metal's mean depth MAE
  is **137.57 mm**; CUDA's is **141.75 mm**. Metal's worst frame (93) has
  **1.492 m** whole-image depth MAE. The worst pair, frames 94→95, has temporal
  residual P95 **6.005 m** on Metal and **5.986 m** on CUDA. Mean RGB MAE is
  approximately 0.01773. These results apply to this capsule and path.
- Visual inspection of the paired video confirms blurred/warped floor texture
  and noisy depths at pillars and wall/sky boundaries. At 3.75–3.875 seconds,
  the nearby pillar remains visible in RGB while its depth mixes near and far
  values. Numeric depth errors cannot be inferred from RGB appearance alone.
- Capacity sweep: one 3,000-triangle control and 40 orderings of 5,001
  overlapping triangles, eight renders each, on each backend. The control
  passes. Above the 4,096-triangle tile capacity, **21/40 Metal orderings** and
  **10/40 CUDA orderings** fail. There are 88/320 and 70/320 reference-failing
  overflow frames respectively. Repeat differences reach all **3,072 pixels**;
  worst whole-image depth MAE is 4.255 m. Which orderings fail varies with GPU
  scheduling. This is a local tile capacity issue: a 9,024-triangle sphere can
  pass because its triangles are distributed across tiles.

![Depth error through the camera path](../outputs/render_quality/quality_over_time.png)

## Cross-backend agreement and buffer-change attribution

The six-array parity suite covers static LF, dynamic LF with oak/contact shadow,
two cameras per world, a 12-link G-buffer scene in RGB-D and uint8 RGB, and
137×99 OpenGL-convention cameras. The capsule SHA-256 matched between machines:
`5ad8cbdde503441e4299d0f20e66937aceb6a82a2f3c948fb9c26c6a2a40a37f`.
G-buffer inputs are deterministic and identical on both machines, so LF errors
are not inherited by the compositor test.

| Case | RGB PSNR (dB) | Depth MAE (mm) | Depth P99 (mm) | Pixels differing >20 mm |
| --- | ---: | ---: | ---: | ---: |
| Static LF | 99.34 | 97.325 | 4,742.43 | 4.08% |
| Dynamic LF + oak + shadow | 38.47 | 97.321 | 4,742.43 | 4.08% |
| Two cameras per world | 39.05 | 99.964 | 4,695.23 | 5.30% |
| G-buffer, 12 links, RGB-D | 61.27 | <0.0001 | 0 | 0% |
| Odd 137×99 / OpenGL convention | 46.24 | 208.342 | 5,400.88 | 9.33% |

G-buffer maximum depth difference is 1.953 mm. Its uint8 RGB PSNR is 61.12 dB,
with a maximum channel difference of 28/255. LF depth agreement is unacceptable
under the declared 20 mm check despite good RGB scores. A root-cause fix for LF
depth selection is still required; backend agreement alone would also not prove
physical correctness.

The pre-optimization Metal library `212ecb561170` and current library
`181a4403d9f7` reproduce identical LF arrays in these four LF cases. Thus the
observed LF cross-backend discrepancy already exists with the old native
buffer implementation.

The complex G-buffer case does **not** have universal bitwise RGB repeatability.
Old/new depth is identical, but RGB changes at a few overlapping-mesh pixels.
Three independent scene constructions per library reproduce variation in both:
up to 20 RGB-D pixels with the old library and 7 with the current library;
uint8 RGB varies at up to 10 and 21 pixels respectively, by at most 28/255.
This establishes pre-existing variation, not equivalence for every scene.
Overlapping/coplanar triangle tie handling is a candidate to investigate; the
cause was not isolated here. The earlier 12-case buffer benchmark's exact-match
claim remains limited to those cases.

## Materials and contact shadows

Unlit, diffuse, glossy and procedural oak modes all produce finite output and
identical depth; switching material changes 713 visible object pixels in the
fixture. These property checks pass on both backends.

The shaded OpenGL comparison has RGB MAE 0.05043 and PSNR 16.80 dB. Its geometry
passes, but lighting, BRDF and tone mapping differ; **photometric equivalence is
not established**, and the JSON marks `rgb_threshold_applies: false`.

Contact shadows darken 2,013 pixels in the small-box fixture, never brighten a
pixel, and preserve depth exactly. Translating the caster changes 4,549 shadow
pixels. However, increasing its width fivefold leaves shadow attenuation
unchanged on all 27,247 common background pixels (including 1,661 darkened
pixels). A single link produces no contact shadow. The shader uses a fixed
pose-based footprint and skips link 0. It therefore cannot be treated as a
general physically accurate object shadow.

## Visual closed-loop baseline

Seed 20261215; 30 randomized scenes per task, each run with Metal G-buffer and
independent ray rendering: **120 episodes total**. The controller receives only
RGB-D. MuJoCo state is used for camera placement, physical integration and
evaluation. A sphere robot has radius 0.08 m; physics runs at 100 Hz, control at
10 Hz, with `implicitfast` and explicit finite-state/velocity guards. Success
requires a stop, no contact, and final true clearance between 0.15 and 0.60 m.

| Task | Metal success | Reference success | Collisions, both renderers | Mean true clearance |
| --- | ---: | ---: | ---: | ---: |
| Red-target visual servo / approach | 30/30 | 30/30 | 0 | 0.37865 m |
| Frontal depth stop, obstacle widths 5–400 mm | 30/30 | 30/30 | 0 | 0.32963 m |

Paired success disagreements and final clearance differences are zero. Metal's
clearance ranges are 0.3556–0.4011 m and 0.2467–0.3528 m respectively. Videos
show the target centering/growing during approach and a thin obstacle remaining
visible before stopping.

This is a procedural, simple-controller G-buffer baseline. It does not measure
trained-policy reward, grasp success, static LF control robustness, or sim-to-real
transfer. No trained checkpoint was available; the user selected this baseline.

## Artifacts and reproduction

New reusable validation scripts:

- [`validate_render_quality.py`](../benchmarks/validate_render_quality.py)
- [`validate_material_shadow.py`](../benchmarks/validate_material_shadow.py)
- [`validate_visual_closed_loop.py`](../benchmarks/validate_visual_closed_loop.py)
- [`validate_backend_parity.py`](../benchmarks/validate_backend_parity.py)

Install the project's `media`, `mujoco` extras plus `imageio` and
`imageio-ffmpeg` in the validation environment. From the checkout on the Mac:

```bash
.venv/bin/python -m benchmarks.validate_render_quality --backend metal --out outputs/render_quality --frames 96
.venv/bin/python -m benchmarks.validate_render_quality --backend metal --capacity-sweep --out outputs/render_quality/capacity
.venv/bin/python -m benchmarks.validate_material_shadow --backend metal --out outputs/render_quality/material_shadow
.venv/bin/python -m benchmarks.validate_visual_closed_loop --episodes 30 --seed 20261215
.venv/bin/python -m benchmarks.validate_backend_parity --backend metal --out outputs/render_quality/metal_parity.npz --work-dir outputs/parity_check
```

On CUDA, run quality, capacity and shadow commands with `--backend cuda:0` and
separate output directories. Run parity with `--backend cuda`, then compare:

```bash
python -m benchmarks.validate_backend_parity \
  --compare outputs/render_quality/cuda_parity.npz outputs/render_quality/metal/metal_parity.npz \
  --report outputs/render_quality/backend_parity.json
```

Raw images, repeated-frame NPZs, episode traces, JSON and logs are retained under
`outputs/render_quality/`. Mac results are copied to `metal/`, CUDA to `cuda/`.
The output directory is gitignored; source and this report can be committed,
while raw artifacts must be copied separately if needed elsewhere.

Useful local artifacts:

- [Main Metal metrics](../outputs/render_quality/metal/quality.json),
  [CUDA metrics](../outputs/render_quality/cuda/quality.json),
  [cross-backend metrics](../outputs/render_quality/backend_parity.json)
- [Capacity sweep](../outputs/render_quality/metal/capacity/capacity_sweep.json),
  [material/shadow checks](../outputs/render_quality/metal/material_shadow/material_shadow.json),
  [closed-loop episodes](../outputs/render_quality/metal/tasks/closed_loop.json)
- [Probe RGB/depth/reference/error video](../outputs/render_quality/metal/probe_transition.mp4),
  [moving occlusion video](../outputs/render_quality/metal/moving_occlusion.mp4)
- [Target approach](../outputs/render_quality/metal/tasks/target_approach_00_metal.mp4),
  [thin-obstacle stop](../outputs/render_quality/metal/tasks/obstacle_stop_00_metal.mp4)
- [Four-scenario showcase](../outputs/render_quality/metal/demos/metal_mujoco_showcase.mp4)

All four existing demonstrations were regenerated with the current code:
standalone LF, live G-buffer composition, MuJoCo rigid bodies, and an articulated
arm. Each has 96 frames at 24 fps. Decode/frame-count/content/motion checks pass,
and sampled frames were visually inspected. These checks establish functioning
demos; their quality limits are documented by the reference comparisons above.
