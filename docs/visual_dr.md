<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Visual Domain Randomization (`VisualDRCfg`) for Pixel-E2E Sim-to-Real

Full color overrides now default to sRGB (`full_color_space="srgb"`). Set
`full_color_space="linear"` to preserve an existing linear sampling range.
See the [color input contract](color_management.md) for conversion and migration.

SpatialRT provides a GPU-vectorized **Visual Domain Randomization (`VisualDRCfg`)** subsystem designed for pixel-to-action end-to-end (`pixel-e2e`) RL, visuomotor imitation learning, and VLA post-training while preserving $O(1)$ static scene memory.

- **Default Off (`visual_dr=None`)**: **0% performance overhead** and **0 MiB extra VRAM** (bit-exact with the unrandomized fast path).
- **Full Visual DR Enabled**: Introduces a slight rendering throughput drop, but **adds only ~10% (`10.2%–10.6%`) to end-to-end closed-loop `pixel-e2e` training wall-clock time** while lifting unseen Sim-to-Real OOD visuomotor reaching accuracy from **`2.60%` to `88.28%`**.

---

## Architecture & Design Guarantees

1. **Zero-Overhead Default Fast Path (`enabled=False`)**:
   When `visual_dr=None` (or `VisualDRCfg(enabled=False)`), `SplitSpaceSensor` and `GBufferSplitSpaceSensor` invoke the unrandomized CUDA v4 fast path (`spatialrt_cuda_render_lightfield_v4_batch` / `spatialrt_cuda_render_gbuffer_v4_batch` with `NULL` DR tables and zero sensor post-pass launches) with **0 extra DR VRAM** and **bit-for-bit identical FP16 outputs**.
2. **Episode-Constant 3D Geometric & Material DR (`reset(env_ids)`)**:
   - **Per-Camera Mounting Extrinsics & Intrinsics (Mode B 360° LightField)**: Episode-constant camera mounting position/orientation jitter (`extrinsics_pos_jitter_m`, `extrinsics_rpy_jitter_deg`), horizontal `FOV` jitter (`fov_jitter_deg`), and principal-point jitter (`principal_point_jitter_px`), synchronized across dynamic triangle projection, spherical light-field ray generation, and procedural tabletop back-projection. Active camera intrinsics are exposed via `sensor.data.focal_px`, `sensor.data.principal_point_px`, `sensor.data.fov_deg`, and `sensor.data.intrinsic_matrices` (`[N_cams, 3, 3]`).
   - **Mode A Guard**: `GBufferSplitSpaceSensor` locks camera extrinsics/intrinsics to the pre-rendered 2D G-buffer viewpoint so foreground links never drift relative to the static background.
   - **Per-World Dynamic Link & Object Materials (`[N_worlds, L, 4]`)**: Supports multiplicative albedo tinting on multi-colored robot meshes (`link_tint_range`) alongside full uniform RGB color overrides on target/distractor links (`full_color_link_names` / `full_color_link_indices`), roughness jitter, and dynamic key-light direction jitter. Multi-camera rigs (`cams_per_world > 1`) share identical world-level 3D materials across all cameras in the same world.
   - **Zero-Texture-VRAM 3D Procedural Tabletop Families (`[N_worlds, 8]`)**: `DynamicMeshRegistry.add_procedural_tabletop(...)` enables 3D world-space multi-view-consistent randomization across 4 procedural tabletop families (`0`: multi-species wood planks, `1`: matte industrial ESD pad, `2`: anti-aliased 2-tone checkerboard, `3`: terrazzo/granite stone laminate).
3. **Decoupled Ground-Truth vs. Sensor-Degraded Observation Buffers**:
   Photometric randomization (exposure, white balance, brightness, contrast, neutral-preserving Rodrigues hue/saturation, gamma, radial vignetting, `3×3` optical defocus blur, photon shot + Gaussian readout noise) and parameterized stereo/structured-light depth degradation (min/max range clipping, $\sigma(z) = \sigma_0 + \sigma_2 z^2$ disparity error, `3×3` silhouette edge dropout, contiguous `7×7` speckle patch dropout, discrete depth quantization) execute in a **single fused CUDA kernel (`spatialrt_cuda_apply_sensor_dr_batch`)** writing into a dedicated `obs_rgbd` buffer:
   - **Policy observations**: `sensor.data.output["rgb"]`, `sensor.data.output["distance_to_image_plane"]`, `sensor.data.output["rgbd"]`
   - **Pristine ground truth (uncorrupted for privileged critics, rewards, and visibility oracles)**: `sensor.data.output["clean_rgb"]`, `sensor.data.output["clean_depth"]`, `sensor.data.output["clean_rgbd"]`
   - *Memory-sharing note*: When `visual_dr=None` or sensor post-DR (`enable_photometric_dr` / `enable_depth_dr`) is disabled, `clean_depth` and `distance_to_image_plane` alias the exact same read-only clamped tensor view (`+0 Bytes` extra GPU memory and zero duplicate clamp kernel launches compared to unrandomized `main`), and `sensor.data.fov_deg` / `intrinsic_matrices` remain `None` unless `visual_dr.enabled=True`.

---

## Quickstart

```python
import torch
from spatialrt import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor, VisualDRCfg

reg = DynamicMeshRegistry()
reg.add_procedural_tabletop(size_xy_m=(1.2, 1.4), z_top_m=0.0, name="work_tabletop")
reg.add_cylinder_link(0.05, 0.32, color_rgb=(0.82, 0.84, 0.88), name="robot_arm")
reg.add_box_link((0.08, 0.08, 0.08), color_rgb=(0.90, 0.22, 0.15), name="target_cube")

dr_cfg = VisualDRCfg.tabletop_manipulation_preset(
    seed=42,
    full_color_link_names=("target_cube",),
    include_depth_dr=True,
)

cfg = SplitSpaceCameraCfg(
    capsule_path="arena_capsule.npz",
    width=128,
    height=128,
    fov_deg=78.0,
    visual_dr=dr_cfg,
)
sensor = SplitSpaceSensor(cfg=cfg, num_envs=4096, device="cuda:0", dynamic_meshes=reg)

# Asynchronous episode reset: `env_ids` always indexes worlds [0, num_worlds).
# Unselected worlds keep their episode-constant parameters and ongoing per-camera noise frame sequence untouched.
# (For multi-camera rigs with `cams_per_world > 1`, pass `cam_ids=...` to reset individual camera streams.)
sensor.reset(env_ids=torch.tensor([3, 17, 42], device="cuda:0"))

# Render policy observation while keeping uncorrupted geometric depth for privileged critics
obs_rgbd = sensor.render_from_isaac_states(base_pos, base_quat, dynamic_link_states_w=link_states)
policy_rgb = sensor.data.output["rgb"]                        # Use this for pure-RGB pixel-e2e policies
policy_depth = sensor.data.output["distance_to_image_plane"]  # Degraded stereo/structured-light depth
oracle_clean_depth = sensor.data.output["clean_depth"]        # Uncorrupted geometric depth for critics/rewards
cam_K = sensor.data.intrinsic_matrices                        # [4096, 3, 3] synchronized intrinsics

# For indoor/outdoor RGB-D navigation, UAV flight, or legged locomotion (no tabletop mesh needed):
nav_dr = VisualDRCfg.navigation_rgbd_preset(seed=42, include_photometric_dr=True, include_depth_dr=True)
```

---

## Measured Overhead & Closed-Loop Pixel-E2E Validation

### 1. Practical End-to-End `Pixel-E2E` Training Overhead (~10%)

In coupled closed-loop `pixel-e2e` training (`256` parallel 11-link articulated worlds at `64×64` RGB-D with asynchronous per-episode resets, CNN+MLP forward/backward updates, and replay buffer writes), enabling **Full 3D + Photometric + Stereo Depth Visual DR** slows overall training by **only ~10%**:

| Platform | `No-DR` Training Time | `Full Visual DR` Training Time | **End-to-End Training Overhead** | Unseen Full-OOD Reaching Success |
| :--- | :---: | :---: | :---: | :---: |
| **`NVIDIA A800-SXM4-80GB`** (3 seeds × 900 steps) | `18.99 s` (`12,130 steps/s`) | `21.00 s` (`10,973 steps/s`) | **`+10.6%`** (`-9.5%` steps/s) | `2.60 ± 1.76%` → **`88.28 ± 1.59%`** |
| **`RTX 4060 Laptop GPU`** (900 steps, 1,024 eval eps) | `76.62 s` (`3,007 steps/s`) | `84.45 s` (`2,728 steps/s`) | **`+10.2%`** (`-9.3%` steps/s) | `2.83%` → **`87.50%`** |

### 2. Isolated Pure-Rendering Throughput Breakdown by DR Tier

When benchmarking raw camera rendering in isolation without neural network training updates:
- **Default Off (`visual_dr=None` / `enabled=False`)**: Near-lossless parity with unrandomized `main` (`-0.09%` static / `-0.13%` dynamic across 10 interleaved `AB/BA` pairs on `A800-SXM4-80GB`, `+0.000 MiB` extra PyTorch VRAM, bit-exact FP16 output).
- **3D Geometric & Material DR Only (`P0`)**: **`~1%` drop** on A800 (`-0.67%` on `11-Link 128×128 @ N=8,192` at `192.8K FPS`; `-1.33%` on `Static 80×80 @ N=65,535` at `637.3K FPS`), adding `< 5 MiB` parameter tables.
- **3D DR + Fast Single-Pass Photometric DR (`P0 + photo`, no `3×3` blur)**: **`~9%–11%` drop** on A800 (`-8.77%` dynamic at `177.1K FPS`; `-11.28%` static at `573.0K FPS`), allocating a dedicated `[N_cams, H, W, 4]` FP16 observation buffer so `clean_rgbd` stays untouched.
- **Full 3D + Dual-Buffer Photometric + `3×3` Blur & Stereo Depth Dropout (`P0 + P1`)**: **`~17%–21%` isolated render drop** on A800 (`-16.72%` on `11-Link 128×128 @ N=8,192`, still sustaining **`161.7K FPS`**; `-20.90%` on `Static 80×80 @ N=65,535`, sustaining **`510.9K FPS`**; `~-22%–24%` on `RTX 4060 Laptop`).
- **CUDA v4 Acceleration (RTX 4090, Tabletop + Arm `128×128 @ N=8,192`)**: Tile-shared `5×5` patch-grid caching and flat 1D scheduling in `k_apply_sensor_dr` alongside the CUDA v4 core kernels accelerate full Visual DR rendering from `402.3K` to **`576.8K FPS` (`1.43×`)** while reducing peak VRAM from `11.44 GB` to **`2.95 GB` (`3.9×`)** (`0.0000 mm` depth diff / `1e-6` RGB MAE vs pre-v4), and 3D-only DR runs at **`839.4K FPS`** (matching DR-off `837.9K FPS`).

### 3. Capability Boundaries & API Notes

- **Reset & Low-Level `render_raw_cuda` Semantics**:
  - `sensor.reset(env_ids=..., seed=...)` treats `env_ids` strictly as world indices in `[0, num_worlds)` (raising `IndexError` on out-of-range indices); pass `cam_ids=...` to reset specific camera streams in multi-camera rigs. Empty index sets are strict no-ops, and partial resets with or without `seed` never rewind or perturb unselected cameras' per-frame noise sequences.
  - Pure-RGB policies should read `sensor.data.output["rgb"]` after `render_from_isaac_states(...)`; low-level `render_raw_cuda(..., rgbd=False)` outputs raw 3D-rendered `uint8` RGB directly and skips the FP16 sensor post-DR pass.
- **Static Capsule Radiance**: Because static scene probes store pre-baked global illumination (`sRGB + radial depth`), global photometric adjustments (exposure, white balance, contrast, hue/saturation) modulate the full frame uniformly, while 3D albedo/texture replacement and directional relighting apply specifically to dynamic links, movable distractors, and procedural tabletops without re-baking static architecture shadows.
- **Parameterized Depth Model**: The depth degradation pass models range deadzones, quadratic stereo disparity noise, silhouette discontinuity dropouts, and coarse speckle patches; material-dependent optical failures on transparent glass or mirror-specular static surfaces are not physically ray-traced in this pass.
- **Validation Scope**: Included `benchmarks/exp_pixel_e2e_visual_dr_ablation.py` evaluates **simulated closed-loop RGB-D visuomotor end-effector reaching** trained via online DAgger expert-velocity supervision across kinematic articulated links; contact-rich physical grasping, model-free RL policy optimization, and physical robot hardware deployment should be validated separately per target platform.
