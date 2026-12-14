# Visual Domain Randomization (`VisualDRCfg`) for Pixel-E2E Sim-to-Real

SpatialRT provides a GPU-vectorized **Visual Domain Randomization (`VisualDRCfg`)** subsystem designed for pixel-to-action end-to-end (`pixel-e2e`) RL, visuomotor imitation learning, and VLA post-training while preserving $O(1)$ static scene memory and zero overhead when disabled.

---

## Architecture & Design Guarantees

1. **Zero-Overhead Default Fast Path (`enabled=False`)**:
   When `visual_dr=None` (or `VisualDRCfg(enabled=False)`), `SplitSpaceSensor` and `GBufferSplitSpaceSensor` invoke the original unrandomized C ABI entrypoints (`spatialrt_cuda_render_lightfield_batch` / `spatialrt_cuda_render_gbuffer_batch`) with **0 extra VRAM** and **bit-for-bit identical FP16 outputs**.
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

# Asynchronous episode reset: only resample terminated environments [3, 17, 42]
sensor.reset(env_ids=torch.tensor([3, 17, 42], device="cuda:0"))

# Render policy observation while keeping uncorrupted geometric depth for privileged critics
obs_rgbd = sensor.render_from_isaac_states(base_pos, base_quat, dynamic_link_states_w=link_states)
policy_rgb = sensor.data.output["rgb"]
policy_depth = sensor.data.output["distance_to_image_plane"]
oracle_clean_depth = sensor.data.output["clean_depth"]
cam_K = sensor.data.intrinsic_matrices  # [4096, 3, 3] synchronized intrinsics
```

---

## Capability Boundaries

- **Static Capsule Radiance**: Because static scene probes store pre-baked global illumination (`sRGB + radial depth`), global photometric adjustments (exposure, white balance, contrast, hue/saturation) modulate the full frame uniformly, while 3D albedo/texture replacement and directional relighting apply specifically to dynamic links, movable distractors, and procedural tabletops without re-baking static architecture shadows.
- **Parameterized Depth Model**: The depth degradation pass models range deadzones, quadratic stereo disparity noise, silhouette discontinuity dropouts, and coarse speckle patches; material-dependent optical failures on transparent glass or mirror-specular static surfaces are not physically ray-traced in this pass.
- **Validation Scope**: Included `benchmarks/exp_pixel_e2e_visual_dr_ablation.py` evaluates **simulated closed-loop RGB-D visuomotor end-effector reaching** trained via online DAgger expert-velocity supervision across kinematic articulated links; contact-rich physical grasping, model-free RL policy optimization, and physical robot hardware deployment should be validated separately per target platform.
