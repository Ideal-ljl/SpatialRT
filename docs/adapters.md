<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulator Adaptation Guide

SpatialRT decouples **contact dynamics** (computed by your preferred physics solver: `GPU-PhysX 5`, `Newton / Warp`, `MuJoCo / MJX`, `Chaos`, or `AirSim 6-DoF`) from **photorealistic visual & geometric synthesis** (`SplitSpace` pure-CUDA 4-kernel operator). Any simulator that exposes rigid-body or articulated link poses $\mathbf{T}_t \in \mathbb{R}^{N \times L \times 7}$ can be upgraded to million-FPS photorealistic RGB-D in **2 to 5 lines of Python**.

---

## 1. NVIDIA Isaac Lab (`2.2 / 2.3` PhysX & `3.0` Newton/Warp) & NVlabs RoboLab

SpatialRT provides a battle-tested **2-line drop-in adapter** (`spatialrt.adapters.robolab`) that:
1. Strips Omniverse RTX `CameraCfg` / `TiledCameraCfg` entries from `env_cfg` before environment creation so `InteractiveScene` boots with **0 MB RTX VRAM overhead** (and runs natively on non-RTX `A100 / A800 / H100 / H800` GPUs without `--enable_cameras`);
2. Scans the live OpenUSD stage (`/World/envs/env_0`) once at startup to extract articulated CAD meshes (`UsdGeom.Mesh`, `UsdGeom.Subset` multi-material parts, `faceVarying` CAD NURBS normals, UV textures with 4-pixel margin bleeding, and `UsdGeom.Cube / Cylinder` primitives);
3. Automatically detects and heals cross-version differences between **Isaac Lab 2.2/2.3** (`PhysX`, `wxyz` quaternions, link-frame `body_state_w`) and **Isaac Lab 3.0** (`Newton / Warp`, `xyzw` quaternions, `body_link_pos_w` vs. COM principal-axis `body_com_state_w`, and fixed-base upside-down root-pose spawns);
4. Registers drop-in `SplitSpaceSensor` instances directly into `env.scene.sensors[cam_name]` (`cam.data.output["rgb"]` and `cam.data.output["distance_to_image_plane"]`).

### Pattern A: 2-Line Drop-In Replacement (Recommended for RoboLab & Any Existing Task)
```python
import gymnasium as gym
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

# Line 1: Strip RTX cameras BEFORE gym.make() (launch script with `--headless` ONLY, NO `--enable_cameras`!)
extracted_cams = strip_rtx_cameras_from_env_cfg(env_cfg)
env = gym.make(task_name, cfg=env_cfg)

# Line 2: Auto-extract USD robot/object meshes, auto-bake backdrop capsule, and hook env.step()
rig = attach_spatialrt_to_robolab_env(env.unwrapped, extracted_cams, width=128, height=128)

obs, info = env.reset()
# Every env.step(action) now populates obs["image_obs"][cam_name] ([N, H, W, 3] FP16)
# and env.unwrapped.scene.sensors[cam_name].data.output["rgb" | "distance_to_image_plane"]!
```

### Pattern B: `ManagerBasedRLEnv` Custom `ObservationTermCfg` (e.g., `robot_lab` Rough Locomotion)
```python
from isaaclab.managers import ObservationTermCfg as ObsTerm
from spatialrt import SplitSpaceCameraCfg, SplitSpaceSensor

def spatialrt_rgbd_obs(env, capsule_path: str, width: int = 64, height: int = 64):
    if not hasattr(env, "_spatialrt_cam"):
        cfg = SplitSpaceCameraCfg(capsule_path=capsule_path, width=width, height=height, offset_pos=(0.28, 0.0, 0.12))
        env._spatialrt_cam = SplitSpaceSensor(cfg=cfg, num_envs=env.num_envs, device=env.device)
    robot = env.scene["robot"]
    rgbd = env._spatialrt_cam.render_from_isaac_states(
        base_pos_w=robot.data.root_state_w[:, 0:3],
        base_quat_wxyz=robot.data.root_state_w[:, 3:7],
        env_origins=env.scene.env_origins,
    )
    return rgbd.float().permute(0, 3, 1, 2).contiguous()  # [N, 4, H, W]
```

---

## 2. MuJoCo (`mujoco >= 3.1`) & MJX

MuJoCo and MJX deliver fast multi-joint contact dynamics, but visual RL in MuJoCo is traditionally bottlenecked by single-threaded OpenGL/EGL/OSMesa context switching or MJX's simplified ray-caster. `attach_spatialrt_to_mujoco` extracts all dynamic body geometries directly from `mjModel` and renders batched `(N, H, W, 4)` photorealistic RGB-D directly from `mjData.xpos / mjData.xquat` (or MJX GPU arrays) with **zero EGL/OpenGL contexts**:

```python
import mujoco
from spatialrt import attach_spatialrt_to_mujoco, build_demo_arena_capsule

mj_model = mujoco.MjModel.from_xml_path("franka_tabletop.xml")
mj_datas = [mujoco.MjData(mj_model) for _ in range(256)]
for d in mj_datas:
    mujoco.mj_forward(mj_model, d)

capsule_path = build_demo_arena_capsule("/tmp/mujoco_arena.npz")

# 1-line attach: automatically parses mjGEOM_MESH / BOX / CYLINDER / CAPSULE / SPHERE from mj_model
bridge = attach_spatialrt_to_mujoco(
    mj_model,
    capsule_path=capsule_path,
    num_envs=256,
    width=128,
    height=128,
    mount_body_name="hand",
    offset_pos=(0.04, 0.0, 0.06),
)

# Renders [256, 128, 128, 4] FP16 RGB-D on CUDA in < 0.3 ms!
rgbd_batch = bridge.render_mjdata_batch(mj_datas)
```

---

## 3. Unreal Engine 5.8.2 (`Nanite` + `Lumen` + `Chaos`)

SpatialRT integrates with Unreal Engine 5.8.2 at two stages via `csrc/ue5_plugin/SpatialRTRLBatch.inl` and `spatialrt.adapters.ue5_daemon`:

1. **Offline Scene Capsule Baking (2–6 seconds per zone)**:
   ```python
   import numpy as np
   from spatialrt import SpatialRTUEDaemon, bake_capsule_from_ue5

   daemon = SpatialRTUEDaemon(worker_id=0, gpu_slot=0, ue_binary="/path/to/PackagedUE5Binary")
   daemon.launch_process()
   daemon.wait_ready()

   probes_m = np.array([[0.0, 0.0, 1.5], [2.5, 0.0, 1.5], [0.0, 2.5, 1.5]], dtype=np.float32)
   bake_capsule_from_ue5(daemon, probes_m, out_capsule_path="ue5_lumen_room.npz", face_res=256)
   daemon.close()
   ```
2. **Closed-Loop Zero-Shot Sim-to-Engine Deployment**:
   Policies trained purely in `SplitSpaceSensor` on non-RTX A800 GPUs can be evaluated zero-shot inside live UE 5.8.2 (`use_lumen=True, shadows=True`) via `RLBatchShmClient` over `/dev/shm` `mmap`. See [`examples/simulators/ue5_zero_shot_eval.py`](../examples/simulators/ue5_zero_shot_eval.py).

---

## 4. AirSim & Multi-UAV Swarms ($N \times K$ 3D Mutual Occlusion)

`AirSimBatchedQuadrotorEnv` runs $N \times K$ vectorized 6-DoF quadrotor cascade flight controllers (attitude/rate loop, quadratic drag, Dryden turbulence, vertical rotor downwash, and swept-segment Exact-EDT 3D-ESDF collision) entirely in PyTorch CUDA, fused with a single `SplitSpaceSensor` launch (`cams_per_world = K`) so every UAV perceives all $K-1$ peers with millimeter $1/z$ depth occlusion:

```python
import torch
from spatialrt import AirSimBatchedQuadrotorEnv, build_demo_arena_capsule

cap = build_demo_arena_capsule("/tmp/aerial_canyon.npz")
env = AirSimBatchedQuadrotorEnv(capsule_path=cap, num_envs=512, num_agents_per_world=4, width=128, height=128)

rgbd = env.reset()  # [2048, 128, 128, 4] FP16 RGB-D (512 worlds x 4 mutually visible UAVs)
cmd = torch.zeros((512, 4, 4), device="cuda:0")
cmd[..., 0] = 2.0   # 2.0 m/s forward velocity command
rgbd, collided, info = env.step(cmd)
```

---

## 5. Official OpenFlyV2 (`AeroBrain-1B` Flow-Matching VLN & `Flow-GRPO` / `EG-FPO`)

`OpenFlyV2SplitSpaceAdapter` implements the exact `25.0 m` urban aerial VLN coordinate & action contract (`(dx_fwd, dy_left, dz_up, dyaw_rad)` in body frame + continuous swept-segment 3D-ESDF collision + dense ESDF-shaped group rewards), turning 1B-parameter VLA online RL rollouts from an 85% UE5 graphics bottleneck into `< 0.6%` of training wall-clock time:

```python
import torch
from spatialrt import OpenFlyV2SplitSpaceAdapter, build_demo_arena_capsule

cap = build_demo_arena_capsule("/tmp/urban_capsule.npz")
adapter = OpenFlyV2SplitSpaceAdapter(capsule_path=cap, num_envs=256)

obs = adapter.reset(
    start_pos_m=torch.zeros((256, 3), device="cuda:0") + torch.tensor([0.0, 0.0, 1.5], device="cuda:0"),
    start_yaw_rad=torch.zeros((256,), device="cuda:0"),
    goal_pos_m=torch.zeros((256, 3), device="cuda:0") + torch.tensor([4.0, 1.0, 1.5], device="cuda:0"),
)
delta_action = torch.tensor([[0.5, 0.0, 0.0, 0.0]], device="cuda:0").expand(256, 4)
obs, reward, done, metrics = adapter.step(delta_action)
```

---

## 6. Adapting Any Custom Physics Engine (Newton, Warp, Brax, Genesis, PyBullet)

To connect **any** custom physics solver to SpatialRT:
1. Register each articulated link or rigid object mesh once in right-handed meters (`+X fwd, +Y left, +Z up`) via `DynamicMeshRegistry` (or `load_urdf_dynamic_links("robot.urdf")`).
2. Pass your solver's link pose tensor `link_states_w` (`[N_worlds, L, 7]` float32 on CUDA: `x_m, y_m, z_m, qw, qx, qy, qz`) and camera mount pose `(base_pos_w, base_quat_wxyz)` (`[N_worlds * K, 3]`, `[N_worlds * K, 4]`) to `sensor.render_from_isaac_states(...)`:

```python
from spatialrt import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor, load_urdf_dynamic_links

reg = load_urdf_dynamic_links("my_robot.urdf")
cfg = SplitSpaceCameraCfg(capsule_path="scene.npz", width=128, height=128, fov_deg=78.0, cams_per_world=1)
sensor = SplitSpaceSensor(cfg=cfg, num_envs=4096, device="cuda:0", dynamic_meshes=reg)

# Inside your RL step loop (zero CPU-GPU copies!):
rgbd_f16 = sensor.render_from_isaac_states(
    base_pos_w=cam_mount_pos_w,            # [4096, 3] meters, float32 CUDA
    base_quat_wxyz=cam_mount_quat_wxyz,    # [4096, 4] (qw, qx, qy, qz), float32 CUDA
    dynamic_link_states_w=link_poses_w,    # [4096, L, 7] meters + wxyz, float32 CUDA
)
```
