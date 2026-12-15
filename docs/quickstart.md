<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Quickstart

This guide renders your first batch of RGB-D frames with SpatialRT. The CUDA examples need an NVIDIA GPU (`sm_80` or newer), PyTorch with CUDA, and the CUDA toolkit (`nvcc`). On macOS, the smoke test also supports native Metal with PyTorch and Xcode Command Line Tools. Neither backend needs a display server.

If you have not installed SpatialRT yet, see [Installation](installation.md).

## 1. Check your setup

```bash
spatialrt info                        # GPUs, SM versions, nvcc path
spatialrt smoke-test --num-envs 1024  # bake a demo capsule, render 1,024 worlds, print FPS
```

The first call compiles the SplitSpace kernels for your GPU (a second or two) and caches the binary in `$SPATIALRT_CACHE_DIR`.

On macOS, run:

```bash
spatialrt smoke-test --device metal
spatialrt smoke-test --device auto --num-envs 64
# Reuse a scene instead of baking it again:
spatialrt smoke-test --device metal --capsule /path/to/scene.npz
```

`auto` is the smoke-test default: Metal on macOS and CUDA elsewhere. The default
batch is 64 for Metal or 1,024 for CUDA. Metal bakes a small 32-pixel-face arena
on the CPU, then renders 128×128 RGB-D frames on the GPU; CUDA bakes 160-pixel
faces. Rendering throughput excludes baking. Metal reports its recommended
working-set budget, not peak allocation; PyTorch's MPS allocator does not track
this native backend. Results are synchronous CPU tensors backed by shared output
memory. Dynamic light-field and G-buffer sensors retain buffers up to the largest
batch rendered until `close()`, while refreshing input contents every frame.
Clone a returned frame if you need to retain it across later renders.

## 2. Render from Python

```python
import torch
from spatialrt import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    build_demo_arena_capsule,
)

# 1. Bake a 16-probe 360-degree RGB-D + 3D-ESDF arena capsule on the GPU
capsule_path = build_demo_arena_capsule("/tmp/demo_arena.npz", device="cuda:0")

# 2. Register the bodies that move (right-handed, meters)
meshes = DynamicMeshRegistry()
meshes.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.48, 0.12), name="target_cube")
meshes.add_cylinder_link(0.18, 0.45, color_rgb=(0.15, 0.75, 0.85), name="peer_robot")

# 3. One sensor renders all 4,096 worlds
cfg = SplitSpaceCameraCfg(capsule_path=capsule_path, width=128, height=128, fov_deg=78.0)
sensor = SplitSpaceSensor(cfg=cfg, num_envs=4096, device="cuda:0", dynamic_meshes=meshes)

# 4. Camera poses and link poses in, FP16 RGB-D out, all on the GPU
cam_pos = torch.zeros((4096, 3), device="cuda:0") + torch.tensor([-1.2, 0.0, 0.42], device="cuda:0")
cam_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda:0").expand(4096, 4)  # wxyz
link_poses = torch.zeros((4096, 2, 7), device="cuda:0")
link_poses[:, :, 3] = 1.0  # unit quaternion (qw = 1)

rgbd_f16 = sensor.render_from_isaac_states(cam_pos, cam_quat, dynamic_link_states_w=link_poses)  # [4096, 128, 128, 4]
clearance_m = sensor.query_esdf_clearance_m(cam_pos)                                              # distance to the nearest obstacle
```

Colors passed to the mesh registry are normalized sRGB by default. If you already
have linear albedo, pass `color_space="linear"` instead of decoding it again.
This applies to constant colors, vertex colors and all material modes. See the
[color input contract](color_management.md) for validation and migration details.

The same steps, plus a throughput sweep from 64 to 4,096 worlds, are in [`examples/quickstart.py`](../examples/quickstart.py):

```bash
python examples/quickstart.py
```

## 3. Next steps

- Plug SpatialRT into your simulator: [Simulator Adapters](adapters.md)
- Enable GPU-vectorized Visual DR for `pixel-e2e` training: [Visual Domain Randomization](visual_dr.md)
- Bake your own scene: [Scene Capsules](scene_capsules.md)
- Test policies on changed worlds: [SpatialWorld-Bench](spatialworld_bench.md)
- See how the operator works: [Architecture](architecture.md)
- More scripts: [Examples](../examples/README.md)
