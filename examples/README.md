<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Examples

Run them from the repository root after `pip install -e .`.

| Script | What it shows |
| :--- | :--- |
| [`quickstart.py`](quickstart.py) | Bake a demo capsule, render RGB-D, query the 3D-ESDF, sweep throughput from 64 to 4,096 worlds. No assets needed. |
| [`simulators/isaaclab_robolab.py`](simulators/isaaclab_robolab.py) | The two-line drop-in for an Isaac Lab or RoboLab task. Launch with `--headless` only. |
| [`simulators/mujoco_visual_rl.py`](simulators/mujoco_visual_rl.py) | Batched visual RL on MuJoCo, no OpenGL or EGL context. Needs `pip install -e ".[mujoco]"`. |
| [`simulators/airsim_multi_agent.py`](simulators/airsim_multi_agent.py) | Several quadrotors per world that see one another, rendered in one batch. |
| [`simulators/openflyv2_group_rollout.py`](simulators/openflyv2_group_rollout.py) | Group rollouts under the OpenFlyV2 25 m protocol, for Flow-GRPO or EG-FPO. |
| [`simulators/ue5_zero_shot_eval.py`](simulators/ue5_zero_shot_eval.py) | Evaluate a trained policy in a live, headless Unreal Engine 5.8.2. Needs a packaged UE project with [the plugin](../csrc/ue5_plugin/README.md). |

```bash
python examples/quickstart.py
python examples/simulators/airsim_multi_agent.py
```

Benchmarks live in [`benchmarks/`](../benchmarks).
