<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>Photorealistic embodied interaction at a million FPS, without a graphics pipeline</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">Website</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">Paper</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 💬&nbsp;<a href="https://discord.gg/b6hfTtGtDU"><b>Discord</b></a> &nbsp;&nbsp; 🟢&nbsp;<a href="#community"><b>WeChat / 微信群</b></a> &nbsp;&nbsp; 🔥&nbsp;<a href="ascend_npu/README.md">Huawei Ascend NPU</a> &nbsp;&nbsp; 🟥&nbsp;<a href="rocm_hip/README.md">ROCm/HIP (Mode-B)</a> &nbsp;&nbsp; 📝&nbsp;<a href="https://www.spatialrt.com/blog/ascend-npu/">Ascend Blog</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">Documentation</a> &nbsp;&nbsp; 🌏&nbsp;<a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://discord.gg/b6hfTtGtDU"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-Join%20SpatialRT%20Community-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>&nbsp;&nbsp;
  <a href="#community"><img alt="WeChat Group" src="https://img.shields.io/badge/WeChat-扫码加入微信技术交流群-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>
</p>

## 🔥 Latest news

- [2026/12] 🟥 **AMD ROCm/HIP Mode-B Backend Merged (PR #7) — Up to 464.6K FPS on MI300X:** Special thanks to [**@alexhegit**](https://github.com/alexhegit) ([PR #7](https://github.com/xkqin/SpatialRT/pull/7)) for contributing the standalone, explicit-import **ROCm/HIP** Mode-B backend in [`rocm_hip/`](rocm_hip/README.md) with zero impact on the default CUDA build! Qualified on **AMD Instinct MI300X (`gfx942`)** (**464,610 FPS** pooled median on the `B=1024`, `128×128`, 12-link FP16 RGB-D proxy; **472,124 FPS** at non-square `160×120`, 100-iter flat memory) and **AMD Instinct MI210 (`gfx90a`)** (**101,006 FPS** controlled same-HEAD anchor), featuring normalized shared-edge crack-free rasterization and fail-closed batch validation. Follow our [Hardware Backend Qualification Standard](docs/backend_qualification_guide.md) to help scale ROCm/HIP and more chips to full L2–L4 rendering & RL parity!
- [2026/12] 📖 **Official Bilingual Usage & Qualification Guides Published (EN / 中文):** Added two comprehensive engineering guides in `docs/` and on [spatialrt.com/docs](https://spatialrt.com/docs/):
  - **[Offline Probe Placement & High-Quality Baking Guide](docs/probe_placement_and_baking_guide.md)** ([中文版](docs/probe_placement_and_baking_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=baking-guide)): 7 artifact root-cause diagnostics, parallax & Nyquist angular-resolution formulas, 3 production-proven offline placement algorithms (tabletop `P=1` + `≤4 cm` micro-tessellation, 72-building `3 cm` ESDF + `1.6× Z` 3D FPS, 63-corridor Poisson-disk + mesh-free `64×64` depth auto-push-out), automated Off-Probe PSNR/SSIM Bake QA Gate, and a drop-in AI Coding Agent prompt template.
  - **[New-Hardware Backend Qualification & Acceptance Standard](docs/backend_qualification_guide.md)** ([中文版](docs/backend_qualification_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=qualification)): L1–L4 acceptance tiers, public Hugging Face capsule & policy checkpoint manifests, standardized 3-process pooled rendering & stability protocols, and closed-loop RL + visual-causality verification gates.
- [2026/12] 🚀 **CUDA v4 Architecture — Up to 2.6× Faster & 7× Lower Scratch VRAM (131K Dynamic Worlds on 1× RTX 4090):** Rebuilt the general 6-DoF Mode-B, Mode-A, and Visual DR pipeline with split FP16 depth + `RGBA8` layered textures, L2-aware chunking, fused GPU Isaac state prep (zero nadir gimbal lock), flat 1D grids (`>65,535` worlds), and shared-memory DR caching. On a single RTX 4090: **2.79M FPS** (`80×80` 6-DoF, `2.63×`), **930K FPS** (`128×128` moving 6-DoF + 12-link robot, `1.70×`–`1.88×`, **`7×` less scratch VRAM**, scaling to **131,072 dynamic worlds in 16.8 GB**), **2.89M FPS** Mode-A (`1.41×`), and **+43%** faster full Visual DR — see [Architecture](docs/architecture.md).
- [2026/12] ⚡ **Community PR #5 Merged — Up to +39% Faster CUDA LightField Rendering:** Special thanks to [**@TATP-233**](https://github.com/TATP-233) ([PR #5](https://github.com/xkqin/SpatialRT/pull/5)) for accelerating Mode-B spherical light-field rendering by **+26%–39%** (pushing single-A800 static throughput to **889K FPS**) via adaptive tile-grouped probe reuse and `RGBA8` hardware texture sampling! **Community PRs across kernels, simulator adapters, and new chip backends are warmly welcome!**
- [2026/12] 🎨 **Visual Domain Randomization (`VisualDRCfg`) for Pixel-E2E Training:** Native GPU-vectorized 3D camera extrinsics/intrinsics, dynamic object & tabletop materials, and photometric/RGB-D sensor noise with clean ground-truth buffer isolation. Disabled by default (`0%` overhead); enabling full Visual DR adds only **~10%** end-to-end training overhead — see [Visual DR Guide](docs/visual_dr.md).
- [2026/12] 🚨🔥 **BREAKING — SpatialRT Now Runs Natively on Huawei Ascend NPUs (`910B2 / 910C`)!** We shipped a standalone pure-AscendC (`dav-c220-vec`) backend in [`ascend_npu/`](ascend_npu/) (**zero RT cores, zero rasterizers, zero hardware TMUs, zero Vulkan/OpenGL**): **2,050,669 FPS** Mode-A real-UE5 static (`80×80 @ 65,535` worlds, **87.55 dB PSNR** / **0.0002 mm** depth MAE vs NVIDIA A800), **21,531 FPS** Mode-B 360° LightField + 12-Link PBR Robot + Shadow (**62.96 dB PSNR**), plus **1920×1080 (2×2-SSAA)** and **1280×720 (`S=1024` 24MP/probe 360° Free-Viewpoint)** Ultra-HD rendering!
  - 💡 **Open Architectural Claim (*Call for Community PRs / MRs!*):** On Huawei Ascend 910B2 (64 GB HBM2e @ 1.6 TB/s), the **48 AIV (Vector) cores** rendering `10.7K–40.4K+` dynamic RGB-D FPS (`10×` more than a 7B VLA digests per second) are **physically decoupled on silicon from the 24 AIC (Cube) cores** executing 7B BF16 matrix multiplies (`~320+ TFLOPS`) — imposing **near-zero compute preemption** on policy training, whereas NVIDIA GPUs (e.g. 24 GB RTX 4090) share and contend for the **exact same SMs** between rendering and Tensor Core training. **We hypothesize that Huawei Ascend + SpatialRT can match or even outperform NVIDIA GPUs per card in coupled end-to-end Embodied VLA / World-Model Online RL!** Read our **[Engineering Blog & Software-TMU Deep Dive](https://www.spatialrt.com/blog/ascend-npu/)** ([中文版](docs/blog_ascend_npu_zh.md)), run [`bench_aiv_aic_concurrent_verify.py`](ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py), and **submit a PR/MR to verify!**
- [2026/12] 🎉 **SpatialRT v0.1.0 & Technical Report ([arXiv:2612.14607](https://arxiv.org/abs/2612.14607)) Released:** Pure-CUDA SplitSpace operator, Scene Capsule bakers, 3D-ESDF tools, and drop-in adapters for Isaac Lab, RoboLab, MuJoCo, AirSim, OpenFlyV2, and Unreal Engine 5.8.2.

## 💡 Overview

SpatialRT turns the physics state of thousands of parallel worlds into photorealistic RGB-D for embodied reinforcement learning, on one GPU, without Vulkan, OpenGL or RT cores.

Physics engines already step thousands of worlds on one GPU; the cameras are what hold training back. Graphics pipelines copy the scene for every environment, and they do not start at all on datacenter GPUs without RT cores (A100, A800, H100, H800). SpatialRT has no graphics pipeline. Its operator, **SplitSpace**, bakes the static world once into a Scene Capsule that every environment shares, and draws the robots, objects and other agents on top of it in the same CUDA kernels.

## ✨ Highlights

- ⚙️ **No graphics pipeline (NVIDIA CUDA + AMD ROCm/HIP + Huawei Ascend NPU).** Pure CUDA C++ (`csrc/`) on NVIDIA datacenter (`A100/A800/H100/H800`) and RTX GPUs, standalone **AMD ROCm/HIP** Mode-B backend ([`rocm_hip/`](rocm_hip/README.md), qualified on MI300X & MI210), **plus** a standalone pure-AscendC (`dav-c220-vec`) backend ([`ascend_npu/`](ascend_npu/)) on **Huawei Ascend 910B / 910C** with a hand-crafted 256-lane SIMD software TMU.
- 🌍 **One scene, every world.** A read-only Scene Capsule, baked in 2 to 6 seconds, is shared by all environments on the GPU.
- 📈 **Scale.** Up to 131,072 dynamic 6-DoF robot worlds on one 24 GB RTX 4090 (930K FPS dynamic 128×128, 2.79M FPS 6-DoF 80×80, 2.89M FPS Mode-A); 40,960 articulated 256×256 robot worlds on one A800; 893K FPS on 48 A800 GPUs at 97.4% weak scaling.
- 🔌 **Two-line drop-in.** Swap the RTX cameras of an Isaac Lab or RoboLab task for SplitSpace. FP16 RGB-D stays in GPU memory.
- 🤖 **Many agents.** K agents per world see one another; N worlds render in one batch.
- 🎨 **Visual DR.** 3D camera, material and RGB-D sensor randomization with clean ground-truth buffers (`0%` cost when off, ~`10%` training overhead when on).
- 🧭 **Spatial tools.** Exact-EDT 3D-ESDF clearance and swept-ray collision; `WorldMutator` adds obstacles, closes doors and moves furniture, then rolls back deterministically.

## 🧩 Supported simulators

| Simulator | Entry point |
| :--- | :--- |
| 🦾 NVIDIA Isaac Lab 2.2 / 2.3 (PhysX), 3.0 (Newton / Warp), NVlabs RoboLab | `attach_spatialrt_to_robolab_env` |
| 🦿 MuJoCo / MJX | `attach_spatialrt_to_mujoco` |
| 🚁 AirSim quadrotors | `AirSimBatchedQuadrotorEnv` |
| 🛩️ OpenFlyV2 (AeroBrain-1B) | `OpenFlyV2SplitSpaceAdapter` |
| 🎮 Unreal Engine 5.8.2 (capsule baking, live zero-shot evaluation) | `bake_capsule_from_ue5`, `SpatialRTUEDaemon` |
| 🧱 Any physics engine that gives link poses as a tensor | `SplitSpaceSensor` |

Options and launch flags for each are in [Simulator Adapters](docs/adapters.md).

## 📦 Install

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT
pip install -e .

spatialrt info                        # GPUs and nvcc
spatialrt smoke-test --num-envs 1024  # bake a demo scene, render 1,024 worlds, print FPS
```

The kernels compile for your GPU on first use. For clusters without `nvcc`, Docker and CMake builds, see [Installation](docs/installation.md).

## 🔌 Two lines in an existing task

Launch the Isaac Lab or RoboLab task with `--headless` (no `--enable_cameras`), then:

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. take the RTX cameras out
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. render with SplitSpace
```

## 📚 Documentation

- 🧭 [Offline Probe Placement & High-Quality Baking Guide](docs/probe_placement_and_baking_guide.md) ([简体中文](docs/probe_placement_and_baking_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=baking-guide))
- ✅ [New-Hardware Backend Qualification & Acceptance Standard](docs/backend_qualification_guide.md) ([简体中文](docs/backend_qualification_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=qualification))
- 🟥 [AMD ROCm/HIP Backend (`rocm_hip/`, Mode-B)](rocm_hip/README.md)
- 🔥 [Huawei Ascend NPU Backend (`ascend_npu/`)](ascend_npu/README.md) · [Ascend Porting & Software-TMU Changelog](docs/ascend_npu.md) · [Blog & AIV∥AIC RL Claim](https://www.spatialrt.com/blog/ascend-npu/)
- 🛠️ [Installation](docs/installation.md)
- 🚀 [Quickstart](docs/quickstart.md)
- 🧩 [Simulator Adapters](docs/adapters.md)
- 🎨 [Visual Domain Randomization (`VisualDRCfg`)](docs/visual_dr.md)
- 🧊 [Scene Capsules](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [Architecture](docs/architecture.md)
- 🧪 [Examples](examples/README.md)

<a id="community"></a>

## 💬 Join the Community

Connect directly with the SpatialRT authors and community engineers — ask questions, share benchmarks, discuss simulator adapters & new GPU/NPU ports, or team up on Embodied VLA / RL experiments:

<div align="center">
<table>
  <tr>
    <th align="center" width="320">💬 Discord (Global Community)</th>
    <th align="center" width="320">🟢 WeChat Group (微信技术交流群)</th>
  </tr>
  <tr>
    <td align="center">
      <br>
      <a href="https://discord.gg/b6hfTtGtDU">
        <img alt="Join SpatialRT Discord" src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white">
      </a>
      <br><br>
      <b><a href="https://discord.gg/b6hfTtGtDU">discord.gg/b6hfTtGtDU</a></b>
      <br><br>
      <sub>Real-time Q&amp;A, simulator integration help, Ascend / Metal / ROCm kernel ports, and Embodied RL discussions.</sub>
      <br><br>
    </td>
    <td align="center">
      <img src="docs/assets/community/wechat_qr.png" alt="SpatialRT WeChat Group QR Code" width="164">
      <br>
      <sub>Scan with WeChat to join the group.<br>(微信扫码进群；若二维码满员或过期，请通过 Discord 或 Issue 提醒我们更新)</sub>
    </td>
  </tr>
</table>
</div>

## 🤝 Contributing

🙌 **Especially Wanted Right Now — Verify AIV ∥ AIC Embodied RL on Huawei Ascend!** Run [`ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py`](ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py) or couple `SplitSpaceAscendSensor` with your `torch_npu` / MindSpore PPO, GRPO, or 7B VLA loop and open a Pull Request! New simulator adapters, scene bakers, benchmarks, and ports to additional accelerators (AMD ROCm, Cambricon MLU, Hygon DCU, Moore Threads, MetaX, Apple Metal) are also warmly welcome — see the [contributing guide](.github/CONTRIBUTING.md).

🐛 Questions and bug reports go to [GitHub Issues](https://github.com/xkqin/SpatialRT/issues).

## 📝 Citation

If SpatialRT helps your research, please cite:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Li, Zhen and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[Apache License 2.0](LICENSE)
