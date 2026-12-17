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

<p align="center"><b>无需图形管线、百万帧级的逼真具身交互引擎</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">网站</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">论文</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 🟢&nbsp;<a href="#community"><b>微信交流群</b></a> &nbsp;&nbsp; 💬&nbsp;<a href="https://discord.gg/b6hfTtGtDU"><b>Discord</b></a> &nbsp;&nbsp; 🔥&nbsp;<a href="ascend_npu/README_zh.md">华为昇腾 NPU</a> &nbsp;&nbsp; 🟥&nbsp;<a href="rocm_hip/README.md">ROCm/HIP（Mode-B）</a> &nbsp;&nbsp; 📝&nbsp;<a href="https://www.spatialrt.com/blog/ascend-npu/?lang=zh">昇腾技术博客</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">文档</a> &nbsp;&nbsp; 🌍&nbsp;<a href="README.md">English</a>
</p>

<p align="center">
  <a href="#community"><img alt="微信技术交流群" src="https://img.shields.io/badge/WeChat-扫码加入微信技术交流群-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>&nbsp;&nbsp;
  <a href="https://discord.gg/b6hfTtGtDU"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-加入%20Discord%20社区-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>
</p>

## 🔥 最新动态

- [2026/12] 🟥 **正式合入 AMD ROCm/HIP Mode-B 后端（PR #7）—— MI300X 实测 46.46 万 FPS：** 特别感谢社区贡献者 [**@alexhegit**](https://github.com/alexhegit)（[PR #7](https://github.com/xkqin/SpatialRT/pull/7)）在独立目录 [`rocm_hip/`](rocm_hip/README.md) 贡献显式导入的 **AMD ROCm/HIP** Mode-B 后端，对默认 CUDA 构建零侵入！已在 **AMD Instinct MI300X（`gfx942`）** 完成验收（`B=1024`、`128×128` 12 连杆 FP16 RGB-D 标准代理三进程池化中位 **464,610 FPS**；非方形 `160×120` 达 **472,124 FPS**、100 轮显存严格平坦）以及 **MI210（`gfx90a`）**（同 HEAD 对照 **101,006 FPS**），并完整对齐归一化共享边无裂缝光栅与越界零分配校验。欢迎社区参照[新硬件后端适配与验收标准](docs/backend_qualification_guide_zh.md)共同推进 ROCm/HIP 与更多国产/异构芯片向 L2–L4 全量渲染与 RL 闭环演进！
- [2026/12] 📖 **正式发布官方中英文使用与适配验收指南（GitHub & 官网文档同步上线）：**
  - **[离线探针采样点构造与高质量烘焙指南](docs/probe_placement_and_baking_guide_zh.md)**（[English](docs/probe_placement_and_baking_guide.md) · [在线文档](https://spatialrt.com/docs/?p=baking-guide-zh)）：系统梳理 7 大常见画质劣化根因、视差比例与奈奎斯特角分辨率公式、三套经生产验证的离线采样点构造算法（桌面 `P=1` + `≤4 cm` 微三角细分、72 栋室内 `3 cm` ESDF + `1.6× Z` 加权 3D FPS、63 条室外大走廊泊松盘 + 零先验网格 `64×64` 深度自动推离）、Off-Probe `PSNR/SSIM` 自动质检门及 AI Coding Agent 即插即用规范模板。
  - **[新硬件后端适配与验收标准](docs/backend_qualification_guide_zh.md)**（[English](docs/backend_qualification_guide.md) · [在线文档](https://spatialrt.com/docs/?p=qualification-zh)）：明确 L1–L4 分级达标线、Hugging Face 公开场景胶囊与预训练权重拉取清单、三进程池化吞吐/稳定性/CUDA 像素对齐渲染测试协议，以及闭环 RL 训练与视觉因果消融验收标准。
- [2026/12] 🚀 **CUDA v4 架构升级 —— 通用 6-DoF 提速最高 2.6×、显存最高省 7×（单卡 RTX 4090 跑通 13.1 万动态世界）：** 全面升级通用 6-DoF Mode-B、Mode-A 与 Visual DR 算子，引入 FP16 深度 + `RGBA8` 分层纹理拆分、L2 感知动态分块、GPU 融合位姿/连杆预处理（消除天底万向节死锁）、1D 扁平网格（突破 `65,535` 路并发上限）与共享内存 DR 加速。单张 RTX 4090 实测：`80×80` 6-DoF 达 **279 万 FPS**（**2.63×**），`128×128` 6-DoF 动态 12 连杆达 **93 万 FPS**（**1.70×–1.88×**、临时显存降至 **1/7**，24 GB 单卡直跑 **131,072 并发动态世界**仅占 16.8 GB），Mode-A 达 **289 万 FPS**（**1.41×**），全开 Visual DR 提速 **+43%**，详见[架构文档](docs/architecture.md)。
- [2026/12] ⚡ **合入社区 PR #5 — CUDA 光场渲染再提速最高 +39%：** 非常感谢社区开发者 [**@TATP-233**](https://github.com/TATP-233) 提交的 [PR #5](https://github.com/xkqin/SpatialRT/pull/5)，通过自适应跨 Tile 探针复用与 `RGBA8` 硬件纹理采样，将 Mode-B 全景光场渲染吞吐进一步提升 **+26%–39%**（单卡 A800 静态冲至 **88.9 万 FPS**）！**热烈欢迎更多社区伙伴积极提交核心算子优化、仿真器适配与新芯片后端 PR！**
- [2026/12] 🎨 **新增面向 Pixel-E2E 训练的视觉域随机化（`VisualDRCfg`）：** 原生支持 3D 相机内外参、动态物体/桌面材质与光度及 RGB-D 深度传感器噪声随机化，并保留干净几何真值缓冲。默认关闭 `0%` 开销，开启后端到端训练耗时仅增加约 **10%**，详见[视觉域随机化指南](docs/visual_dr.md)。
- [2026/12] 🚨🔥 **爆炸新闻 — SpatialRT 正式原生适配华为昇腾 NPU（`Ascend 910B2 / 910C`）！** 我们在独立目录 [`ascend_npu/`](ascend_npu/README_zh.md) 中开源了从零编写的纯 Ascend C（`dav-c220-vec`）算子后端（**0 光追核、0 硬件光栅器、0 硬件纹理单元 TMU、0 Vulkan/OpenGL 驱动**）：单张昇腾 910B2 实测 **65,535 并发世界** 真实 UE5 Mode-A 静态峰值达 **2,050,669 FPS**（与英伟达 A800 像素级一致，**PSNR 87.55 dB**、深度误差 **0.0002 mm**），Mode-B 360° 全景光场 + 12 连杆 PBR 机器人 + 接触阴影达 **21,531 FPS**（**PSNR 62.96 dB**，较首版提速 **16.1×**），并原生解锁 **`1920×1080`（2×2-SSAA 超采样）与 `1280×720`（`S=1024` 单探针 2400 万像素 360° 自由视角）** 超高清城市多无人机动态渲染！
  - 💡 **重磅抛砖引玉 Claim（诚邀全社区提交 PR / MR 验证！）：** **用华为昇腾卡 + SpatialRT 做端到端具身大模型（7B VLA / 世界模型）在线强化学习（RL），单卡综合训练表现非常非常有可能比英伟达卡还要好！** 原因在于 **AIV / AIC 物理分核不抢算力**：7B 大模型每秒本来就只能消化几百~几千帧画面，910B2 的 **48 颗 AIV 向量核**每秒产出 **1.07 万 ~ 4.04 万帧**动态画面早已完全溢出，且在物理硅片上**完全独立于跑大模型矩阵乘的 24 颗 AIC（Cube）矩阵核（~320+ TFLOPS BF16）**——AIV 旁路异步渲染几乎零抢占大模型训练算力，再配 **64 GB HBM2e（`1.6 TB/s`）** 大显存；而 RTX 4090（仅 24 GB 显存）或 A800 的渲染与 Tensor Core 训练必须争抢**同一个 SM 核**！详见 **[手搓软件 TMU 攻坚日志与抛砖引玉技术博客](docs/blog_ascend_npu_zh.md)**（[在线视频交互版](https://www.spatialrt.com/blog/ascend-npu/?lang=zh)），欢迎运行 [`bench_aiv_aic_concurrent_verify.py`](ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py) 并积极提交 PR / MR 验证！
- [2026/12] 🎉 **SpatialRT v0.1.0 开源发布 & 技术报告上线（[arXiv:2612.14607](https://arxiv.org/abs/2612.14607)）：** 纯 CUDA SplitSpace 算子、场景胶囊烘焙器、3D-ESDF 工具，以及 Isaac Lab、RoboLab、MuJoCo、AirSim、OpenFlyV2 和 Unreal Engine 5.8.2 适配器。

## 💡 概述

SpatialRT 把成千上万个并行世界的物理状态直接变成逼真的 RGB-D 画面，供具身强化学习使用：一张 GPU 就够，不需要 Vulkan、OpenGL，也不需要 RT Core。

物理引擎早已能在一张 GPU 上同时推进成千上万个世界，拖慢训练的是相机。图形管线要给每个环境复制一份场景，而且在没有 RT Core 的数据中心卡（A100、A800、H100、H800）上根本起不来。SpatialRT 不用图形管线：它的算子 **SplitSpace** 把静态世界一次烘焙成所有环境共享的场景胶囊，再在同一组 CUDA kernel 里把机器人、物体和其他智能体画上去。

## ✨ 亮点

- ⚙️ **没有图形管线（支持 NVIDIA CUDA、AMD ROCm/HIP 与华为昇腾 NPU）。** 纯 CUDA C++（`csrc/`）支持无 RT Core 数据中心卡（A100/A800/H100/H800）与 RTX 卡；独立 **AMD ROCm/HIP** Mode-B 后端（[`rocm_hip/`](rocm_hip/README.md)）已通过 MI300X 与 MI210 验收；同时提供完全独立的纯 Ascend C（`dav-c220-vec`）手搓软纹理算子后端（[`ascend_npu/`](ascend_npu/README_zh.md)），原生跑在 **华为昇腾 910B / 910C** 上。
- 🌍 **一个场景，所有世界共用。** 只读的场景胶囊烘焙只要 2 到 6 秒，整张卡上所有环境共享。
- 📈 **规模。** 单张 24 GB RTX 4090 最高支持 131,072 个 6-DoF 动态机器人并发世界（128×128 动态 93 万 FPS，80×80 6-DoF 279 万 FPS，Mode-A 289 万 FPS）；单张 A800 支持 40,960 个 256×256 关节机器人并发世界；48 张 A800 合计 89.3 万 FPS，弱扩展效率 97.4%。
- 🔌 **两行接入。** 把 Isaac Lab 或 RoboLab 任务里的 RTX 相机换成 SplitSpace，FP16 RGB-D 一直留在显存里。
- 🤖 **多智能体。** 每个世界 K 个智能体互相可见，N 个世界一批算完。
- 🎨 **视觉域随机化。** 内置 3D 相机、材质与 RGB-D 传感器退化，保留干净真值缓冲（默认关闭 0 开销，开启训练开销约 10%）。
- 🧭 **空间工具。** Exact-EDT 3D-ESDF 净空查询与扫掠射线碰撞；`WorldMutator` 能加障碍、关门、挪家具，再确定性地回滚。

## 🧩 支持的仿真器

| 仿真器 | 入口 |
| :--- | :--- |
| 🦾 NVIDIA Isaac Lab 2.2 / 2.3（PhysX）、3.0（Newton / Warp）、NVlabs RoboLab | `attach_spatialrt_to_robolab_env` |
| 🦿 MuJoCo / MJX | `attach_spatialrt_to_mujoco` |
| 🚁 AirSim 四旋翼 | `AirSimBatchedQuadrotorEnv` |
| 🛩️ OpenFlyV2（AeroBrain-1B） | `OpenFlyV2SplitSpaceAdapter` |
| 🎮 Unreal Engine 5.8.2（烘焙场景胶囊、实时引擎零样本评测） | `bake_capsule_from_ue5`、`SpatialRTUEDaemon` |
| 🧱 其他任何能以张量给出连杆位姿的物理引擎 | `SplitSpaceSensor` |

各自的参数和启动选项见[仿真器适配](docs/adapters.md)。

## 📦 安装

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT
pip install -e .

spatialrt info                        # 查看 GPU 和 nvcc
spatialrt smoke-test --num-envs 1024  # 烘焙示例场景，渲染 1,024 个世界并测速
```

CUDA kernel 在第一次调用时按你的 GPU 自动编译。集群节点没有 `nvcc`、要用 Docker 或 CMake 构建，见[安装](docs/installation.md)。

## 🔌 两行接入现有任务

只加 `--headless` 启动 Isaac Lab 或 RoboLab 任务（不要加 `--enable_cameras`），然后：

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. 拿掉 RTX 相机
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. 改用 SplitSpace 渲染
```

## 📚 文档

- 🧭 [离线探针采样点构造与高质量烘焙指南](docs/probe_placement_and_baking_guide_zh.md)（[English](docs/probe_placement_and_baking_guide.md) · [在线文档](https://spatialrt.com/docs/?p=baking-guide-zh)）
- ✅ [新硬件后端适配与验收标准](docs/backend_qualification_guide_zh.md)（[English](docs/backend_qualification_guide.md) · [在线文档](https://spatialrt.com/docs/?p=qualification-zh)）
- 🟥 [AMD ROCm/HIP 后端（`rocm_hip/`，Mode-B）](rocm_hip/README.md)
- 🔥 [华为昇腾 NPU 原生算子指南 (`ascend_npu/`)](ascend_npu/README_zh.md) · [手搓软件 TMU 攻坚日志与抛砖引玉博客](docs/blog_ascend_npu_zh.md) · [在线视频交互博客](https://www.spatialrt.com/blog/ascend-npu/?lang=zh)
- 🛠️ [安装](docs/installation.md)
- 🚀 [快速上手](docs/quickstart.md)
- 🧩 [仿真器适配](docs/adapters.md)
- 🎨 [视觉域随机化（`VisualDRCfg`）](docs/visual_dr.md)
- 🧊 [场景胶囊](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [架构](docs/architecture.md)
- 🧪 [示例](examples/README.md)

<a id="community"></a>

## 💬 加入社区

欢迎加入 SpatialRT 官方微信技术交流群与 Discord 社区，与作者团队和一线具身开发者实时交流仿真器接入、场景烘焙、昇腾 NPU / 国产卡 / Apple Metal 移植以及 VLA / 世界模型在线强化学习：

<div align="center">
<table>
  <tr>
    <th align="center" width="320">🟢 微信技术交流群 (WeChat Group)</th>
    <th align="center" width="320">💬 Discord 国际社区</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/community/wechat_qr.png" alt="SpatialRT 微信交流群二维码" width="164">
      <br>
      <sub>打开微信扫码即可进群交流<br>（若群满 200 人或二维码过期，请在 Discord 或 GitHub Issue 留言提醒我们更新）</sub>
    </td>
    <td align="center">
      <br>
      <a href="https://discord.gg/b6hfTtGtDU">
        <img alt="Join SpatialRT Discord" src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white">
      </a>
      <br><br>
      <b><a href="https://discord.gg/b6hfTtGtDU">discord.gg/b6hfTtGtDU</a></b>
      <br><br>
      <sub>实时技术答疑、仿真器适配互助、异构芯片算子移植与具身 RL 讨论。</sub>
      <br><br>
    </td>
  </tr>
</table>
</div>

## 🤝 参与贡献

🙌 **当前重点召集 —— 共同验证华为昇腾 AIV ∥ AIC 物理分核具身 RL 猜想！** 非常欢迎拥有昇腾 910B / 910C 集群的团队运行 [`ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py`](ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py)，或将 `SplitSpaceAscendSensor` 接入真实 `torch_npu` / MindSpore 的 PPO、GRPO、7B VLA 在线训练循环并提交 PR / MR！同时也欢迎新的仿真器适配器、场景烘焙器以及更多国产加速卡与异构芯片（寒武纪 MLU、海光 DCU、摩尔线程、沐曦、AMD ROCm、Apple Metal 等）移植，目录结构和提交方式见[贡献指南](.github/CONTRIBUTING.md)。

🐛 问题和 bug 请提 [GitHub Issues](https://github.com/xkqin/SpatialRT/issues)。

## 📝 引用

如果 SpatialRT 对你的研究有帮助，欢迎引用：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Li, Zhen and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可证

[Apache License 2.0](LICENSE)
