<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Huawei Ascend NPU Backend (`ascend_npu/`)

SpatialRT's first non-NVIDIA backend runs SplitSpace natively on **Huawei Ascend 910B (`910B1/B2/B3/B4`) and 910C** NPUs using pure **Ascend C** (`CANN 8.x`) targeting the **48 DaVinci AI Vector (`AIV`, `dav-c220-vec`) cores**.

All source files live in their own self-contained directory, [`ascend_npu/`](../ascend_npu/), without modifying a single line of the CUDA `csrc/` kernels.

- **Full Backend Manual (English):** [`ascend_npu/README.md`](../ascend_npu/README.md)
- **中文完整指南与技术日志：** [`ascend_npu/README_zh.md`](../ascend_npu/README_zh.md)
- **Technical Blog & Open RL Claim ("抛砖引玉"):** [`docs/blog_ascend_npu_zh.md`](blog_ascend_npu_zh.md) · [`https://www.spatialrt.com/blog/ascend-npu/`](https://www.spatialrt.com/blog/ascend-npu/)

---

## 1. Quick Build & Smoke Test

```bash
cd ascend_npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh   # builds build/libspatialrt_ascend910b.so (default SOC_VERSION=Ascend910B2)

export LD_LIBRARY_PATH="$(pwd)/build:$(pwd)/build/lib:${LD_LIBRARY_PATH:-}"
```

Zero-copy `torch_npu` usage in Python:

```python
import torch, torch_npu
from ascend_npu import SplitSpaceAscendSensor

sensor = SplitSpaceAscendSensor.from_capsule("scene_capsule.npz", width=128, height=128, device_id=0)
aiv_stream = torch.npu.Stream()

# Executes exclusively on 48 AIV Vector Cores — zero compute preemption on 24 AIC Cube Cores!
rgbd = sensor.render(cams_npu, poses=poses_npu, stream=aiv_stream.npu_stream)
```

---

## 2. Engineering Changelog (`v1.0` -> `v3.1`)

| Version | Mode-B Dynamic (`128×128`, 32,768 worlds, 12-Link Robot + Shadow) | Key Microarchitectural Milestones on DaVinci `c220` (`dav-c220-vec`) |
| :--- | ---: | :--- |
| **`v1.0`** | `834.5 FPS` | Initial functional scalar/vector Ascend C port; proved 65,535-world O(1) HBM rendering on a 0-GPU/0-RT/0-TMU NPU. |
| **`v2.0–v2.3`** | `7,641.4 FPS` (`9.2×`) | Hand-crafted **256-lane `PIPE_V` SIMD software TMU** (`Gather` + `Cast` + FMA bilinear); eliminated `alignas(16)` scalar struct-copy miscompilation bug on `ccec`; moved vertex quaternion + PBR/ACES shading into zero-stack UB (`< 384 B` stack). |
| **`v3.0`** | `13,413.9 FPS` (`16.1×`) | **Persistent UB-bound `CMPMASK` SPR Mode-2 single-issue 256-lane `vcmpv_*` + `vsel`** (eliminated 1,000+ `PipeBarrier<PIPE_V>()` drains/tile); **Dual-Slot `128 KB` LRU FP32 Depth + Aliased `48 KB` RGB UB Cache** (`< 184 KB` UB); **Analytic Ray-Cone Culling + 6-Bit `vor` Active Face Mask**; **`1-Gather d_init1` + Primary-First Converged Surface Transfer ($t_0^*$)**; reached **2,050,669 FPS** on real-UE5 Mode-A Static (`80×80 @ 65,535`) and **21,531 FPS** on Mode-B Dynamic (`80×80 @ 65,535`) at **87.55 dB / 62.96 dB PSNR** parity vs NVIDIA A800. |
| **`v3.1`** | `+ Ultra-HD S=1024 & 1080p` | Added arbitrary `S > 128` (`S = 256..2048`, up to **24 MP/probe**) direct L2/HBM 360° spherical raymarching (`1280×720` free-viewpoint, `64×` higher texel density than `S=128`) and `2048×1152 -> 1920×1080` 2×2-SSAA edge-preserving G-Buffer compositing. |

---

## 3. Open Architectural Hypothesis: AIV / AIC Physical Core Decoupling in Embodied RL

On NVIDIA GPUs (e.g., RTX 4090 or A800), CUDA software rendering/raymarching and Tensor Core policy updates execute on the **same SMs**, competing for warp schedulers, registers, and L1/shared memory. On Huawei Ascend 910B2/910C, the **48 AIV Vector cores** (running `SplitSpace` at `10.7K–40.4K+` dynamic FPS) and the **24 AIC Cube cores** (running 7B VLA / World-Model BF16/FP16 GEMMs at `~320–376 TFLOPS`) are **physically separate hardware engines** sharing **64 GB HBM2e (`1.6 TB/s`)**.

We invite the community to run [`ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py`](../ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py) and submit Pull Requests benchmarking end-to-end `torch_npu` / MindSpore VLA & RL training!
