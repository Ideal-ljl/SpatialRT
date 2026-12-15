<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# 抛砖引玉：当没有一颗图形单元的华为昇腾 910B 跑出 205 万 FPS 与 1080p 超高清——为什么昇腾 + SpatialRT 做具身大模型 RL 极有可能反超英伟达？

> **SpatialRT 技术博客 · 2026 年 12 月**  
> **代码目录：** [`ascend_npu/`](../ascend_npu/) ｜ **在线交互版（含 5 支昇腾 910B2 实机超高清视频）：** [https://www.spatialrt.com/blog/ascend-npu/](https://www.spatialrt.com/blog/ascend-npu/)

如果你在国产算力集群上做过**具身智能（Embodied AI）、视觉强化学习（Visual RL）或 VLA / 世界模型在线后训练（Online Post-Training）**，你一定撞上过一堵让人绝望的墙：

物理动力学可以在 CPU 或 NPU 上并行跑，大模型策略可以在昇腾 AIC（Cube）核上训练，**唯独“相机渲染”一步卡死——0 FPS。**

原因很简单：华为昇腾 910B / 910C 是纯粹到极致的 AI 算力芯片。它**没有 RT Core 光追核、没有硬件三角光栅器、没有哪怕 1 个硬件纹理采样单元（TMU = 0），甚至连 Vulkan / OpenGL / EGL 图形驱动栈都不存在**。不论是 Isaac Sim、Habitat、MuJoCo-EGL 还是 Unreal Engine，在纯昇腾计算节点上连窗口上下文都起不来，传统方案只能退回“异构拼凑（旁边挂英伟达消费卡渲染再走网络传图）”，带宽与延迟瞬间把在线 RL 拖垮。

今天，我们正式在 SpatialRT 主仓库开源全新的独立华为昇腾原生算子目录 **[`ascend_npu/`](../ascend_npu/)**（纯 Ascend C，`v3.1`，对原有 CUDA 代码零侵入）：
- 在 **1 张华为昇腾 910B2（64GB，48 颗 AIV 向量核）** 上，单次算子发射同时渲染 **65,535 个并行三维世界**；
- 真实 UE 5.8.2 8 房间 Mode A 静态吞吐实测达 **2,050,669 FPS**（`80×80 @ 65,535`），叠加 12 连杆关节机器人 + 接触阴影达 **40,375 ~ 122,001 FPS**；
- Mode B 360° 全景球面光场光线步进 + 12 连杆 PBR 机器人 + 阴影达 **10,728 ~ 21,531 FPS**（较首版 `v1.0` 的 `834.5 FPS` 提速 **16.1×**），且与英伟达 A800 输出像素级一致（**Mode A PSNR 87.55 dB、深度 MAE 0.0002 mm；Mode B PSNR 62.96 dB**）；
- 更进一步，`v3.1` 直接在昇腾 910B2 上实机跑通了 **`1920×1080`（`2048×1152` 2×2-SSAA 超采样）** 与 **`1280×720`（`S=1024` 单探针 2400 万像素 360° 自由视角光场）** 的 UE 5.8.2 `BigCity` 城市街谷多无人机穿环与街道车流超高清视频！

但比起“让昇腾能渲染”，我们在压榨完这颗芯片的底层微架构之后，发现了一个更值得整个具身智能社区共同验证的**爆炸性架构推论**——在此我们以**抛砖引玉**的方式正式提出，并诚邀所有拥有昇腾节点的团队提交 PR / MR 实测验证！

---

## 一、抛砖引玉的核心 Claim：为什么做端到端「具身大模型在线 RL」，华为昇腾 + SpatialRT 极有可能比英伟达卡更强？

先摆客观事实，绝不夸大单项指标：
在**纯渲染微基准（Kernel-Only Microbenchmark，什么都不训、只拼命画图）**下，我们在完全相同的 SHA-256 输入包（[`ascend_npu/results/`](../ascend_npu/results/)）上做了最严苛的同负载对标：英伟达 A800 凭借 432 个硬件 TMU 和 19.5 TFLOPS FP32 标量/向量算力，纯渲染绝对帧率确实是昇腾 910B2（0 个 TMU、仅 48 颗 AIV 向量核）的 `4.16×`（Mode A 静态）到 `14×~15.6×`（Mode B 重度双线性立方体纹理采样）。

**但是！具身在线强化学习（Coupled Online RL / VLA Post-Training）从来不是“只渲染不训练”！**

当你把一个 **7B VLA（如 OpenVLA / AeroBrain / π0）或 6B 世界动作模型（如 Fast-WAM / LingBot-VA）** 和并行仿真环境放进同一张卡跑闭环在线 RL 时，决定端到端墙钟速度（Wall-Clock SPS）的瓶颈瞬间翻转——此时华为昇腾 DaVinci 架构展现出三大结构性杀手锏：

### 1. AIV / AIC 物理分核不抢算力（最核心的微架构非对称优势！）
- **7B 大模型每秒能吃多少帧？**  
  哪怕在单卡满载 BF16/FP16 训练下，一个 7B 视觉语言动作模型每秒能消化（Forward + Rollout KV-Cache + Backward）的视觉帧数通常只有 **几百 ~ 几千帧**。
- **昇腾 910B2 的 AIV 产帧早已完全溢出，且与 AIC 物理隔离：**  
  昇腾 910B2 的 **48 颗 AIV（AI Vector）向量核**运行 SpatialRT 每秒能产出 **1.07 万 ~ 4.04 万帧** 带动态机器人的 RGB-D 观测，**超出 7B 大模型吞吐需求一个数量级**！更致命的区别在于：在昇腾 DaVinci 硅片上，跑我们渲染算子（`KERNEL_TYPE_AIV_ONLY`）的 **48 颗 AIV 向量核**，与跑大模型矩阵乘的 **24 颗 AIC（Cube）矩阵核（~320–376 TFLOPS BF16/FP16）** 是**物理上完全分立的两套执行单元**！AIV 在独立 Ascend Stream 上异步渲染下一批观测时，**几乎零抢占 AIC Cube 核的大模型矩阵算力**，渲染时间可被大模型训练 `100%` 掩盖！
- **反观英伟达 GPU（如 RTX 4090 / A800）：**  
  CUDA 软件光线步进/光栅化线程与 PyTorch Tensor Core 矩阵乘线程必须**争抢同一个 SM 核（Streaming Multiprocessor）**的 Warp 调度器、寄存器堆（Register File）以及 L1 Cache / Shared Memory——只要渲染核一启动，大模型训练 SM 就必须让出资源；而如果是传统 Isaac Sim / Vulkan 图形管线，还会额外吃掉 6~10 GiB 图形上下文显存并引发跨上下文同步停顿。

### 2. 单卡 64 GB HBM2e（`1.6 TB/s`）对决消费级旗舰 RTX 4090 的 24 GB 显存墙
在英伟达生态中，很多团队因为 A800/H800 无头卡起不来图形渲染器，被迫用 24 GB 显存的 RTX 4090 跑具身仿真。但 `7B 模型权重 (14 GB) + 梯度与 AdamW 优化器状态 + Rollout KV-Cache + 数千路并行环境观测` 在 24 GB 的 4090 上**直接 OOM**！  
而单张 **昇腾 910B2 拥有 64 GB HBM2e 高带宽显存（`1.6 TB/s`，比 4090 的 `1.01 TB/s` GDDR6X 带宽还高 58%）**。配合 SpatialRT 的 `O(1)` 静态显存架构（65,535 个并行环境共享同一份几十 MiB 的只读场景胶囊），**单张昇腾卡就能把“上万路逼真视觉仿真 + 7B 大模型在线 RL 训练”完整塞进同一片 HBM 内存空间，零 CPU 往返、零跨机通信！**

### 3. 国产万卡智算集群的直接原地激活
在国内大规模智算中心里，昇腾 910B / 910C 拥有极高的装机规模与集群性价比，过去却因“0 图形能力”被挡在具身视觉 RL 门外。现在无需改装任何硬件、无需外挂英伟达渲染节点，纯昇腾集群即可原地跑起大规模具身在线训练。

---

## 二、硬核复盘日志：在一颗“0 光追、0 光栅、0 TMU”的 NPU 上，我们都手搓了什么？

把原本为拥有 512 个硬件纹理单元的英伟达 GPU 设计的 SplitSpace 移植到只有 **48 颗向量核 + 每核 `192 KB` UB 片上缓存**的昇腾 910B2 上，绝不是简单翻译语法——首版直译 `v1.0` 在 Mode B 动态负载下只有 `834.5 FPS`。为了把它推上 **万帧乃至两百万帧** 并解锁 **1080p 超高清**，我们连闯了六道底层关卡：

1. **手搓 256-Lane `PIPE_V` 纯软件 SIMD 纹理单元（Software TMU）：**  
   没有硬件 `tex2D` 双线性插值？我们就把 `16×16` 屏幕瓦片映射为 `4 × 64-lane`（256 通道）FP32 向量寄存器，在片上 UB 内用字节对齐的 `AscendC::Gather` + `vconv` 批量定点转浮点 + FMA 双线性权重融合，硬生生用向量算术指令手搓出了等效 TMU 采样管线。
2. **`184 KB` 刀尖跳舞：双槽 `128 KB` UB LRU 立方体缓存 + 6-Bit `vor` 跨面精确裁剪：**  
   一个 `S=128` 探针的 6 面 FP32 深度（`384 KB`）+ RGB（`288 KB`）根本塞不进 `192 KB` UB。我们设计了 `2 × 64 KB` 双槽 LRU 深度缓存（并在颜色汇集阶段把 `48 KB` RGB 零拷贝别名复用到槽位 1），再配合区间算术视锥裁剪与 **6-bit SIMD `vor` 位或归约**——彻底修复了当瓦片同时跨过 Face 0 和 Face 4 接缝时误把中间 Face 1/2/3 全部拉进 UB 导致 64 KB DMA 疯狂颠簸的隐藏性能杀手！
3. **持久化 UB 绑定 `CMPMASK` 专用寄存器，消灭每瓦片 1,000+ 次流水线停顿：**  
   CANN 高层 `Select` 接口会占用 `TMP_UB_OFFSET` 或退化为 64 通道 4 次循环加 `PipeBarrier<PIPE_V>()`。我们在核函数启动时将硬件 `CMPMASK` 指针一次性绑定到对齐 UB 掩码槽，解锁了**单指令 256 通道 `Compare` + Mode-2 `Select` (`VSEL_TENSOR_TENSOR_MODE`)**，单瓦片砍掉上千次流水线栅栏停顿。
4. **捉虫 `ccec` 编译器 `alignas(16)` 标量结构体高 64 位覆盖 Bug 与零栈化 `PIPE_V` 顶点着色器：**  
   调试早期画面撕裂时，我们揪出了 DaVinci `c220` 标量流水线的一个隐蔽陷阱：对带 `alignas(16)` 的值结构体做按值拷贝时，生成代码会把高 64 位重复复制到低 64 位！同时 AIV 标量栈空间极小。我们移除了设备端值结构体的 `alignas(16)`，并将 12~32 连杆四元数变换、Blinn-Phong 高光（`vln`/`vexp`）、半球环境光、有理 ACES 色调映射与接触阴影**全部改写为零栈占用的 UB `PIPE_V` 向量流水线（总栈空间 `< 384 B`）**。
5. **`1-Gather d_init1` 预种与主探针收敛深度传递（$t_0^*$）：**  
   在保证前景几何边缘与 CUDA 100% 对齐（`min(d_init0, d_init1)`）的同时，将主探针 5 步不动点迭代收敛出的三维交点深度 $t_0^*$ 直接传递给共视副探针，让副探针迭代从 `5+5` 步降至 `2+1` 步。
6. **`v3.1` 超高清突破（`S=1024` 单探针 2400 万像素 360° 光场 & `2048×1152` 2×2-SSAA 去光晕 1080p）：**  
   针对室外大城市场景，我们在不影响 `S <= 128` 极速路径的前提下扩展了 `S > 128` 直通光线步进核，并引入**边缘保持深度上采样（平滑表面双线性、高楼轮廓边缘最近邻，零空中伪遮挡光晕）**，在昇腾 910B2 上实机跑出了玻璃幕墙反射纤毫毕现的 `1920×1080` 与 `1280×720` 多无人机穿环大片（96 帧双视角 1080p NPU 耗时仅 `1.79 s`）！

---

## 三、诚邀全社区提交 PR / MR：一起来验证这个猜想！

科学结论需要全社区在真实训练负载下共同检验。我们在仓库里已经为你准备好了全套武器：
1. **双流并发重叠率一键实测脚手架：**  
   [`ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py`](../ascend_npu/benchmarks/bench_aiv_aic_concurrent_verify.py) —— 在 `Stream A` 上跑 7B VLA 规格（`[4096, 4096] × [4096, 11008]` BF16）AIC Cube 矩阵乘，同时在 `Stream B` 上跑 48 核 AIV `SplitSpaceAscendSensor` 动态机器人渲染，直接输出 **AIC 独立 TFLOPS vs AIV 独立 FPS vs 双流并发硬件重叠效率（%）** 的 SHA-256 签名回执！
2. **我们最期待收到的社区 PR / MR 方向：**
   - 🔥 **PR 方向 1（重磅验证）：** 在你的昇腾 910B / 910C 节点上（`torch_npu` 或 MindSpore），运行 `bench_aiv_aic_concurrent_verify.py` 或将 `SplitSpaceAscendSensor` 接入真实 **PPO / GRPO / 7B VLA / 世界模型在线训练循环**，与同代英伟达卡（RTX 4090 / A800 / H20）做端到端训练 SPS 与显存对比，将回执提交至 `ascend_npu/results/`！
   - ⚡ **PR 方向 2：** 昇腾 **910C** 单卡与 8 卡 / 64 卡 HCCL 分布式弱扩展实测。
   - 🧭 **PR 方向 3：** 将 3D-ESDF 扫掠射线碰撞检测与 `WorldMutator` 核一并移植至 Ascend C AIV，实现“物理碰撞 + 视觉渲染 + 大模型 RL”在单张昇腾 NPU 内的 100% 闭环！

👉 **立即开始：** 克隆 [`https://github.com/xkqin/SpatialRT`](https://github.com/xkqin/SpatialRT)，进入 [`ascend_npu/`](../ascend_npu/) 执行 `bash build.sh`，欢迎直接提 Issue 或 Pull Request 与我们碰撞！
