<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Unreal Engine 5.8.2 Native C++ Plugin Bridge (`SpatialRTRLBatch.inl`)

`SpatialRTRLBatch.inl` implements **SpatialRT**'s native Unreal Engine 5.8.2 in-place batch sensor and zero-copy POSIX `/dev/shm` bridge for:
1. **Offline Nanite + Lumen Scene Capsule Baking** (`spatialrt.baker.ue5_baker.capture_ue5_cubemap_probes`): Captures watertight 6-face $90^\circ$ HDR/sRGB cubemaps + metric radial Euclidean depth maps ($P$ sparse probes in 2–6 seconds per zone).
2. **Closed-Loop Sim-to-Engine Zero-Shot Verification** (`spatialrt.adapters.ue5_daemon`): Runs trained embodied policies directly inside live headless Vulkan UE 5.8.2 (`Nanite` + `Lumen` + `Chaos` physics) via a lock-free 128-byte `FRLShmHeader` shared-memory ring (`ReqSeq` / `AckSeq`).

## Key Engine Mechanisms
- **Reversible Task-Bubble `FScene` Pruning**: Unregisters out-of-bubble `FScene::Primitives` and `FScene::Lights` once per site/zone while keeping 100% genuine UE 5.8.2 geometry and global illumination inside the active workspace bubble.
- **Single-Pass Multi-View `FSceneViewFamilyContext`**: Packs up to $M \le 128$ views into a single `UTextureRenderTarget2D` atlas with per-view `ShowOnlyPrimitives` isolation (zero inter-environment ghosting).
- **Single `FRHIGPUTextureReadback` + `/dev/shm` `mmap`**: Transfers all $M$ rendered RGB/RGB-D views in one DMA transaction directly into shared memory mapped by Python (`RLBatchShmClient`).

## Integration into a UE 5.8.2 Project
1. Include `SpatialRTRLBatch.inl` inside your UE 5.8.2 IPC subsystem / game-instance tick handler (requires modules `Core`, `Engine`, `RHI`, `RenderCore`, `Renderer`, `ProceduralMeshComponent`).
2. Wire the JSON control handlers:
   - `"rl_batch_init"` $\rightarrow$ `InitRLBatch(GetWorld())`
   - `"rl_batch_loop"` $\rightarrow$ `TickRLBatchLoop(GetWorld())`
   - `"rl_batch_cleanup"` $\rightarrow$ `CleanupRLBatch(GetWorld())`
3. Connect from Python using `SpatialRTUEDaemon` and `RLBatchShmClient` (`spatialrt/adapters/ue5_daemon.py`).
