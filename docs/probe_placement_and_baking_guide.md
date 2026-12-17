<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpatialRT Offline Probe Placement & High-Quality Baking Guide (for Developers & AI Agents)

> 🌐 **Language**: **English** | [简体中文](probe_placement_and_baking_guide_zh.md) · 📖 [Online Docs](https://spatialrt.com/docs/?p=baking-guide)
>
> **Why this guide matters:**  
> Roughly **90% of SpatialRT's final visual fidelity is determined offline** during Scene Capsule construction — specifically probe placement, cube-face resolution `S`, metric radial depth convention, and static/dynamic separation. Naive uniform-grid sampling, baking dynamic objects into static probes, or undersizing probe resolution relative to camera output width can cause **blurring, semi-transparent double-image artifacts, wall stretching, cubemap seam discontinuities, or black pixels**.  
> This guide documents the three production-validated offline probe-construction algorithms and automated QA gates proven across **tabletop manipulation (`1280×720`, zero double-image artifacts)**, **all 72 multi-story indoor Matterport3D buildings (`2.18 s/building`)**, and **63 large-scale UE 5.8.2 BigCity outdoor corridors (`Off-Probe PSNR 25.55 dB / SSIM 0.854`)**. Engineers and AI Coding Agents can follow it directly.

---

## 1. Root Causes & Troubleshooting of 7 Common Visual Artifacts

Before generating probe coordinates, check these seven most common offline baking failure modes:

| Observed Visual Artifact | Root Cause | Standard Engineering Fix |
| :--- | :--- | :--- |
| **1. Soft / blurry imagery & lost fine texture** (e.g., shelf labels, building facades) | **Probe face resolution `S` is undersized for the camera's angular resolution** (e.g., rendering `320×240` or `720p` from `S=128`, stretching one $90^\circ$ face by `2.5×–10×`) | Satisfy the Nyquist angular-resolution floor: **$S \ge W \cdot \frac{90^\circ}{\text{FOV}}$** (`128²` → `S=128–256`; `256² / 320×240` → **`S=256–512`**; `720p / 1080p` → **`S=512–1024`** or switch to Mode-A) |
| **2. Semi-transparent 50% double-image of robot arm, gripper, or tabletop items** | **Dynamic bodies (`t=0` robot links, grippers, or movable props) were left visible during static probe baking**, causing multi-probe blending to superimpose their initial pose onto the background | **Strict static/dynamic separation**: hide 100% of dynamic rigid bodies before baking; for fixed tabletop workcells use a **`P=1` empty-studio background probe**, routing the table, robot, and items to the foreground Z-buffer |
| **3. Wall / shelf stretching, perspective bleed-through, or blurry room entry** | **Blind uniform grid (`np.linspace`) placement**: probes land inside solid walls/shelves, cross-wall selection picks probes from adjacent rooms, or probe spacing far exceeds wall distance | Keep probes strictly in **free space with minimum wall clearance**; enforce **$\Delta_{\text{probe}} \le (0.8 \sim 1.2) \cdot D_{\text{min\_wall}}$**; ensure direct line-of-sight probe coverage in every room, aisle, doorway, and story |
| **4. Black pixels or barrel distortion near corridor boundaries** | Camera exits the baked probe envelope (e.g., `>18–45 m` outside an outdoor corridor), causing near-probe occlusion or max-distance clamping | Extend the probe envelope **beyond the maximum RL reachable/lateral drift volume** (cover room corners indoors; expand `±18 m` laterally and ring target buildings outdoors) |
| **5. Severe corner breaks along cubemap face seams** | External exporter stored **planar Z-buffer depth** instead of **Euclidean radial depth** in `probes_rad_cm` (corner error up to $\sqrt{3} \approx 1.73\times$) | Convert explicitly: $r = z_{\text{planar}} \cdot \sqrt{1 + x_{\text{ndc}}^2 + y_{\text{ndc}}^2}$, in **centimeters (`cm`)**, clamping sky/infinity to a finite positive ceiling (never `0 / NaN / Inf`) |
| **6. Concentric stepped rings or disappearing tabletop in close-up wrist cameras** | (a) Close tabletop baked into distant probes triggers spherical depth stepping; (b) a single large `1 m` tabletop triangle crosses the wrist camera's near plane (`8–25 cm`) and is culled | Move close-range tabletops to foreground dynamic geometry and **subdivide large planar surfaces to `≤ 4.0 cm` world-space micro-triangles** before Z-buffer rasterization |
| **7. Washed-out / dark lighting, residual pedestrians, or missing distant buildings** | (a) Untextured mesh or inverted `sRGB/linear` color space; (b) missing `4`-frame Lumen temporal warmup or uncalibrated exposure bias; (c) unstreamed UE5 World Partition tiles or active dynamic crowds/traffic | Verify `color_space`; in UE5 disable Mass crowds/traffic, teleport streaming source with `step(26)` warmup + `4`-frame Lumen warmup; verify single-probe exposure before batch baking |

---

## 2. Two Core Geometric Formulas & Golden Parameter Table

1. **Parallax Spacing Law (prevents stretching & double images)**: Given the distance $D_{\text{min}}$ from the camera to the nearest static surface (walls, shelves, pillars), probe spacing $\Delta$ should satisfy:
   $$\Delta \le (0.8 \sim 1.2) \cdot D_{\text{min}}$$
2. **Nyquist Angular-Resolution Law (prevents blurring)**: Given output width $W$ and horizontal field of view $\text{FOV}$, per-face probe resolution $S$ should satisfy:
   $$S \ge W \cdot \frac{90^\circ}{\text{FOV}}$$

| Scene Category | Recommended Mode | Probe Count `P` & Spacing $\Delta$ | Min Wall Clearance | Elevation `z` Strategy | Probe Face Res `S` (by Camera `W`) | Core Placement Strategy |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **1. Fixed Tabletop Manipulation**<br/>*(Franka / RoboLab)* | **Mode-B (`P=1`)** or **Mode-A** | Empty-room **`P = 1`** | Centered clear space above workcell | Match shoulder view or table center `+0.8–1.2 m` | `128² → S=256`<br/>`720p → S=512/1024` | Bake only the empty room; subdivide tabletop to **`≤ 4.0 cm`** micro-triangles and render with robot/objects in foreground Z-buffer |
| **2. Narrow Aisles / Retail Shelves**<br/>*(shelves `0.6–1.5 m` from camera)* | **Mode-B** (mobile) or **Mode-A** (fixed) | **`0.5 – 1.0 m`** along aisle centerline | `≥ 0.25 – 0.35 m` | Match camera height (`1.0–1.4 m`); add 2nd tier for tall racks | `128² → S=256`<br/>`320×240 →` **`S=512`** | Never use `S=128`; bake only static racks, keep graspable items dynamic; densify at aisle intersections |
| **3. Multi-Room / Multi-Story Indoors**<br/>*(Matterport3D / offices)* | **Mode-B** | Area-adaptive $P = \text{clip}(\text{Area}/1.35,\; 48,\; 156)$ (`1.2–2.5 m`) | **`≥ 0.26 – 0.35 m`** | Per-story `floor_z + 1.35 m`, **`1.6×` Z-weighted** | `128² → S=128–256`<br/>`256² → S=256` | Per-story `3 cm` ESDF + **Z-weighted 3D FPS**, guaranteeing direct coverage of every room, doorway, and staircase |
| **4. Outdoor Streets / Urban Canyons**<br/>*(BigCity / OpenFlyV2)* | **Mode-B** | **`12.5 m`** spine + Poisson-disk pruning (`P = 40–52`, `r_min = 9–30 m`) | **`≥ 2.40 m`** (depth auto-push-out) | Spine `dz ∈ {-4.5, +5.5} m` + 6-point target-building ring | `128² → S=128–256`<br/>`256² →` **`S=256`**<br/>`720p →` **`S=1024`** | Priority 3D Poisson-disk tube + `64×64` depth auto-push-out + `±18 m` lateral margin |
| **5. Fixed or Discrete Camera Rigs** | **Mode-A G-Buffer** | Exact 1:1 per viewpoint | — | Match exact camera extrinsics | Equal to target output resolution | Prefer Mode-A whenever cameras are stationary (`0 mm` geometric error & highest throughput) |

---

## 3. Three Production-Validated Offline Probe Placement Algorithms

Never use blind `np.linspace` grids on complex environments. Select the matching production algorithm below:

### Algorithm A · Tabletop & Close-Up Manipulation (`P = 1` Zero-Double-Image + `≤ 4.0 cm` Micro-Tessellated Tabletop)
Validated on dual-camera (shoulder + close-up wrist) manipulation workcells at `1280×720` with `0%` double-image artifacts and `0` near-plane dropouts:
1. **Empty-Studio Single Background Probe (`P = 1`)**: Hide all articulated links, grippers, task objects, and the tabletop itself; bake **exactly 1** 360° probe at the clear center of the enclosing studio/room. This mathematically eliminates multi-probe double-image blending.
2. **World-Space Micro-Triangle Tabletop Subdivision**: Transform the tabletop mesh into world metric coordinates and uniformly subdivide large faces so every edge length is **`≤ 4.0 cm`** before passing it to the foreground Z-buffer (or procedural tabletop shader). Wrist cameras operating `8–25 cm` above the surface never trigger near-plane triangle culling.
3. **CAD Multi-Material & Simulator Alignment**: When extracting USD stages, parse `UsdGeom.Subset` multi-materials and `faceVarying` normals; for `Isaac Lab 3.0 (Newton/Warp)`, convert `xyzw → wxyz` quaternions, bind link-origin transforms `body_link_pos_w` (not center-of-mass `body_com_state_w`), and map joints by explicit name.

---

### Algorithm B · Multi-Story Indoor Buildings (Per-Story `3 cm` ESDF + `1.6×` Z-Weighted 3D Farthest-Point Sampling)
Validated across all 72 Matterport3D R2R-CE buildings (`2.18 s/building` end-to-end bake time):
1. **Per-Story Free Space & `3.0 cm` ESDF**:
   - Cluster floor elevations to identify every story `z_levels`. Within each story's wall occupancy band `[local_floor_z + 0.26 m, local_floor_z + 1.60 m]`, build the 2D wall grid (apply `3×3` binary closing to repair scan pinholes; clear small disks around known valid waypoints so hanging fixtures do not block passages).
   - Compute the per-story Euclidean Signed Distance Field `esdf_l`, filter valid candidates by **`nav_closed & (esdf_l >= 0.26 m)`**, and lift candidates to eye height **`z = floor_z + 1.35 m`**.
2. **Walkable-Area Adaptive Probe Budget**:
   ```python
   target_probes = min(156, max(48, int(round(walkable_area_m2 / 1.35))))
   ```
3. **`1.6×` Z-Weighted 3D Farthest-Point Sampling (prevents upper/lower stories from stealing coverage)**:
   ```python
   def farthest_point_sample_3d(pts: np.ndarray, k: int, seed_pt: np.ndarray | None = None) -> np.ndarray:
       """O(K * M) 3D Farthest-Point Sampling; Z weighted 1.6x so stories never steal coverage."""
       if len(pts) <= k:
           return pts.copy()
       chosen = np.empty((k, 3), dtype=np.float32)
       i0 = int(np.argmin(np.sum((pts - seed_pt[None, :]) ** 2, axis=1))) if seed_pt is not None else 0
       chosen[0] = pts[i0]
       pts_s = pts * np.array([1.0, 1.0, 1.6], dtype=np.float32)
       min_d2 = np.sum((pts_s - pts_s[i0]) ** 2, axis=1)
       for ci in range(1, k):
           nxt = int(np.argmax(min_d2))
           chosen[ci] = pts[nxt]
           np.minimum(min_d2, np.sum((pts_s - pts_s[nxt]) ** 2, axis=1), out=min_d2)
       return chosen
   ```

---

### Algorithm C · Outdoor Streets & Urban Canyons (Priority 3D Poisson-Disk Tube + Mesh-Free `64×64` Depth Auto-Push-Out)
Validated across 63 UE 5.8.2 `BigCity` outdoor corridors (`Off-Probe PSNR 25.55 dB / SSIM 0.854`):
1. **3-Tier Priority Candidate Set (Spine + Vertical Layers + Target-Building Perimeter Ring)**:
   - **Priority 0 (Spine)**: Densify reference trajectories to `1.5 m` and sample spine probes every **`12.5 m`**.
   - **Priority 1 (Altitude Layers + Near Lateral + Landmark Ring)**: Offset spine probes vertically by `dz ∈ {-4.5 m, +5.5 m}` (clamped to `z ≥ 4.0 m`) and laterally by `±9.0 m`; around each target building's 3D AABB, place a **6-probe 360° perimeter ring** at radius `0.5·max(W, L, 20 m) + 12 m` to keep close-up facade views sharp.
   - **Priority 2 (Outer Drift Envelope)**: Add lateral safety margin probes at **`±18.0 m`** to keep off-trajectory RL exploration inside the envelope.
2. **Adaptive Poisson-Disk Pruning**: Sort candidates by priority and select the smallest radius on the ladder `(9.0, 11.5, 14.0, 17.0, 21.0, 25.0, 30.0) m` that keeps total probes `≤ max_probes (40–52)`.
3. **Mesh-Free `64×64` Depth-Only Auto-Push-Out (No Prior NavMesh Needed)**:
   Before high-resolution baking, run an ultra-cheap **`64×64` depth-only pass (shadows/Lumen off)** on all candidate probes and automatically push any probe that sits too close to or inside geometry along its most open ray:
   ```python
   # Automatic clearance correction on each probe's 6x64x64 radial depth map rad_cm[pi]:
   min_r = float(np.percentile(rad_cm[pi], 2))  # 2nd percentile resists single-pixel noise
   if min_r < 240.0:                            # < 2.40 m from nearest building/ground
       best_idx = np.unravel_index(int(np.argmax(np.minimum(rad_cm[pi], 4500.0))), rad_cm[pi].shape)
       open_dir = rays64[best_idx].copy()
       open_dir[2] = max(float(open_dir[2]), 0.15)  # slight upward bias prevents ground collision
       open_dir /= max(float(np.linalg.norm(open_dir)), 1e-6)
       step_cm = min(360.0, 280.0 - min_r)
       probes_pos_cm[pi] += open_dir * step_cm
   ```
4. **UE5 Open-World Baking Stability Checklist**:
   - Disable dynamic crowds and traffic (`MassTraffic=0`, `SpawnDensityMultiplier=0`).
   - Before capturing a new World Partition region, teleport the streaming source and run `step(26)` at both `yaw = 0°` and `180°` to stream meshes and high-res textures.
   - Run `4` consecutive Lumen temporal-cache warmup frames before high-res capture; restart the UE5 daemon every `5` capsules during large batch bakes to prevent Vulkan RHI memory fragmentation.

---

## 4. Mandatory Post-Bake Integrity & Automated Off-Probe QA Gate

**Never ship an unverified Scene Capsule.** Every bake pipeline must automatically run this two-stage QA gate:

### 4.1 Static Integrity Assertions
- Every entry in `probes_rad_cm` is finite (`np.isfinite(...).all()`), stored as **centimeter Euclidean radial depth** (not planar Z depth), with sky/infinity clamped to a finite positive ceiling (`4,500 cm` indoors / `45,000 cm` outdoors).
- Check every probe's 2nd-percentile minimum depth (`> 15 cm` indoors / `> 150 cm` outdoors) and 6-face mean brightness (`mean_rgb ≥ 0.02`); flag or prune probes trapped inside solid geometry or with abnormal exposure.

### 4.2 Automated Off-Probe Novel-View QA & Iterative Refinement
Sample **`K = 4–32` unseen Off-Probe viewpoints** midway between probes (e.g., `±1.5 m` off the reference path and near envelope edges), render each viewpoint with both the **ground-truth source renderer (UE5 / Blender / Raytracer)** and **SpatialRT `SplitSpaceSensor`**, and enforce:

| Post-Bake QA Metric | RL-Ready Threshold | High-Fidelity Target | Automated Remediation on Failure |
| :--- | :---: | :---: | :--- |
| **Off-Probe Mean `RGB PSNR`** | **`≥ 24 dB`** (complex photoreal GI, e.g., outdoor UE5 `25.5 dB`)<br/>**`≥ 28 dB`** (clean/structured scenes) | **`≥ 30 dB`** | Append incremental probes at the midpoints of the Top-3 lowest-PSNR views, or double `S` (`128 → 256`) |
| **Off-Probe `SSIM`** | **`≥ 0.85`** | **`≥ 0.92`** | Check whether spacing exceeds $1.2 \cdot D_{\text{min}}$ or `S` violates the Nyquist floor |
| **Off-Probe Median Depth Error (`P50`)** | Indoors **`≤ 3 cm`** / Outdoors **`≤ 0.5 m`** | Indoors **`≤ 1 cm`** | Check planar-vs-radial depth conversion ($\sqrt{1+x^2+y^2}$) or cross-wall probe leakage |
| **Black / Invalid Pixel Ratio** | **`0.0%`** (`< 0.1%`) | **`0.0%`** | Check probes inside geometry, missing outer corridor margin, or `0`-depth sky pixels |

*Iterative Closure*: If any view fails, apply clearance push-out to the worst-performing viewpoints and append them as incremental probes (`< 1 s` incremental re-bake), iterating up to `2–3` rounds until all thresholds pass. Archive `*_summary.json` (`offprobe_psnr_db`, `offprobe_ssim`, `num_probes`) and side-by-side comparison strips alongside the capsule.

---

## 5. Drop-In Prompt Template for AI Coding Agents

When instructing an AI Agent (Antigravity / Codex / Claude Code / Cursor) to construct and bake a SpatialRT Scene Capsule for any new environment, include this specification verbatim:

```markdown
When constructing and baking a SpatialRT Scene Capsule for a new scene, strictly enforce these rules:
1. [Static/Dynamic Separation] Hide all robots, movable objects, crowds/traffic, and close-range tabletops (< 0.35 m from camera) before baking. For fixed tabletop manipulation, place P=1 empty-studio background probe and subdivide the tabletop to <= 4.0 cm micro-triangles in foreground Z-buffer geometry.
2. [No Blind Uniform Grids] Choose the production placement algorithm matching the scene:
   - Multi-room/multi-story indoors: per-story 3 cm ESDF filtering clearance >= 0.26 m, P = clip(round(walkable_area / 1.35), 48, 156), and 1.6x Z-weighted 3D Farthest-Point Sampling.
   - Outdoor streets/canyons: 12.5 m trajectory spine + vertical layers + +-18 m lateral envelope + 6-point target-building perimeter ring, priority Poisson-disk pruning, and 64x64 depth-only auto-push-out for any probe with 2%-percentile depth < 2.4 m.
   - Narrow aisles/shelves: centerline spacing <= 1.0 * min_wall_distance with >= 0.25 m clearance.
3. [Resolution & O(1) VRAM] Enforce S >= W * (90 / FOV) (128^2 -> S>=128-256; 256^2 or 320x240 -> S>=256-512; 720p/1080p -> S>=512-1024 or Mode-A). Prioritize sharpness because capsule memory is O(1) shared across all environments.
4. [Depth, Color & UE5 Warmup] Store centimeter Euclidean radial depth (planar Z * sqrt(1 + x_ndc^2 + y_ndc^2)) in probes_rad_cm with zero 0/NaN/Inf; verify sRGB/linear color_space; run UE5 World Partition streaming warmup and 4-frame Lumen warmup.
5. [Mandatory Off-Probe Bake QA Gate] After baking, render >= 4-16 unseen off-probe views against the source renderer, compute PSNR/SSIM/depth error, and write summary JSON. If any check fails (black regions or PSNR < 24-28 dB), automatically append probes at worst views or increase S and re-verify before delivery.
```
