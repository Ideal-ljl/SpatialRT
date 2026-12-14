#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired A/B Throughput & VRAM Benchmark for SpatialRT Visual Domain Randomization (Visual DR).

Measures multi-round median FPS and peak VRAM across 4 regimes:
  1. `baseline_off`       : `visual_dr=None` (untouched zero-overhead fast path)
  2. `p0_3d_geom_mat`     : Camera extrinsics + FOV/cx/cy intrinsics + 11-link material/light/tabletop DR
  3. `p0_full_photo_fast` : 3D DR + single-pass fused photometric/shot-noise observation DR (no 3x3 halo)
  4. `p0_p1_full_rgbd`    : Full 3D DR + 3x3 optical blur + stereo z^2 depth noise + 7x7 patch & 3x3 edge dropout
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch

from spatialrt import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    VisualDRCfg,
    build_demo_arena_capsule,
)


def build_11link_tabletop_manip_registry() -> DynamicMeshRegistry:
    """Builds an 11-link articulated tabletop manipulation scene (table + 7-DOF arm + 2 fingers + target cube)."""
    reg = DynamicMeshRegistry()
    reg.add_procedural_tabletop(size_xy_m=(1.15, 1.35), z_top_m=0.0, name="work_tabletop")
    for i in range(7):
        r = 0.058 - 0.004 * i
        h = 0.24 - 0.012 * i
        reg.add_cylinder_link(r, h, segs=18, color_rgb=(0.82, 0.84, 0.88), roughness=0.34, name=f"panda_link_{i}")
    reg.add_box_link((0.03, 0.02, 0.08), color_rgb=(0.25, 0.27, 0.30), roughness=0.45, name="gripper_finger_l")
    reg.add_box_link((0.03, 0.02, 0.08), color_rgb=(0.25, 0.27, 0.30), roughness=0.45, name="gripper_finger_r")
    reg.add_box_link((0.08, 0.08, 0.08), color_rgb=(0.90, 0.24, 0.16), roughness=0.38, name="target_cube")
    assert reg.num_links == 11
    return reg


def make_regimes() -> list[tuple[str, VisualDRCfg | None]]:
    p0_3d = VisualDRCfg(
        enabled=True,
        seed=42,
        extrinsics_pos_jitter_m=(0.015, 0.015, 0.015),
        extrinsics_rpy_jitter_deg=(1.5, 1.5, 1.5),
        fov_jitter_deg=2.5,
        principal_point_jitter_px=(2.0, 2.0),
        enable_link_material_dr=True,
        full_color_link_names=("cube",),
        key_light_dir_jitter_deg=18.0,
        key_light_exposure_range=(0.90, 1.12),
        enable_tabletop_dr=True,
        enable_photometric_dr=False,
        enable_depth_dr=False,
    )
    p0_photo_fast = VisualDRCfg.tabletop_manipulation_preset(seed=42, include_depth_dr=False)
    p0_photo_fast.blur_range = (0.0, 0.0)  # Pure register streaming photometric pass (need_halo=0)

    p0_p1_full = VisualDRCfg.tabletop_manipulation_preset(seed=42, include_depth_dr=True)
    return [
        ("baseline_off", None),
        ("p0_3d_geom_mat", p0_3d),
        ("p0_full_photo_fast", p0_photo_fast),
        ("p0_p1_full_rgbd_halo", p0_p1_full),
    ]


def bench_workload(
    dev: torch.device,
    cap_path: Path,
    label: str,
    res: int,
    n_cams: int,
    dynamic: bool,
    rounds: int,
    iters: int,
) -> list[dict]:
    reg = build_11link_tabletop_manip_registry() if dynamic else None
    regimes = make_regimes()

    pos = torch.zeros((n_cams, 3), dtype=torch.float32, device=dev)
    pos[:, 0] = -0.82
    pos[:, 2] = 0.46
    quat = torch.tensor([[0.980, 0.0, 0.199, 0.0]], dtype=torch.float32, device=dev).expand(n_cams, 4).contiguous()

    links = None
    if dynamic:
        links = torch.zeros((n_cams, 11, 7), dtype=torch.float32, device=dev)
        links[:, :, 3] = 1.0
        links[:, 0, :3] = torch.tensor([0.38, 0.0, 0.0], device=dev)
        for lid in range(1, 8):
            links[:, lid, :3] = torch.tensor([0.16 + 0.03 * lid, -0.10 + 0.02 * lid, 0.08 + 0.05 * lid], device=dev)
        links[:, 8, :3] = torch.tensor([0.38, -0.03, 0.14], device=dev)
        links[:, 9, :3] = torch.tensor([0.38, 0.03, 0.14], device=dev)
        links[:, 10, :3] = torch.tensor([0.40, 0.06, 0.04], device=dev)

    print(f"\n=== Workload: {label} ({res}x{res}, N={n_cams}, dynamic={dynamic}) on {torch.cuda.get_device_name(dev)} ===")
    print(f"{'Regime':<22} | {'Median FPS':>14} | {'Step (ms)':>10} | {'Rel FPS':>9} | {'Peak VRAM':>10}")
    print("-" * 77)

    results: list[dict] = []
    base_fps = None
    for r_name, dr_cfg in regimes:
        if not dynamic and r_name == "p0_3d_geom_mat":
            # In static scenes, only camera extrinsics & intrinsics apply in 3D DR
            dr_cfg = VisualDRCfg(
                enabled=True,
                seed=42,
                extrinsics_pos_jitter_m=(0.02, 0.02, 0.02),
                extrinsics_rpy_jitter_deg=(2.0, 2.0, 2.0),
                fov_jitter_deg=3.0,
                principal_point_jitter_px=(2.0, 2.0),
            )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        cfg = SplitSpaceCameraCfg(capsule_path=cap_path, width=res, height=res, fov_deg=78.0, visual_dr=dr_cfg)
        sensor = SplitSpaceSensor(cfg=cfg, num_envs=n_cams, device=dev, dynamic_meshes=reg)

        for _ in range(10):
            sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        torch.cuda.synchronize(dev)

        round_fps: list[float] = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(iters):
                sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            round_fps.append((n_cams * iters) / dt)

        med_fps = statistics.median(round_fps)
        step_ms = (n_cams / med_fps) * 1000.0
        vram_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        if base_fps is None:
            base_fps = med_fps
        rel_pct = (med_fps / base_fps - 1.0) * 100.0

        row = {
            "gpu": torch.cuda.get_device_name(dev),
            "workload": label,
            "resolution": f"{res}x{res}",
            "num_cams": n_cams,
            "dynamic_11link": dynamic,
            "regime": r_name,
            "median_fps": round(med_fps, 1),
            "round_fps": [round(v, 1) for v in round_fps],
            "step_ms": round(step_ms, 3),
            "rel_vs_baseline_pct": round(rel_pct, 2),
            "peak_vram_gib": round(vram_gib, 3),
        }
        results.append(row)
        print(f"{r_name:<22} | {med_fps:14,.1f} | {step_ms:7.3f} ms | {rel_pct:+8.2f}% | {vram_gib:6.3f} GiB")
        del sensor
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="SpatialRT Visual DR Paired Throughput Benchmark")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--static-envs", type=int, default=16384)
    parser.add_argument("--dyn-envs", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    dev = torch.device(args.device)
    cap_path = Path(tempfile.gettempdir()) / "spatialrt_vdr_bench_arena.npz"
    if not cap_path.exists():
        build_demo_arena_capsule(cap_path, device=dev, face_res=192)

    all_rows: list[dict] = []
    all_rows.extend(bench_workload(dev, cap_path, "static_80x80", 80, args.static_envs, False, args.rounds, args.iters))
    all_rows.extend(bench_workload(dev, cap_path, "dyn_11link_128x128", 128, args.dyn_envs, True, args.rounds, args.iters))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
        print(f"\nSaved Visual DR benchmark receipt -> {out_p}")


if __name__ == "__main__":
    main()
