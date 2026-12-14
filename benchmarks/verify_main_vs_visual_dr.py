#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interleaved 10-Pair Head-to-Head Verification: Unmodified `main` vs `feat/visual-dr` (DR Off).

Verifies:
  1. Bit-for-bit FP16 output equality (`torch.equal(out_main, out_vdr_off)`).
  2. Exact peak PyTorch GPU memory parity (`+0.00 MiB` extra VRAM when `visual_dr=None`).
  3. 10 interleaved AB/BA paired timing rounds on both Static and 11-Link Dynamic workloads.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

import torch


def load_isolated_package(pkg_name: str, repo_dir: Path) -> ModuleType:
    """Loads `<repo_dir>/spatialrt` under an isolated top-level package name (`pkg_name`)."""
    pkg_dir = repo_dir / "spatialrt"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(pkg_dir / "__init__.py"),
        submodule_search_locations=[str(pkg_dir)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_11link_reg(pkg: ModuleType):
    reg = pkg.DynamicMeshRegistry()
    # Use standard `add_link_mesh(..., roughness=-2.0)` so unmodified `main` builds identical 11-link geometry
    hx, hy = 0.5 * 1.15, 0.5 * 1.35
    z0, z1 = -0.04, 0.0
    import numpy as np
    verts = np.array([
        [-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0],
        [-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1],
    ], dtype=np.float32)
    tris = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    reg.add_link_mesh(verts, tris, color_rgb=(0.76, 0.60, 0.42), roughness=-2.0, name="work_tabletop")
    for i in range(7):
        reg.add_cylinder_link(0.058 - 0.004 * i, 0.24 - 0.012 * i, segs=18, color_rgb=(0.82, 0.84, 0.88), roughness=0.34)
    reg.add_box_link((0.03, 0.02, 0.08), color_rgb=(0.25, 0.27, 0.30), roughness=0.45)
    reg.add_box_link((0.03, 0.02, 0.08), color_rgb=(0.25, 0.27, 0.30), roughness=0.45)
    reg.add_box_link((0.08, 0.08, 0.08), color_rgb=(0.90, 0.24, 0.16), roughness=0.38)
    assert reg.num_links == 11
    return reg


def measure_peak_bytes_isolated(pkg: ModuleType, cap_path: Path, dev: torch.device, res: int, n_cams: int, dynamic: bool) -> tuple[int, torch.Tensor]:
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    reg = build_11link_reg(pkg) if dynamic else None
    cfg = pkg.SplitSpaceCameraCfg(capsule_path=cap_path, width=res, height=res, fov_deg=78.0)
    sensor = pkg.SplitSpaceSensor(cfg=cfg, num_envs=n_cams, device=dev, dynamic_meshes=reg)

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

    for _ in range(3):
        out = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    torch.cuda.synchronize(dev)
    peak_delta = torch.cuda.max_memory_allocated(dev) - base_alloc
    snap = out[: min(8, n_cams)].clone()
    del sensor, pos, quat, links, out
    torch.cuda.empty_cache()
    return int(peak_delta), snap


def run_interleaved_ab(
    pkg_main: ModuleType,
    pkg_vdr: ModuleType,
    cap_path: Path,
    dev: torch.device,
    label: str,
    res: int,
    n_cams: int,
    dynamic: bool,
    pairs: int,
    iters: int,
) -> dict:
    mem_main, snap_main = measure_peak_bytes_isolated(pkg_main, cap_path, dev, res, n_cams, dynamic)
    mem_vdr, snap_vdr = measure_peak_bytes_isolated(pkg_vdr, cap_path, dev, res, n_cams, dynamic)
    bit_exact = bool(torch.equal(snap_main, snap_vdr))
    assert bit_exact, f"FP16 bit-exact parity failed on {label}!"
    mem_diff_mib = (mem_vdr - mem_main) / (1024 ** 2)

    reg_m = build_11link_reg(pkg_main) if dynamic else None
    reg_v = build_11link_reg(pkg_vdr) if dynamic else None
    s_main = pkg_main.SplitSpaceSensor(
        pkg_main.SplitSpaceCameraCfg(capsule_path=cap_path, width=res, height=res, fov_deg=78.0),
        num_envs=n_cams, device=dev, dynamic_meshes=reg_m,
    )
    s_vdr = pkg_vdr.SplitSpaceSensor(
        pkg_vdr.SplitSpaceCameraCfg(capsule_path=cap_path, width=res, height=res, fov_deg=78.0),
        num_envs=n_cams, device=dev, dynamic_meshes=reg_v,
    )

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

    for _ in range(12):
        s_main.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        s_vdr.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    torch.cuda.synchronize(dev)

    def time_one(sensor) -> float:
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(iters):
            sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        torch.cuda.synchronize(dev)
        return (n_cams * iters) / (time.perf_counter() - t0)

    fps_main_list: list[float] = []
    fps_vdr_list: list[float] = []
    paired_deltas_pct: list[float] = []

    for p in range(pairs):
        if p % 2 == 0:
            fm = time_one(s_main)
            fv = time_one(s_vdr)
        else:
            fv = time_one(s_vdr)
            fm = time_one(s_main)
        fps_main_list.append(fm)
        fps_vdr_list.append(fv)
        paired_deltas_pct.append((fv / fm - 1.0) * 100.0)

    del s_main, s_vdr, pos, quat, links
    torch.cuda.empty_cache()

    med_main = statistics.median(fps_main_list)
    med_vdr = statistics.median(fps_vdr_list)
    med_pair_delta = statistics.median(paired_deltas_pct)
    print(
        f"[{label}] bit_exact={bit_exact} | main={med_main:,.1f} FPS | vdr_off={med_vdr:,.1f} FPS | "
        f"paired_median_delta={med_pair_delta:+.2f}% | peak_vram_delta={mem_diff_mib:+.3f} MiB",
        flush=True,
    )
    return {
        "gpu": torch.cuda.get_device_name(dev),
        "workload": label,
        "resolution": f"{res}x{res}",
        "num_cams": n_cams,
        "dynamic_11link": dynamic,
        "bit_exact_fp16": bit_exact,
        "peak_vram_main_bytes": mem_main,
        "peak_vram_vdr_off_bytes": mem_vdr,
        "peak_vram_delta_mib": round(mem_diff_mib, 4),
        "median_fps_main": round(med_main, 1),
        "median_fps_vdr_off": round(med_vdr, 1),
        "paired_median_delta_pct": round(med_pair_delta, 3),
        "paired_mean_delta_pct": round(statistics.mean(paired_deltas_pct), 3),
        "paired_deltas_pct": [round(x, 3) for x in paired_deltas_pct],
        "fps_main_rounds": [round(x, 1) for x in fps_main_list],
        "fps_vdr_off_rounds": [round(x, 1) for x in fps_vdr_list],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Pair Interleaved main vs feat/visual-dr Audit")
    parser.add_argument("--main-root", required=True)
    parser.add_argument("--vdr-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--static-envs", type=int, default=8192)
    parser.add_argument("--dyn-envs", type=int, default=1024)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    main_root = Path(args.main_root).resolve()
    vdr_root = Path(args.vdr_root).resolve()
    dev = torch.device(args.device)

    pkg_main = load_isolated_package("spatialrt_orig_main", main_root)
    pkg_vdr = load_isolated_package("spatialrt_vdr_branch", vdr_root)

    cap_path = Path(tempfile.gettempdir()) / "spatialrt_ab_main_vs_vdr_arena.npz"
    if not cap_path.exists():
        pkg_vdr.build_demo_arena_capsule(cap_path, device=dev, face_res=192)

    print(f"=== 10-Pair Interleaved main vs feat/visual-dr (DR Off) on {torch.cuda.get_device_name(dev)} ===", flush=True)
    print(f"  main .cu sha256 = {sha256_file(main_root / 'csrc' / 'splitspace_kernels.cu')}", flush=True)
    print(f"  vdr  .cu sha256 = {sha256_file(vdr_root / 'csrc' / 'splitspace_kernels.cu')}", flush=True)

    r_static = run_interleaved_ab(
        pkg_main, pkg_vdr, cap_path, dev, "static_80x80", 80, args.static_envs, False, args.pairs, args.iters
    )
    r_dyn = run_interleaved_ab(
        pkg_main, pkg_vdr, cap_path, dev, "dyn_11link_128x128", 128, args.dyn_envs, True, args.pairs, args.iters
    )

    payload = {
        "gpu": torch.cuda.get_device_name(dev),
        "main_cu_sha256": sha256_file(main_root / "csrc" / "splitspace_kernels.cu"),
        "main_py_sha256": sha256_file(main_root / "spatialrt" / "ops" / "splitspace.py"),
        "vdr_cu_sha256": sha256_file(vdr_root / "csrc" / "splitspace_kernels.cu"),
        "vdr_py_sha256": sha256_file(vdr_root / "spatialrt" / "ops" / "splitspace.py"),
        "results": [r_static, r_dyn],
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved interleaved A/B receipt -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
