# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpatialRT Command-Line Interface (`spatialrt info`, `compile`, `inspect`, `smoke-test`, `benchmark`)."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from .version import __version__


def _cmd_info(_args: argparse.Namespace) -> int:
    from .ops.compiler import get_runtime_diagnostics

    diag = {"spatialrt_version": __version__, **get_runtime_diagnostics()}
    print(json.dumps(diag, indent=2))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    if str(args.device).lower().startswith("metal"):
        from .ops.compiler import ensure_spatialrt_metal_lib

        t0 = time.perf_counter()
        so_path = ensure_spatialrt_metal_lib(force_recompile=args.force)
        print(f"[SpatialRT] Compiled SplitSpace Metal library in {time.perf_counter() - t0:.2f}s -> {so_path}")
    else:
        from .ops.compiler import ensure_spatialrt_cuda_lib

        t0 = time.perf_counter()
        so_path = ensure_spatialrt_cuda_lib(device=args.device, force_recompile=args.force)
        print(f"[SpatialRT] Compiled & staged SplitSpace CUDA library in {time.perf_counter() - t0:.2f}s -> {so_path}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .world.capsule import SceneCapsule

    cap = SceneCapsule.load(args.capsule)
    print(json.dumps(cap.summary().__dict__, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    import torch

    from .baker.mesh_baker import build_demo_arena_capsule
    from .ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg, SplitSpaceSensor

    requested = str(args.device).lower()
    if requested == "auto":
        requested = "metal" if platform.system() == "Darwin" else "cuda:0"
    is_metal = requested == "metal"
    if is_metal:
        if platform.system() != "Darwin":
            raise ValueError("The Metal smoke test requires macOS.")
        dev = torch.device("cpu")
    else:
        dev = torch.device(requested)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("The smoke test requires CUDA or native Metal; use --device cuda:0 or metal.")
    num_envs = args.num_envs if args.num_envs is not None else (64 if is_metal else 1024)
    if num_envs <= 0:
        raise ValueError("--num-envs must be positive.")
    print(f"[SpatialRT v{__version__}] Preparing smoke test for {requested}...", flush=True)

    # Metal renders directly through Metal.framework; its poses and baker live on CPU.
    # Reuse a supplied capsule to avoid repeating the offline bake during smoke tests.
    with tempfile.TemporaryDirectory(prefix="spatialrt_smoke_") as tmp_dir:
        cap_path = args.capsule or Path(tmp_dir) / "arena.npz"
        if args.capsule is None:
            t0 = time.perf_counter()
            build_demo_arena_capsule(cap_path, device=dev, face_res=32 if is_metal else 160)
            print(f"  [1/3] Baked 16-probe RGB-D + ESDF arena on {dev} in {time.perf_counter() - t0:.2f}s")
        else:
            print(f"  [1/3] Loading scene capsule: {cap_path}")
        cfg = SplitSpaceCameraCfg(capsule_path=cap_path, width=128, height=128, fov_deg=78.0)
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.45, 0.12), name="target_cube")
        reg.add_cylinder_link(0.18, 0.45, color_rgb=(0.18, 0.72, 0.88), name="peer_robot")
        sensor = SplitSpaceSensor(cfg=cfg, num_envs=num_envs, device=requested, dynamic_meshes=reg)

    try:
        return _run_smoke_render(sensor, dev, num_envs, is_metal)
    finally:
        if is_metal:
            sensor.close()


def _run_smoke_render(sensor, dev, num_envs: int, is_metal: bool) -> int:
    import torch

    device_name = sensor.device_name if is_metal else torch.cuda.get_device_name(dev)
    print(f"  Rendering on {device_name}...", flush=True)
    if not is_metal:
        torch.cuda.reset_peak_memory_stats(dev)
    pos = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)
    pos[:, 0] = -1.2
    pos[:, 2] = 0.42
    quat = torch.zeros((num_envs, 4), dtype=torch.float32, device=dev)
    quat[:, 0] = 1.0

    links = torch.zeros((num_envs, 2, 7), dtype=torch.float32, device=dev)
    links[:, 0, :3] = torch.tensor([1.0, 0.2, 0.18], device=dev)
    links[:, 0, 3] = 1.0
    links[:, 1, :3] = torch.tensor([1.5, -0.4, 0.25], device=dev)
    links[:, 1, 3] = 1.0

    for _ in range(10):
        rgbd = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    if not is_metal:
        torch.cuda.synchronize(dev)

    t1 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        rgbd = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
    if not is_metal:
        torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t1
    fps = (num_envs * iters) / dt
    if tuple(rgbd.shape) != (num_envs, 128, 128, 4) or not torch.isfinite(rgbd).all():
        raise RuntimeError("Smoke test produced an invalid RGB-D frame.")
    if not (rgbd[..., 3] > 0).any():
        raise RuntimeError("Smoke test produced no positive depth values.")
    esdf = sensor.query_esdf_clearance_m(pos[:4]).cpu().tolist() if sensor.has_esdf else "not in capsule"
    if is_metal:
        # This backend bypasses the PyTorch MPS allocator; do not report MPS usage as VRAM.
        memory = f"Metal recommended working set: {sensor._native.recommended_working_set / (1024 ** 3):.2f} GiB"
    else:
        memory = f"Peak VRAM: {torch.cuda.max_memory_allocated(dev) / (1024 ** 3):.2f} GiB"

    print(f"  [2/3] Output RGB-D shape={tuple(rgbd.shape)} dtype={rgbd.dtype} mean_depth={float(rgbd[..., 3].float().mean()):.2f}m")
    print(f"  [3/3] Throughput ({num_envs} envs @ 128x128): {fps:,.1f} FPS/GPU | {memory} | ESDF={esdf}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="spatialrt", description="SpatialRT CUDA/Metal Embodied Interaction Engine CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Print SpatialRT version, CUDA compiler, and GPU diagnostics")

    p_comp = sub.add_parser("compile", help="Compile the SplitSpace CUDA or Metal native library")
    p_comp.add_argument("--device", default="cuda:0")
    p_comp.add_argument("--force", action="store_true")

    p_insp = sub.add_parser("inspect", help="Validate and inspect a SpatialRT Scene Capsule (.npz)")
    p_insp.add_argument("capsule", help="Path to .npz scene capsule")

    p_smk = sub.add_parser("smoke-test", help="Validate RGB-D rendering and benchmark CUDA or native Metal FPS")
    p_smk.add_argument("--device", default="auto", help="auto (Metal on macOS, CUDA elsewhere), metal, or cuda:N")
    p_smk.add_argument("--num-envs", type=int, default=None, help="Batch size (default: 64 for Metal, 1024 for CUDA)")
    p_smk.add_argument("--capsule", type=Path, help="Use an existing .npz capsule instead of baking an arena")

    args = parser.parse_args()
    if args.command == "info":
        return _cmd_info(args)
    if args.command == "compile":
        return _cmd_compile(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "smoke-test":
        try:
            return _cmd_smoke_test(args)
        except ValueError as exc:
            parser.error(str(exc))

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
