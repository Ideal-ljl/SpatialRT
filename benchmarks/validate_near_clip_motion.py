# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Move a triangle through the eye/near planes and compare every frame to ray hits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

import spatialrt
from benchmarks.validate_render_quality import BG, FAR, FOV, metrics, montage, rays, triangle_reference
from examples.generate_metal_videos import camera_deg
from spatialrt.ops.splitspace import DynamicMeshRegistry


def run(out, backend, frames):
    out.mkdir(parents=True, exist_ok=True)
    vertices = np.array([[0.005, -0.5, -0.3], [0.5, 0.5, -0.3], [0.5, 0, 0.7]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    registry = DynamicMeshRegistry()
    registry.add_link_mesh(vertices, faces, color_rgb=(0.9, 0.2, 0.1), roughness=-1.0)
    sensor = spatialrt.GBufferSplitSpaceSensor(
        registry,
        np.tile(np.uint8(BG * 255 + 0.5), (1, 96, 128, 1)),
        np.full((1, 96, 128), FAR * 100, np.float32),
        1,
        fov_deg=FOV,
        device=backend,
    )
    eye, quat, basis, directions = rays((0, 0, 0.3), (2, 0, 0.3))
    cams = camera_deg(eye, quat, basis)
    if backend != "metal":
        cams = torch.tensor(cams, device=backend)
    rows = []
    snapshots = {}
    try:
        with imageio.get_writer(out / "near_clip_motion.mp4", fps=24, macro_block_size=None) as writer:
            for i, shift in enumerate(np.linspace(-0.65, 0.55, frames)):
                poses = np.array([[[shift * 100, 0, 0, 0, 0, 0, 1]]], np.float32)
                if backend != "metal":
                    poses = torch.tensor(poses, device=backend)
                actual = sensor.render(poses, cams)[0].detach().cpu().float().numpy().copy()
                reference = triangle_reference(vertices + np.array([shift, 0, 0]), faces, eye, directions)
                row = metrics(actual, reference)
                row["frame"] = i
                row["shift_m"] = float(shift)
                rows.append(row)
                writer.append_data(
                    montage(actual, reference, f"Near-plane motion, frame {i}, shift={shift:.3f}m")
                )
                if i in (0, frames // 4, frames // 2, 3 * frames // 4, frames - 1):
                    snapshots[f"actual_{i}"] = actual
                    snapshots[f"reference_{i}"] = reference
    finally:
        if hasattr(sensor, "close"):
            sensor.close()
    report = {
        "backend": backend,
        "frames": rows,
        "pass": all(r["pass"] for r in rows),
        "failed_frames": sum(not r["pass"] for r in rows),
        "worst_depth_mae_mm": max(r["depth_mae_mm"] for r in rows),
        "worst_depth_max_mm": max(r["depth_max_mm"] for r in rows),
    }
    (out / "near_clip_motion.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "near_clip_motion_samples.npz", **snapshots)
    print(json.dumps({k: v for k, v in report.items() if k != "frames"}, indent=2))
    return report["pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--out", type=Path, default=Path("outputs/near_clip_fix/metal"))
    parser.add_argument("--frames", type=int, default=96)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.out, args.backend, args.frames) else 1)
