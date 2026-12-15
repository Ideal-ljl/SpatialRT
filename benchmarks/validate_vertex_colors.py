# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check vertex colors against float64 ray/triangle barycentrics in object space."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import spatialrt
from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg

WIDTH, HEIGHT, FOV = 137, 99, 74.0
NEAR, FAR = 0.012, 10.0
BACKGROUND = np.array([24, 32, 40], np.uint8)


def cases():
    colors = np.eye(3, dtype=np.float32)
    triangle = np.array([[0.25, -0.15, -0.15], [2, 1, -0.6], [1.2, 0, 0.7]], np.float32)
    face = np.array([[0, 1, 2]], np.int32)
    result = {"tilted_triangle": (triangle, face, colors)}
    for name, first_x in (("near_crossing", 0.005), ("behind_eye", -0.2)):
        verts = np.array([[first_x, -0.5, -0.6], [0.5, 0.5, -0.6], [0.5, 0, 0.4]], np.float32)
        result[name] = (verts, face, colors)
    equal = triangle.copy()
    equal[:, 0] = 1
    result["equal_depth"] = (equal, face, colors)
    quad = np.array([[0.3, -0.8, -0.65], [2.1, 0.8, -0.65], [2.1, 0.8, 0.65], [0.3, -0.8, 0.65]], np.float32)
    quad[:, 2] += 0.017
    # An affine field on a planar quad must be independent of its chosen diagonal.
    quad_colors = np.array([[0.1, 0.1, 0.3], [0.9, 0.1, 0.3], [0.9, 0.9, 0.3], [0.1, 0.9, 0.3]], np.float32)
    result["quad_diagonal_a"] = (quad, np.array([[0, 1, 2], [0, 2, 3]], np.int32), quad_colors)
    result["quad_diagonal_b"] = (quad, np.array([[0, 1, 3], [1, 2, 3]], np.int32), quad_colors)
    result["constant_color"] = (triangle, face, np.tile([0.8, 0.2, 0.1], (3, 1)).astype(np.float32))
    return result


def reference(vertices, faces, colors, mode):
    focal = WIDTH / (2 * math.tan(math.radians(FOV / 2)))
    x, y = np.meshgrid(
        (np.arange(WIDTH) + 0.5 - WIDTH / 2) / focal,
        (HEIGHT / 2 - np.arange(HEIGHT) - 0.5) / focal,
    )
    directions = np.stack([np.ones_like(x), -x, y], -1)
    depth = np.full((HEIGHT, WIDTH), FAR)
    if mode == "lightfield":
        depth /= np.linalg.norm(directions, axis=-1)
    rgb = np.broadcast_to(BACKGROUND / 255, (HEIGHT, WIDTH, 3)).copy()
    foreground = np.zeros((HEIGHT, WIDTH), bool)
    for ids in faces:
        a, b, c = np.asarray(vertices, np.float64)[ids]
        ab, ac = b - a, c - a
        p = np.cross(directions, ac)
        det = p @ ab
        inv = np.divide(1, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
        u = (p @ -a) * inv
        q = np.cross(-a, ab)
        v = (directions @ q) * inv
        t = float(ac @ q) * inv
        hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= NEAR) & (t < depth)
        weights = np.stack([1 - u - v, u, v], -1)
        rgb[hit] = (weights @ np.asarray(colors, np.float64)[ids])[hit]
        depth[hit] = t[hit]
        foreground |= hit
    return np.concatenate([rgb, depth[..., None]], -1), foreground


def render(vertices, faces, colors, backend, mode, *, color_space="srgb", roughness=-1):
    registry = DynamicMeshRegistry()
    registry.add_link_mesh(
        vertices, faces, vertex_colors_rgb=colors, roughness=roughness, color_space=color_space
    )
    camera = np.zeros((1, 6), np.float32)
    poses = np.array([[[0, 0, 0, 0, 0, 0, 1]]], np.float32)
    if backend != "metal":
        camera, poses = torch.tensor(camera, device=backend), torch.tensor(poses, device=backend)
    with tempfile.TemporaryDirectory() as tmp:
        if mode == "gbuffer":
            sensor = spatialrt.GBufferSplitSpaceSensor(
                registry,
                np.tile(BACKGROUND, (1, HEIGHT, WIDTH, 1)),
                np.full((1, HEIGHT, WIDTH), FAR * 100, np.float32),
                1,
                fov_deg=FOV,
                device=backend,
            )

            def draw(rgbd):
                return sensor.render(poses, camera, rgbd=rgbd)
        else:
            path = Path(tmp) / "constant.npz"
            spatialrt.SceneCapsule(
                np.zeros((1, 3), np.float32),
                np.tile(BACKGROUND, (1, 6, 4, 4, 1)),
                np.full((1, 6, 4, 4), FAR * 100, np.float32),
            ).save(path)
            sensor = spatialrt.SplitSpaceSensor(
                SplitSpaceCameraCfg(path, width=WIDTH, height=HEIGHT, fov_deg=FOV, offset_pos=(0, 0, 0)),
                1,
                device=backend,
                dynamic_meshes=registry,
            )

            def draw(rgbd):
                return sensor.render_raw_cuda(camera, poses, rgbd=rgbd)

        try:
            rgbd = draw(True)[0].detach().cpu().float().numpy().copy()
            rgb = draw(False)[0].detach().cpu().numpy().copy()
        finally:
            if hasattr(sensor, "close"):
                sensor.close()
    return rgbd, rgb


def metrics(actual, rgb, expected, foreground):
    error = np.abs(actual[..., :3][foreground] - expected[..., :3][foreground])
    rgb_error = np.abs(rgb.astype(float)[foreground] - expected[..., :3][foreground] * 255)
    row = {
        "foreground_pixels": int(foreground.sum()),
        "foreground_rgb_mae": float(error.mean()),
        "foreground_rgb_max": float(error.max()),
        "uint8_max_error_levels": float(rgb_error.max()),
        "depth_max_error_mm": float(np.abs(actual[..., 3] - expected[..., 3]).max() * 1000),
        "finite": bool(np.isfinite(actual).all()),
    }
    row["pass"] = bool(
        row["finite"]
        and row["foreground_rgb_max"] < 0.001
        and row["uint8_max_error_levels"] < 0.51
        and row["depth_max_error_mm"] < 4.1
    )
    return row


def run(backend, out, baseline=None):
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    report = {"backend": backend, "cases": {}}
    for mode in ("gbuffer", "lightfield"):
        for name, (vertices, faces, colors) in cases().items():
            actual, rgb = render(vertices, faces, colors, backend, mode)
            expected, foreground = reference(vertices, faces, colors, mode)
            key = f"{mode}_{name}"
            row = metrics(actual, rgb, expected, foreground)
            report["cases"][key] = row
            np.savez_compressed(
                out / f"{key}.npz", actual=actual, rgb=rgb, reference=expected, foreground=foreground
            )
            panels = [("After" if baseline else "Rendered", actual), ("Ray reference", expected)]
            if baseline:
                before = np.load(baseline / f"{key}.npz")["actual"]
                panels.insert(0, ("Before", before))
            canvas = Image.new("RGB", (WIDTH * 3 * len(panels), HEIGHT * 3 + 44), (20, 24, 32))
            draw = ImageDraw.Draw(canvas)
            draw.text((5, 3), key, fill="white")
            for i, (label, pixels) in enumerate(panels):
                x = i * WIDTH * 3
                draw.text((x + 5, 22), label, fill="white")
                image = Image.fromarray(np.uint8(np.clip(pixels[..., :3], 0, 1) * 255 + 0.5))
                canvas.paste(image.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST), (x, 44))
            canvas.save(out / f"{key}.png")
            print(key, json.dumps(row), flush=True)
    (out / "vertex_colors.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--source-dir", type=Path, help="Optional preserved shader sources for before/after checks"
    )
    args = parser.parse_args()
    with ExitStack() as stack:
        if args.source_dir:
            if args.backend == "metal":
                stack.enter_context(
                    patch("spatialrt.ops.metal.get_metal_source_dir", return_value=args.source_dir)
                )
            else:
                stack.enter_context(
                    patch(
                        "spatialrt.ops.compiler.get_cuda_source_path",
                        return_value=args.source_dir / "splitspace_kernels.cu",
                    )
                )
        run(args.backend, args.out, args.baseline)
