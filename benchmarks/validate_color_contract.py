# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Absolute RGB validation with float64 lighting and independent object-space ray intersections.

Checks the documented SpatialRT lighting model, not physical equivalence to a
different renderer. Reference conversion does not call production color helpers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.validate_vertex_colors import cases, metrics, reference, render


def palettes():
    result = {
        "dark": np.array([[0, 0.02, 0.04], [0.03, 0.05, 0.1], [0.1, 0.02, 0]], np.float32),
        "neutral": np.repeat(np.array([[0.04], [0.5], [1]], np.float32), 3, axis=1),
        "saturated": np.eye(3, dtype=np.float32),
        "pastel": np.array([[0.9, 0.6, 0.7], [0.5, 0.9, 0.8], [0.7, 0.6, 1]], np.float32),
    }
    rng = np.random.default_rng(187)
    for i in range(4):
        result[f"random_{i}"] = rng.uniform(0, 1, (3, 3)).astype(np.float32)
    return result


def shade_reference(vertices, display_colors, roughness, exposure):
    colors = np.asarray(display_colors, np.float64)
    if roughness < 0:
        return colors
    albedo = np.array(
        [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in colors.flat]
    ).reshape(colors.shape)

    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    vertices = np.asarray(vertices, np.float64) * [1, -1, 1]
    # Registry flips the winding when changing handedness.
    normal = unit(np.cross(vertices[2] - vertices[0], vertices[1] - vertices[0]))
    view = unit(-vertices)
    normals = np.where((view @ normal)[:, None] < 0, -normal, normal)
    sun, fill = unit(np.array([-0.48, -0.36, 0.80])), unit(np.array([0.42, 0.55, 0.72]))
    hemi = 0.5 * normals[:, 2:3] + 0.5
    ambient = [0.30, 0.31, 0.33] + hemi * [0.16, 0.16, 0.17] + (1 - hemi) * [0.08, 0.06, 0.03]
    irradiance = ambient + (0.68 * np.maximum(normals @ sun, 0))[:, None] * [1.04, 1, 0.94]
    irradiance += (0.28 * np.maximum(normals @ fill, 0))[:, None] * [0.94, 0.97, 1.04]
    spec = (0.06 + 0.12 * (1 - roughness)) * np.maximum(
        np.sum(normals * unit(sun + view), axis=-1), 0
    ) ** max(8, 96 * (1 - roughness))
    light = (albedo * irradiance + spec[:, None]) * exposure
    mapped = np.clip(light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14), 0, 1)
    return np.array(
        [12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in mapped.flat]
    ).reshape(mapped.shape)


def configurations():
    for mode in ("gbuffer", "lightfield"):
        for view in ("tilted_triangle", "near_crossing"):
            for roughness in (-1, 0.05, 0.4, 1):
                for palette, colors in palettes().items():
                    yield mode, view, roughness, palette, colors


def check(backend, mode, view, roughness, colors):
    vertices, faces, _ = cases()[view]
    actual, rgb = render(vertices, faces, colors, backend, mode, roughness=roughness)
    encoded = shade_reference(vertices, colors, roughness, 0.96 if mode == "gbuffer" else 0.98)
    expected, foreground = reference(vertices, faces, encoded, mode)
    return metrics(actual, rgb, expected, foreground), actual, expected


def run(backend, out):
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    report = {
        "backend": backend,
        "reference": "float64 lighting + independent ray intersections",
        "cases": {},
    }
    panels = []
    for mode, view, roughness, palette, colors in configurations():
        key = f"{mode}_{view}_{roughness}_{palette}"
        row, actual, expected = check(backend, mode, view, roughness, colors)
        report["cases"][key] = row
        if mode == "gbuffer" and view == "tilted_triangle" and roughness == 0.4:
            panels.append((palette, actual, expected))
        if not row["pass"]:
            np.savez_compressed(out / f"{key}.npz", actual=actual, reference=expected)
    w, h = panels[0][1].shape[1], panels[0][1].shape[0]
    canvas = Image.new("RGB", (2 * w * 2, len(panels) * (h * 2 + 24)), (20, 24, 32))
    draw = ImageDraw.Draw(canvas)
    for i, (name, actual, expected) in enumerate(panels):
        y = i * (h * 2 + 24)
        draw.text((4, y + 4), f"{name}: native | independent reference", fill="white")
        pair = np.uint8(
            np.clip(np.concatenate([actual[..., :3], expected[..., :3]], axis=1), 0, 1) * 255 + 0.5
        )
        canvas.paste(Image.fromarray(pair).resize((w * 4, h * 2), Image.Resampling.NEAREST), (0, y + 24))
    canvas.save(out / "color_matrix.png")
    report["passed"] = sum(row["pass"] for row in report["cases"].values())
    (out / "color_contract.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "total": len(report["cases"]),
                "max_foreground_rgb_error": max(r["foreground_rgb_max"] for r in report["cases"].values()),
            },
            indent=2,
        )
    )
    return report["passed"] == len(report["cases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.backend, args.out) else 1)
