# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Characterize contact-shadow behavior and material modes on either backend.

Property checks do not certify physical lighting. In particular, shape and link
order probes expose whether this is a geometric shadow or a pose-based effect.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import spatialrt
from benchmarks.validate_render_quality import FOV, rays
from examples.generate_metal_videos import camera_deg, make_room_capsule, to_lh_poses
from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg


def render(capsule, backend, size, center, shadow, *, dummy=True, roughness=-1.0):
    registry = DynamicMeshRegistry()
    states = []
    if dummy:
        registry.add_box_link((0.01, 0.01, 0.01))
        states.append([20, 20, -20, 1, 0, 0, 0])
    registry.add_box_link(size, color_rgb=(0.8, 0.4, 0.15), roughness=roughness)
    states.append([*center, 1, 0, 0, 0])
    cfg = SplitSpaceCameraCfg(
        capsule, width=192, height=144, fov_deg=FOV, offset_pos=(0, 0, 0), contact_shadow=shadow
    )
    sensor = spatialrt.SplitSpaceSensor(cfg, 1, device=backend, dynamic_meshes=registry)
    eye, quat, basis, _ = rays((1.8, -2.2, 1.5), (0, 0, 0.05), 192, 144)
    poses = to_lh_poses(np.asarray(states, np.float32))
    cams = camera_deg(eye, quat, basis)
    if backend != "metal":
        poses, cams = torch.tensor(poses, device=backend), torch.tensor(cams, device=backend)
    try:
        return sensor.render_raw_cuda(cams, poses)[0].detach().cpu().float().numpy().copy()
    finally:
        if hasattr(sensor, "close"):
            sensor.close()


def properties(off, on):
    delta = off[..., :3] - on[..., :3]
    return {
        "finite": bool(np.isfinite(on).all()),
        "depth_bit_exact": bool(np.array_equal(off[..., 3], on[..., 3])),
        "brightened_pixels": int(np.any(delta < -1 / 1024, axis=-1).sum()),
        "darkened_pixels": int((delta.max(axis=-1) > 1 / 255).sum()),
        "max_darkening": float(delta.max()),
    }


def save_view(out, name, off, on):
    delta = np.clip((off[..., :3] - on[..., :3]) * 4, 0, 1)
    cells = np.uint8(np.clip(np.concatenate([off[..., :3], on[..., :3], delta], axis=1), 0, 1) * 255)
    canvas = Image.new("RGB", (cells.shape[1], cells.shape[0] + 24), (20, 24, 32))
    canvas.paste(Image.fromarray(cells), (0, 24))
    ImageDraw.Draw(canvas).text((4, 4), f"{name}: shadow off | shadow on | darkening x4", fill="white")
    canvas.save(out / f"{name}.png")
    np.savez_compressed(out / f"{name}.npz", off=off, on=on)


def run(out, backend):
    out.mkdir(parents=True, exist_ok=True)
    capsule = make_room_capsule(out / "room_25x96.npz", face_res=96)
    report = {"backend": backend, "shadows": {}, "materials": {}}
    pairs = {}
    for name, size, center, dummy in (
        ("small", (0.12, 0.12, 0.12), (0, 0, 0.06), True),
        ("large", (0.6, 0.6, 0.12), (0, 0, 0.06), True),
        ("moved", (0.12, 0.12, 0.12), (0.7, 0, 0.06), True),
        ("single_link", (0.12, 0.12, 0.12), (0, 0, 0.06), False),
    ):
        off, on = [render(capsule, backend, size, center, sh, dummy=dummy) for sh in (False, True)]
        pairs[name] = off, on
        report["shadows"][name] = properties(off, on)
        save_view(out, name, off, on)
    small_off, small_on = pairs["small"]
    large_off, large_on = pairs["large"]
    common_background = np.all(small_off == large_off, axis=-1)
    small_delta = small_off[..., :3] - small_on[..., :3]
    large_delta = large_off[..., :3] - large_on[..., :3]
    report["shadows"]["geometry_sensitivity"] = {
        "common_background_pixels": int(common_background.sum()),
        "darkened_common_background_pixels": int(
            ((small_delta.max(axis=-1) > 1 / 255) & common_background).sum()
        ),
        "max_shadow_delta_change_when_width_grows_5x": float(
            np.abs(small_delta - large_delta)[common_background].max()
        ),
        "note": "Equal deltas mean the shadow footprint ignores caster width on visible background.",
    }
    moved_off, moved_on = pairs["moved"]
    report["shadows"]["changed_shadow_pixels_after_translation"] = int(
        np.any(np.abs(small_delta - (moved_off[..., :3] - moved_on[..., :3])) > 1 / 255, axis=-1).sum()
    )
    materials = {}
    for name, roughness in (("unlit", -1.0), ("diffuse", 1.0), ("glossy", 0.05), ("oak", -2.0)):
        materials[name] = render(
            capsule, backend, (0.7, 0.7, 0.25), (0, 0, 0.125), False, roughness=roughness
        )
    baseline = materials["unlit"]
    for name, frame in materials.items():
        report["materials"][name] = {
            "finite": bool(np.isfinite(frame).all()),
            "depth_bit_exact_vs_unlit": bool(np.array_equal(frame[..., 3], baseline[..., 3])),
            "rgb_changed_pixels_vs_unlit": int(np.any(frame[..., :3] != baseline[..., :3], axis=-1).sum()),
            "rgb_min": float(frame[..., :3].min()),
            "rgb_max": float(frame[..., :3].max()),
        }
    strip = np.uint8(np.clip(np.concatenate([f[..., :3] for f in materials.values()], axis=1), 0, 1) * 255)
    Image.fromarray(strip).save(out / "materials_unlit_diffuse_glossy_oak.png")
    labeled = Image.new("RGB", (strip.shape[1], strip.shape[0] + 28), (20, 24, 32))
    labeled.paste(Image.fromarray(strip), (0, 28))
    draw = ImageDraw.Draw(labeled)
    for i, label in enumerate(("Unlit", "Diffuse", "Glossy", "Oak: separate palette")):
        draw.text((i * 192 + 4, 8), label, fill="white")
    labeled.save(out / "materials_labeled.png")
    np.savez_compressed(out / "materials.npz", **materials)
    report["material_color_input"] = {
        "authored_display_rgb": [0.8, 0.4, 0.15],
        "lit_albedo_decode": "handled centrally by DynamicMeshRegistry, color_space='srgb'",
        "unlit": "display RGB passthrough",
        "oak": "separate procedural palette, not the orange material",
    }
    report["note"] = "Property checks only; no physically accurate shadow or BRDF equivalence claim."
    (out / "material_shadow.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--out", type=Path, default=Path("outputs/render_quality/material_shadow"))
    args = parser.parse_args()
    run(args.out, args.backend)
