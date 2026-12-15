# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent RGB-D, temporal, clipping, and capacity validation.

Run on macOS: python -m benchmarks.validate_render_quality --backend metal
Reference rays are NumPy analytic intersections, independent of SpatialRT kernels.
Failures are recorded, not suppressed; stress cases intentionally probe limits.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter

import spatialrt
from examples.generate_metal_videos import (
    camera_deg,
    camera_pose,
    depth_color,
    make_room_capsule,
    to_lh_poses,
    trace_room,
    uv_sphere,
)
from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg

FOV = 74.0
BG = np.array([0.12, 0.16, 0.20], dtype=np.float32)
FAR = 10.0


def quaternion(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], np.float32)


def rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rays(eye, target, width=128, height=96):
    eye, quat, basis = camera_pose(np.array(eye), np.array(target))
    fwd, right, up = basis
    focal = width / (2 * math.tan(math.radians(FOV / 2)))
    x, y = np.meshgrid(
        (np.arange(width) + 0.5 - width / 2) / focal, (height / 2 - np.arange(height) - 0.5) / focal
    )
    directions = fwd + x[..., None] * right + y[..., None] * up
    return eye, quat, basis, directions.astype(np.float64)


def box(size, center, color=(0.9, 0.1, 0.1), yaw=0.0):
    return {
        "size": np.array(size),
        "center": np.array(center),
        "color": np.array(color),
        "quat": quaternion(yaw),
    }


def box_reference(boxes, eye, directions):
    depth = np.full(directions.shape[:2], FAR, dtype=np.float64)
    rgb = np.broadcast_to(BG, depth.shape + (3,)).copy()
    for b in boxes:
        rot = rotation(b["quat"])
        o = (eye - b["center"]) @ rot
        d = directions @ rot
        inv = np.divide(1.0, d, out=np.full_like(d, 1e15), where=np.abs(d) > 1e-12)
        t0 = (-b["size"] / 2 - o) * inv
        t1 = (b["size"] / 2 - o) * inv
        enter = np.minimum(t0, t1).max(axis=-1)
        leave = np.maximum(t0, t1).min(axis=-1)
        t = np.where(enter >= 0.012, enter, leave)
        hit = (leave >= enter) & (t >= 0.012) & (t < depth)
        depth[hit] = t[hit]
        rgb[hit] = b["color"]
    return np.concatenate([rgb, depth[..., None]], axis=-1).astype(np.float32)


def triangle_reference(vertices, faces, eye, directions, color=(0.9, 0.2, 0.1)):
    # Double-sided Moller-Trumbore; directions are unnormalized so t is planar depth.
    d = directions.reshape(-1, 3)
    depth = np.full(len(d), FAR)
    for face in faces:
        a, b, c = vertices[face]
        e1, e2 = b - a, c - a
        p = np.cross(d, e2)
        det = p @ e1
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
        tvec = eye - a
        u = (p @ tvec) * inv
        q = np.cross(tvec, e1)
        v = (d @ q) * inv
        t = np.dot(e2, q) * inv
        hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0.012)
        depth = np.minimum(depth, np.where(hit, t, FAR))
    depth = depth.reshape(directions.shape[:2])
    rgb = np.broadcast_to(BG, depth.shape + (3,)).copy()
    rgb[depth < FAR] = color
    return np.concatenate([rgb, depth[..., None]], axis=-1).astype(np.float32)


def metrics(actual, reference, *, photometric=True):
    a, r = actual.astype(np.float64), reference.astype(np.float64)
    err = np.abs(a[..., 3] - r[..., 3])
    fg_a, fg_r = a[..., 3] < FAR - 0.01, r[..., 3] < FAR - 0.01
    union = fg_a | fg_r
    smooth = maximum_filter(r[..., 3], 3) - minimum_filter(r[..., 3], 3) < 0.05
    interior = smooth & fg_r & fg_a
    rgb_error = np.abs(a[..., :3] - r[..., :3])
    mse = np.mean(rgb_error**2)
    result = {
        "finite": bool(np.isfinite(a).all()),
        "depth_mae_mm": float(err.mean() * 1000),
        "depth_p95_mm": float(np.percentile(err, 95) * 1000),
        "depth_max_mm": float(err.max() * 1000),
        "depth_bad_20mm_fraction": float((err > 0.02).mean()),
        "interior_p95_mm": float(np.percentile(err[interior], 95) * 1000) if interior.any() else None,
        "foreground_iou": float((fg_a & fg_r).sum() / union.sum()) if union.any() else 1.0,
        "missed_foreground_fraction": float((fg_r & ~fg_a).sum() / max(1, fg_r.sum())),
        "reference_foreground_pixels": int(fg_r.sum()),
        "rgb_mae": float(rgb_error.mean()),
        "rgb_psnr_db": float(-10 * math.log10(max(mse, 1e-12))),
        "rgb_threshold_applies": photometric,
    }
    result["pass"] = bool(
        result["finite"]
        and result["depth_bad_20mm_fraction"] < 0.01
        and result["foreground_iou"] > 0.98
        and (not photometric or result["rgb_mae"] < 1 / 255)
    )
    return result


def montage(actual, reference, title):
    h, w = actual.shape[:2]

    def rgb(a):
        return np.uint8(np.clip(a[..., :3], 0, 1) * 255 + 0.5)

    e = np.clip(np.abs(actual[..., 3] - reference[..., 3]) / 0.05, 0, 1)
    heat = np.stack([e * 255, np.zeros_like(e), (1 - e) * 80], -1).astype(np.uint8)
    cells = [
        rgb(actual),
        rgb(reference),
        depth_color(actual[..., 3], FAR),
        depth_color(reference[..., 3], FAR),
        heat,
    ]
    canvas = Image.new("RGB", (5 * w, h + 48), (20, 24, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), title, fill="white")
    for i, (cell, label) in enumerate(
        zip(
            cells,
            ["SpatialRT RGB", "Reference RGB", "SpatialRT depth", "Reference depth", "Depth error: red>=5cm"],
        )
    ):
        canvas.paste(Image.fromarray(cell), (i * w, 32))
        draw.text((i * w + 2, 17), label, fill="white")
    return np.asarray(canvas)


class BoxRenderer:
    def __init__(self, boxes, backend="metal", width=128, height=96, shaded=False):
        self.backend, self.width, self.height = backend, width, height
        reg = DynamicMeshRegistry()
        for b in boxes:
            reg.add_box_link(tuple(b["size"]), color_rgb=tuple(b["color"]), roughness=0.4 if shaded else -1.0)
        self.sensor = spatialrt.GBufferSplitSpaceSensor(
            reg,
            np.tile(np.uint8(BG * 255 + 0.5), (1, height, width, 1)),
            np.full((1, height, width), FAR * 100, np.float32),
            1,
            fov_deg=FOV,
            device=backend,
        )

    def render(self, boxes, eye, target):
        eye, quat, basis, directions = rays(eye, target, self.width, self.height)
        states = np.array([np.r_[b["center"], b["quat"]] for b in boxes], np.float32)
        poses, cams = to_lh_poses(states), camera_deg(eye, quat, basis)
        if self.backend != "metal":
            poses, cams = torch.tensor(poses, device=self.backend), torch.tensor(cams, device=self.backend)
        return self.sensor.render(poses, cams)[0].detach().cpu().float().numpy().copy(), directions

    def close(self):
        if hasattr(self.sensor, "close"):
            self.sensor.close()


def render_mesh(vertices, faces, eye, target, backend, width=128, height=96):
    reg = DynamicMeshRegistry()
    reg.add_link_mesh(vertices, faces, color_rgb=(0.9, 0.2, 0.1), roughness=-1.0)
    sensor = spatialrt.GBufferSplitSpaceSensor(
        reg,
        np.tile(np.uint8(BG * 255 + 0.5), (1, height, width, 1)),
        np.full((1, height, width), FAR * 100, np.float32),
        1,
        fov_deg=FOV,
        device=backend,
    )
    eye, quat, basis, directions = rays(eye, target, width, height)
    poses = np.array([[[0, 0, 0, 0, 0, 0, 1]]], np.float32)
    cams = camera_deg(eye, quat, basis)
    if backend != "metal":
        poses, cams = torch.tensor(poses, device=backend), torch.tensor(cams, device=backend)
    images = [sensor.render(poses, cams)[0].detach().cpu().float().numpy().copy() for _ in range(8)]
    if hasattr(sensor, "close"):
        sensor.close()
    return images, directions


def mujoco_reference(boxes, eye, target, width=128, height=96, shaded=False):
    import mujoco

    eye, _, (forward, right, up), _ = rays(eye, target, width, height)

    def fmt(x):
        return " ".join(str(float(v)) for v in x)

    fy = math.degrees(2 * math.atan(height / width * math.tan(math.radians(FOV / 2))))
    geoms = "".join(
        f'<geom type="box" size="{fmt(b["size"] / 2)}" pos="{fmt(b["center"])}" '
        f'quat="{fmt(b["quat"])}" rgba="{fmt(b["color"])} 1" material="surface"/>'
        for b in boxes
    )
    lighting = '<light pos="0 -1 4" diffuse=".8 .8 .8"/>' if shaded else ""
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <visual><global offwidth="{width}" offheight="{height}"/>
      <quality offsamples="1"/><map znear=".001" zfar="100"/>
      <headlight ambient="{".3 .3 .3" if shaded else "1 1 1"}" diffuse="0 0 0" specular="0 0 0"/>
      <rgba haze="0 0 0 0"/></visual>
      <asset><material name="surface" specular="0" shininess="0" reflectance="0"/></asset>
      <worldbody>{lighting}<camera name="test" pos="{fmt(eye)}" xyaxes="{fmt(right)} {fmt(up)}" fovy="{fy}"/>
      {geoms}</worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera="test")
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shaded
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
        rgb = renderer.render().astype(np.float32) / 255
        renderer.enable_depth_rendering()
        depth = renderer.render()
        bg = depth > FAR
        rgb[bg] = BG
        depth = np.minimum(depth, FAR)
        return np.concatenate([rgb, depth[..., None]], -1)
    finally:
        renderer.close()


def capacity_sweep(out: Path, backend: str):
    """Sweep triangle order: overflow failures depend on atomic scheduling."""
    out.mkdir(parents=True, exist_ok=True)
    cases = [(3000, 2999)] + [(5001, i) for i in sorted(set(range(0, 5001, 137)) | {1000, 4500, 5000})]
    report = {"backend": backend, "tile_capacity": 4096, "repeats_per_case": 8, "cases": {}}
    for count, near_index in cases:
        tri = np.array([[2.0, -2.0, -2.0], [2.0, 2.0, -2.0], [2.0, 0.0, 2.0]], np.float32)
        vertices = np.tile(tri, (count, 1))
        vertices[3 * near_index : 3 * near_index + 3, 0] = 0.5
        faces = np.arange(count * 3).reshape(-1, 3).astype(np.int32)
        images, directions = render_mesh(vertices, faces, np.zeros(3), np.array([2.0, 0, 0]), backend, 64, 48)
        ref = triangle_reference(
            vertices[3 * near_index : 3 * near_index + 3], np.array([[0, 1, 2]]), np.zeros(3), directions
        )
        rows = [metrics(x, ref) for x in images]
        changed = max(int(np.any(x != images[0], axis=-1).sum()) for x in images)
        row = {
            "reference_failures": sum(not r["pass"] for r in rows),
            "repeat_changed_pixels": changed,
            "worst_depth_mae_mm": max(r["depth_mae_mm"] for r in rows),
            "pass": all(r["pass"] for r in rows) and changed == 0,
        }
        name = f"triangles_{count}_near_{near_index}"
        report["cases"][name] = row
        if not row["pass"]:
            np.savez_compressed(out / f"{name}.npz", actual=np.stack(images), reference=ref)
            worst = images[int(np.argmax([r["depth_mae_mm"] for r in rows]))]
            Image.fromarray(montage(worst, ref, name)).save(out / f"{name}.png")
        print(name, json.dumps(row), flush=True)
    (out / "capacity_sweep.json").write_text(json.dumps(report, indent=2) + "\n")


def run(out: Path, backend: str, frames: int):
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "backend": backend,
        "frames_per_sequence": frames,
        "thresholds": {
            "depth_bad_20mm_fraction_max": 0.01,
            "silhouette_iou_min": 0.98,
            "unlit_rgb_mae_max": 1 / 255,
            "temporal_static_surface_p95_mm_max": 20.0,
            "frozen_frames_must_be_bit_exact": True,
        },
        "geometry": {},
        "temporal": {},
        "independent_opengl": {},
        "stress": {},
    }

    def save():
        (out / "quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def record(section, name, actual, ref, **kwargs):
        result = metrics(actual, ref, **kwargs)
        report[section][name] = result
        Image.fromarray(montage(actual, ref, name)).save(out / f"{name}.png")
        np.savez_compressed(out / f"{name}.npz", actual=actual, reference=ref)
        print(section, name, json.dumps(result), flush=True)
        save()

    eye, target = np.array([0.0, 0.0, 0.3]), np.array([2.0, 0.0, 0.3])
    scenes = {
        "unlit_occlusion": [
            box((0.4, 0.5, 0.5), (2.0, -0.1, 0.3)),
            box((0.5, 0.7, 0.7), (3.0, 0.25, 0.3), (0.1, 0.8, 0.2)),
        ],
        "thin_geometry": [
            box((0.1, s, 0.5), (2.0, y, 0.3), (0.1, 0.8, 0.2))
            for s, y in zip([0.005, 0.01, 0.02, 0.05], [-0.6, -0.2, 0.2, 0.6])
        ],
        "rotated_boxes": [
            box((0.5, 0.35, 0.6), (2.3, y, 0.3), (0.8, 0.2, 0.1), yaw=a)
            for y, a in [(-0.7, 0.4), (0.0, 1.0), (0.7, 1.7)]
        ],
        "dense_100_boxes": [
            box(
                (0.07, 0.07, 0.07),
                (2.0 + 0.03 * (i % 3), (i % 10 - 4.5) * 0.12, 0.3 + (i // 10 - 4.5) * 0.1),
                (0.2, 0.8, 0.3),
            )
            for i in range(100)
        ],
    }
    for name, boxes in scenes.items():
        renderer = BoxRenderer(boxes, backend)
        actual, directions = renderer.render(boxes, eye, target)
        reference = box_reference(boxes, eye, directions)
        record("geometry", name, actual, reference)
        if backend == "metal" and name in ("unlit_occlusion", "rotated_boxes"):
            gl = mujoco_reference(boxes, eye, target)
            record("independent_opengl", name + "_gl", actual, gl)
            report["independent_opengl"][name + "_gl"]["reference_vs_analytic"] = metrics(gl, reference)
        renderer.close()

    # High triangle count on a smooth curved silhouette: analytic sphere reference.
    vertices, faces = uv_sphere(0.45, rings=48, sectors=96)
    center = np.array([2.0, 0.0, 0.3])
    images, directions = render_mesh(vertices + center, faces, eye, target, backend)
    rel = eye - center
    aa = np.sum(directions * directions, -1)
    bb = 2 * (directions @ rel)
    disc = bb * bb - 4 * aa * (np.dot(rel, rel) - 0.45**2)
    t = (-bb - np.sqrt(np.maximum(disc, 0))) / (2 * aa)
    hit = (disc >= 0) & (t > 0.012)
    ref = np.empty_like(images[0])
    ref[..., :3] = BG
    ref[..., 3] = FAR
    ref[hit, :3] = (0.9, 0.2, 0.1)
    ref[hit, 3] = t[hit]
    record("geometry", "sphere_9024_triangles", images[0], ref)

    # Partial triangles crossing the 1.2 cm near plane must be clipped, not dropped.
    vertices = np.array([[0.005, -0.5, -0.3], [0.5, 0.5, -0.3], [0.5, 0, 0.7]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    images, directions = render_mesh(vertices, faces, eye, target, backend)
    record("stress", "near_plane_crossing", images[0], triangle_reference(vertices, faces, eye, directions))

    # 5,001 overlapping triangles exceed the documented per-tile capacity of 4,096.
    for count, near_index in (
        (3000, 2999),
        (5001, 0),
        (5001, 1000),
        (5001, 2500),
        (5001, 4500),
        (5001, 5000),
    ):
        tri = np.array([[2.0, -2.0, -2.0], [2.0, 2.0, -2.0], [2.0, 0.0, 2.0]], np.float32)
        vertices = np.tile(tri, (count, 1))
        vertices[3 * near_index : 3 * near_index + 3, 0] = 0.5
        faces = np.arange(count * 3).reshape(-1, 3).astype(np.int32)
        images, directions = render_mesh(vertices, faces, np.zeros(3), np.array([2.0, 0, 0]), backend, 64, 48)
        ref = triangle_reference(
            vertices[3 * near_index : 3 * near_index + 3], np.array([[0, 1, 2]]), np.zeros(3), directions
        )
        name = f"overlapping_{count}_near_{near_index}"
        record("stress", name, images[0], ref)
        report["stress"][name]["repeat_changed_pixels"] = max(
            int(np.any(x != images[0], axis=-1).sum()) for x in images
        )
        repeats = [metrics(x, ref) for x in images]
        report["stress"][name]["repeat_reference_failures"] = sum(not r["pass"] for r in repeats)
        report["stress"][name]["worst_repeat_depth_mae_mm"] = max(r["depth_mae_mm"] for r in repeats)
        report["stress"][name]["pass"] = (
            all(r["pass"] for r in repeats) and report["stress"][name]["repeat_changed_pixels"] == 0
        )
        np.savez_compressed(out / f"{name}_repeats.npz", actual=np.stack(images), reference=ref)
        worst_repeat = images[int(np.argmax([r["depth_mae_mm"] for r in repeats]))]
        Image.fromarray(montage(worst_repeat, ref, name + " worst repeat")).save(out / f"{name}_worst.png")

    # Moving objects, fast rotation, disocclusion, and revisiting the initial frame.
    boxes = scenes["unlit_occlusion"]
    renderer = BoxRenderer(boxes, backend)
    first, _ = renderer.render(boxes, eye, target)
    changed = sum(not np.array_equal(first, renderer.render(boxes, eye, target)[0]) for _ in range(120))
    report["temporal"]["frozen_scene"] = {"renders": 120, "changed_frames": changed, "pass": changed == 0}
    previous = None
    rows = []
    residuals = []
    with imageio.get_writer(out / "moving_occlusion.mp4", fps=24, macro_block_size=None) as writer:
        for i in range(frames):
            phase = 2 * math.pi * i / (frames - 1)
            boxes[0]["center"][1] = 0.75 * math.sin(phase)
            boxes[0]["quat"] = quaternion(phase * 3)
            e = eye + np.array([0.12 * math.sin(phase * 2), 0.15 * math.cos(phase), 0])
            actual, directions = renderer.render(boxes, e, target)
            ref = box_reference(boxes, e, directions)
            rows.append(metrics(actual, ref))
            if previous is not None:
                pa, pr = previous
                stable = np.abs(ref[..., 3] - pr[..., 3]) < 0.01
                stable &= maximum_filter(ref[..., 3], 3) - minimum_filter(ref[..., 3], 3) < 0.05
                stable &= (ref[..., 3] < FAR - 0.01) & (pr[..., 3] < FAR - 0.01)
                if stable.any():
                    residuals.append(
                        float(
                            np.percentile(
                                np.abs((actual[..., 3] - pa[..., 3]) - (ref[..., 3] - pr[..., 3]))[stable], 95
                            )
                            * 1000
                        )
                    )
            previous = actual, ref
            writer.append_data(montage(actual, ref, f"Moving occlusion frame {i}"))
    renderer.close()
    report["temporal"]["moving_occlusion"] = {
        "frames": rows,
        "worst_temporal_p95_mm": max(residuals),
        "pass": all(r["pass"] for r in rows) and max(residuals) < 20,
    }
    save()

    # Probe transitions: compare each camera view to independent analytic room rays.
    capsule = make_room_capsule(out / "room_25x96.npz", face_res=96)
    sensor = spatialrt.SplitSpaceSensor(
        SplitSpaceCameraCfg(capsule, width=128, height=96, fov_deg=FOV, offset_pos=(0, 0, 0)),
        1,
        device=backend,
    )
    rows = []
    temporal = []
    previous = None
    worst = (-1, None, None)
    with imageio.get_writer(out / "probe_transition.mp4", fps=24, macro_block_size=None) as writer:
        for i in range(frames):
            # Keep the camera outside the pillar at (2.25, -1.65); its south face is y=-1.9.
            e = np.array([-2.3 + 4.6 * i / (frames - 1), -2.3, 1.35])
            e, q, b, d = rays(e, np.array([0, 2.0, 0.7]))
            cams = camera_deg(e, q, b)
            if backend != "metal":
                cams = torch.tensor(cams, device=backend)
            actual = sensor.render_raw_cuda(cams)[0].detach().cpu().float().numpy().copy()
            rgb, radial = trace_room(e, d)
            planar = radial / np.linalg.norm(d, axis=-1)
            ref = np.concatenate([rgb, planar[..., None]], -1)
            row = metrics(actual, ref)
            rows.append(row)
            if row["depth_mae_mm"] > worst[0]:
                worst = (row["depth_mae_mm"], actual.copy(), ref.copy())
            if previous is not None:
                pa, pr = previous
                stable = np.abs(ref[..., 3] - pr[..., 3]) < 0.02
                stable &= maximum_filter(ref[..., 3], 3) - minimum_filter(ref[..., 3], 3) < 0.05
                temporal.append(
                    float(
                        np.percentile(
                            np.abs((actual[..., 3] - pa[..., 3]) - (ref[..., 3] - pr[..., 3]))[stable], 95
                        )
                        * 1000
                    )
                )
            previous = actual, ref
            writer.append_data(montage(actual, ref, f"Probe transition frame {i}"))
    if hasattr(sensor, "close"):
        sensor.close()
    report["temporal"]["probe_transition"] = {
        "frames": rows,
        "pair_temporal_p95_mm": temporal,
        "worst_temporal_pair_end_frame": int(np.argmax(temporal)) + 1,
        "worst_depth_frame": int(np.argmax([r["depth_mae_mm"] for r in rows])),
        "worst_temporal_p95_mm": max(temporal),
        "pass": all(r["pass"] for r in rows) and max(temporal) < 20,
    }
    Image.fromarray(montage(worst[1], worst[2], "Worst probe-view depth error")).save(out / "probe_worst.png")
    np.savez_compressed(out / "probe_worst.npz", actual=worst[1], reference=worst[2])
    if backend == "metal":
        renderer = BoxRenderer(scenes["rotated_boxes"], backend, shaded=True)
        actual, _ = renderer.render(scenes["rotated_boxes"], eye, target)
        gl = mujoco_reference(scenes["rotated_boxes"], eye, target, shaded=True)
        record("independent_opengl", "shaded_materials", actual, gl, photometric=False)
        report["independent_opengl"]["shaded_materials"]["note"] = (
            "Different lighting/BRDF/tone mapping; RGB is descriptive, not a parity gate."
        )
        renderer.close()
    save()
    print("QUALITY COMPLETE", out / "quality.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", default="metal")
    p.add_argument("--out", type=Path, default=Path("outputs/render_quality"))
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--capacity-sweep", action="store_true")
    a = p.parse_args()
    if a.capacity_sweep:
        capacity_sweep(a.out, a.backend)
    else:
        run(a.out, a.backend, a.frames)
