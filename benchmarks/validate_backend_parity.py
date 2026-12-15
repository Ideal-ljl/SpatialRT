# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Head-to-Head Cross-Backend Numerical Parity Check: NVIDIA CUDA vs Apple Metal
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import spatialrt
from spatialrt.baker.mesh_baker import _cubemap_ray_dirs_rh
from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg


def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def camera_pose(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    eye = np.asarray(eye, dtype=np.float32)
    fwd = _normalize(np.asarray(target, dtype=np.float32) - eye)
    right = _normalize(np.cross(fwd, np.array([0, 0, 1], dtype=np.float32)))
    up = _normalize(np.cross(right, fwd))
    rot = np.stack([fwd, -right, up], axis=1).astype(np.float64)
    trace = float(np.trace(rot))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = np.array(
            [0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s]
        )
    else:
        i = int(np.argmax(np.diag(rot)))
        if i == 0:
            s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2
            q = np.array(
                [
                    (rot[2, 1] - rot[1, 2]) / s,
                    0.25 * s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                ]
            )
        elif i == 1:
            s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2
            q = np.array(
                [
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    0.25 * s,
                    (rot[1, 2] + rot[2, 1]) / s,
                ]
            )
        else:
            s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2
            q = np.array(
                [
                    (rot[1, 0] - rot[0, 1]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                    (rot[1, 2] + rot[2, 1]) / s,
                    0.25 * s,
                ]
            )
    return eye, _normalize(q.astype(np.float32)), (fwd, right, up)


def uv_sphere(radius: float, rings: int = 16, sectors: int = 24) -> tuple[np.ndarray, np.ndarray]:
    vertices = [[0.0, 0.0, radius]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        for s in range(sectors):
            theta = 2 * math.pi * s / sectors
            vertices.append(
                [
                    radius * math.sin(phi) * math.cos(theta),
                    radius * math.sin(phi) * math.sin(theta),
                    radius * math.cos(phi),
                ]
            )
    vertices.append([0.0, 0.0, -radius])
    bottom = len(vertices) - 1
    faces: list[list[int]] = []
    for s in range(sectors):
        faces.append([0, 1 + s, 1 + (s + 1) % sectors])
    for r in range(rings - 2):
        a = 1 + r * sectors
        b = a + sectors
        for s in range(sectors):
            n = (s + 1) % sectors
            faces.extend([[a + s, b + s, b + n], [a + s, b + n, a + n]])
    last = 1 + (rings - 2) * sectors
    for s in range(sectors):
        faces.append([bottom, last + (s + 1) % sectors, last + s])
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _ray_boxes(origins: np.ndarray, dirs: np.ndarray, center: np.ndarray, half: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.where(np.abs(dirs) > 1e-8, dirs, 1e-8)
    lo = (center - half - origins) * inv
    hi = (center + half - origins) * inv
    near = np.maximum.reduce(np.minimum(lo, hi), axis=-1)
    far = np.minimum.reduce(np.maximum(lo, hi), axis=-1)
    return np.where((far >= near) & (far > 0), np.maximum(near, 1e-4), np.inf)


def _trace_room(origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shape = dirs.shape[:-1]
    o = np.broadcast_to(origins, shape + (3,)).reshape(-1, 3).astype(np.float32)
    d = _normalize(dirs.reshape(-1, 3).astype(np.float32))
    best = np.full(len(d), 8.0, dtype=np.float32)
    rgb = np.clip(
        np.stack([0.36 - 0.10 * d[:, 2], 0.50 - 0.06 * d[:, 2], 0.68 + 0.06 * d[:, 2]], axis=-1), 0, 1
    ).astype(np.float32)

    def apply(mask: np.ndarray, t: np.ndarray, color: np.ndarray) -> None:
        hit = mask & np.isfinite(t) & (t > 0.01) & (t < best)
        best[hit] = t[hit]
        rgb[hit] = color[hit]

    floor_t = (0.0 - o[:, 2]) / np.where(np.abs(d[:, 2]) > 1e-8, d[:, 2], 1e-8)
    p_floor = o + d * floor_t[:, None]
    floor_mask = (np.abs(p_floor[:, 0]) <= 3.5) & (np.abs(p_floor[:, 1]) <= 3.5)
    checker = (np.floor(p_floor[:, 0]) + np.floor(p_floor[:, 1])).astype(np.int32) % 2
    floor_color = np.where(
        checker[:, None] == 0, np.array([0.70, 0.73, 0.77]), np.array([0.30, 0.34, 0.40])
    ).astype(np.float32)
    apply(floor_mask, floor_t, floor_color)

    for axis, wall, base_color in [
        (0, 3.5, np.array([0.72, 0.42, 0.30])),
        (0, -3.5, np.array([0.36, 0.52, 0.70])),
        (1, 3.5, np.array([0.66, 0.68, 0.52])),
        (1, -3.5, np.array([0.52, 0.42, 0.66])),
    ]:
        t = (wall - o[:, axis]) / np.where(np.abs(d[:, axis]) > 1e-8, d[:, axis], 1e-8)
        p = o + d * t[:, None]
        other = 1 - axis
        mask = (p[:, 2] >= 0) & (p[:, 2] <= 3.2) & (np.abs(p[:, other]) <= 3.5)
        stripe = 0.90 + 0.10 * np.sin(p[:, other] * 4.0 + p[:, 2] * 2.0)
        apply(mask, t, np.clip(base_color[None] * stripe[:, None], 0, 1))

    for center, half, color in [
        (np.array([-2.25, 1.65, 0.65]), np.array([0.25, 0.25, 0.65]), np.array([0.90, 0.58, 0.18])),
        (np.array([2.25, -1.65, 0.85]), np.array([0.25, 0.25, 0.85]), np.array([0.20, 0.65, 0.62])),
        (np.array([0.0, 2.55, 0.18]), np.array([0.85, 0.45, 0.18]), np.array([0.48, 0.50, 0.56])),
    ]:
        t = _ray_boxes(o, d, center, half)
        apply(np.isfinite(t), t, np.broadcast_to(color, (len(d), 3)))

    return rgb.reshape(shape + (3,)), best.reshape(shape)


def make_room_capsule(path: Path, face_res: int = 96) -> Path:
    if path.exists():
        return path
    probe_pos = np.asarray(
        [[x, y, 1.35] for y in (-2.4, -1.2, 0.0, 1.2, 2.4) for x in (-2.4, -1.2, 0.0, 1.2, 2.4)],
        dtype=np.float32,
    )
    dirs = _cubemap_ray_dirs_rh(face_res, torch.device("cpu")).numpy()
    rgb = np.empty((len(probe_pos), 6, face_res, face_res, 3), dtype=np.float32)
    radial = np.empty((len(probe_pos), 6, face_res, face_res), dtype=np.float32)
    for i, pos in enumerate(probe_pos):
        rgb[i], radial[i] = _trace_room(np.broadcast_to(pos, dirs.shape), dirs)
    spatialrt.SceneCapsule(
        probe_pos,
        (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
        radial.astype(np.float32) * 100,
    ).save(path)
    return path


def build_test_registry(num_extra_links: int = 0, include_oak: bool = True) -> DynamicMeshRegistry:
    reg = DynamicMeshRegistry()
    if include_oak:
        # Link 0 with roughness=-2.0 triggers procedural natural oak wood shader
        reg.add_box_link((1.4, 1.4, 0.06), color_rgb=(0.75, 0.58, 0.38), roughness=-2.0, name="oak_table")
    reg.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.90, 0.18, 0.12), roughness=0.35, name="red_box")
    v_sph, f_sph = uv_sphere(0.24, rings=12, sectors=20)
    reg.add_link_mesh(v_sph, f_sph, color_rgb=(0.14, 0.78, 0.34), roughness=0.22, name="green_sphere")
    reg.add_cylinder_link(0.18, 0.60, color_rgb=(0.15, 0.42, 0.92), roughness=0.45, name="blue_cyl")
    for i in range(num_extra_links):
        reg.add_box_link((0.12, 0.12, 0.12), color_rgb=(0.6, 0.6, 0.7), roughness=0.4, name=f"link_{i}")
    return reg


def run_suite(backend: str, out_npz: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    cap_path = work_dir / "parity_room_capsule.npz"
    if not cap_path.exists():
        make_room_capsule(cap_path, face_res=96)

    dev = "metal" if backend == "metal" else "cuda:0"
    results: dict[str, np.ndarray] = {}

    # Four deterministic camera viewpoints inside the room
    eyes = np.array(
        [
            [2.40, -2.30, 1.55],
            [-2.20, -2.10, 1.40],
            [2.10, 2.25, 1.70],
            [0.10, -2.60, 1.25],
        ],
        dtype=np.float32,
    )
    targets = np.array(
        [
            [0.0, 0.0, 0.42],
            [0.1, 0.1, 0.35],
            [-0.1, 0.0, 0.45],
            [0.0, 0.2, 0.30],
        ],
        dtype=np.float32,
    )

    eye_list, quat_list, cam_deg_list = [], [], []
    for e, t in zip(eyes, targets):
        ep, qp, (fwd, right, up) = camera_pose(e, t)
        eye_list.append(ep)
        quat_list.append(qp)
        pitch = math.degrees(math.asin(float(np.clip(fwd[2], -1, 1))))
        yaw = math.degrees(math.atan2(float(-fwd[1]), float(fwd[0])))
        roll = math.degrees(math.atan2(float(-right[2]), float(up[2])))
        cam_deg_list.append([ep[0] * 100.0, -ep[1] * 100.0, ep[2] * 100.0, pitch, yaw, roll])

    eye_t = torch.tensor(np.stack(eye_list), dtype=torch.float32, device="cpu" if backend == "metal" else dev)
    quat_t = torch.tensor(
        np.stack(quat_list), dtype=torch.float32, device="cpu" if backend == "metal" else dev
    )
    cam_deg_np = np.asarray(cam_deg_list, dtype=np.float32)

    # Case A: Static Light-Field Multi-Probe Room (256x256, N=4)
    cfg_a = SplitSpaceCameraCfg(cap_path, width=256, height=256, fov_deg=74.0, offset_pos=(0.0, 0.0, 0.0))
    s_a = spatialrt.SplitSpaceSensor(cfg_a, num_envs=4, device=dev, dynamic_meshes=None)
    out_a = s_a.render_from_isaac_states(eye_t, quat_t).detach().cpu().numpy().copy()
    results["case_a_static_lf_rgbd"] = out_a
    s_a.close() if hasattr(s_a, "close") else None

    # Case B: Dynamic Light-Field + Oak Material + Contact Shadow (256x256, N=4)
    reg_b = build_test_registry(include_oak=True)
    L_b = reg_b.num_links
    states_b = np.zeros((4, L_b, 7), dtype=np.float32)
    states_b[..., 3] = 1.0  # wxyz identity
    for i in range(4):
        states_b[i, 0, :3] = (0.0, 0.0, 0.03)  # oak table top near floor
        states_b[i, 1, :3] = (-0.45 + 0.1 * i, -0.25, 0.24)
        states_b[i, 2, :3] = (0.20, 0.30 - 0.08 * i, 0.30)
        states_b[i, 3, :3] = (0.55, -0.20, 0.36)
    states_b_t = torch.tensor(states_b, dtype=torch.float32, device="cpu" if backend == "metal" else dev)
    cfg_b = SplitSpaceCameraCfg(
        cap_path, width=256, height=256, fov_deg=74.0, offset_pos=(0.0, 0.0, 0.0), contact_shadow=True
    )
    s_b = spatialrt.SplitSpaceSensor(cfg_b, num_envs=4, device=dev, dynamic_meshes=reg_b)
    out_b = (
        s_b.render_from_isaac_states(eye_t, quat_t, dynamic_link_states_w=states_b_t)
        .detach()
        .cpu()
        .numpy()
        .copy()
    )
    results["case_b_dynamic_lf_oak_shadow_rgbd"] = out_b
    s_b.close() if hasattr(s_b, "close") else None

    # Case C: Multi-Agent cams_per_world=2 (128x128, 4 cams across 2 worlds)
    cfg_c = SplitSpaceCameraCfg(
        cap_path, width=128, height=128, fov_deg=78.0, offset_pos=(0.0, 0.0, 0.0), cams_per_world=2
    )
    s_c = spatialrt.SplitSpaceSensor(cfg_c, num_envs=4, device=dev, dynamic_meshes=reg_b)
    out_c = (
        s_c.render_from_isaac_states(eye_t, quat_t, dynamic_link_states_w=states_b_t[:2])
        .detach()
        .cpu()
        .numpy()
        .copy()
    )
    results["case_c_multiagent_k2_rgbd"] = out_c
    s_c.close() if hasattr(s_c, "close") else None

    # Case D: G-Buffer Compositor with L=12 robot shadow casters + bg_indices=[3,2,1,0] (256x256, N=4)
    reg_d = build_test_registry(num_extra_links=8, include_oak=False)  # 3 + 8 = 11 -> add 1 more = 12
    reg_d.add_box_link((0.10, 0.10, 0.10), color_rgb=(0.8, 0.7, 0.2), roughness=0.3, name="ee_caster")
    assert reg_d.num_links == 12
    # Identical deterministic inputs isolate the compositor from LF depth differences.
    yy, xx = np.indices((256, 256))
    bg_rgb_u8 = np.stack(
        [np.stack([(xx + 20 * i) % 256, (yy + 30 * i) % 256, (xx + yy) % 256], -1) for i in range(4)]
    ).astype(np.uint8)
    bg_depth_cm = np.stack([400 + 100 * i + yy for i in range(4)]).astype(np.float32)
    poses_d_lh = np.zeros((4, 12, 7), dtype=np.float32)
    poses_d_lh[..., 6] = 1.0  # xyzw identity in LH
    for i in range(4):
        poses_d_lh[i, 0, :3] = (-35.0 + 8.0 * i, 20.0, 22.0)
        poses_d_lh[i, 1, :3] = (15.0, -25.0, 28.0)
        poses_d_lh[i, 2, :3] = (48.0, 18.0, 34.0)
        for lid in range(3, 12):
            poses_d_lh[i, lid, :3] = (-10.0 + 4.0 * lid, 5.0 * (i - 1.5), 15.0 + 3.0 * lid)
    bg_idx = np.array([3, 2, 1, 0], dtype=np.int32)
    if backend == "metal":
        s_d = spatialrt.GBufferSplitSpaceSensor(
            reg_d, bg_rgb_u8, bg_depth_cm, max_envs=4, fov_deg=74.0, device="metal"
        )
        out_d_rgbd = (
            s_d.render(poses_d_lh, cam_deg_np, bg_indices_gpu=bg_idx, rgbd=True).detach().cpu().numpy().copy()
        )
        out_d_rgb = (
            s_d.render(poses_d_lh, cam_deg_np, bg_indices_gpu=bg_idx, rgbd=False)
            .detach()
            .cpu()
            .numpy()
            .copy()
        )
        s_d.close()
    else:
        s_d = spatialrt.GBufferSplitSpaceSensor(
            reg_d,
            torch.tensor(bg_rgb_u8, device=dev),
            torch.tensor(bg_depth_cm, device=dev),
            max_envs=4,
            fov_deg=74.0,
            device=dev,
        )
        out_d_rgbd = (
            s_d.render(
                torch.tensor(poses_d_lh, device=dev),
                torch.tensor(cam_deg_np, device=dev),
                bg_indices_gpu=torch.tensor(bg_idx, device=dev, dtype=torch.int32),
                rgbd=True,
            )
            .detach()
            .cpu()
            .numpy()
        )
        out_d_rgb = (
            s_d.render(
                torch.tensor(poses_d_lh, device=dev),
                torch.tensor(cam_deg_np, device=dev),
                bg_indices_gpu=torch.tensor(bg_idx, device=dev, dtype=torch.int32),
                rgbd=False,
            )
            .detach()
            .cpu()
            .numpy()
        )
    results["case_d_gbuffer_l12_rgbd"] = out_d_rgbd
    results["case_d_gbuffer_l12_rgb_u8"] = out_d_rgb

    # Case E: Non-multiple-of-16 odd resolution (137x99) + OpenGL camera convention
    cfg_e = SplitSpaceCameraCfg(
        cap_path, width=137, height=99, fov_deg=70.0, offset_pos=(0.0, 0.0, 0.0), convention="opengl"
    )
    # OpenGL camera looking along -Z in local frame: rotate +90 deg around X to look horizontal
    s2 = math.sqrt(0.5)
    quat_gl = torch.tensor(
        [[s2, s2, 0.0, 0.0]] * 4, dtype=torch.float32, device="cpu" if backend == "metal" else dev
    )
    s_e = spatialrt.SplitSpaceSensor(cfg_e, num_envs=4, device=dev, dynamic_meshes=reg_b)
    out_e = (
        s_e.render_from_isaac_states(eye_t, quat_gl, dynamic_link_states_w=states_b_t).detach().cpu().numpy()
    )
    results["case_e_odd_137x99_opengl_rgbd"] = out_e
    s_e.close() if hasattr(s_e, "close") else None

    np.savez_compressed(out_npz, **results)
    print(f"Saved {len(results)} parity tensors for backend='{backend}' -> {out_npz}")


def compare_suites(cuda_npz: Path, metal_npz: Path, report_path: Path | None = None) -> None:
    c = np.load(cuda_npz)
    m = np.load(metal_npz)
    report = {}
    for key in sorted(c.files):
        a = c[key]
        b = m[key]
        assert a.shape == b.shape, f"Shape mismatch on {key}: {a.shape} vs {b.shape}"
        if a.dtype == np.uint8:
            diff = np.abs(a.astype(np.float32) - b.astype(np.float32)) / 255.0
            mse = float(np.mean(diff**2))
            psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
            report[key] = {
                "shape": list(a.shape),
                "dtype": "uint8",
                "rgb_psnr_db": round(psnr, 2),
                "rgb_mae_u8": round(float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))), 4),
                "rgb_max_diff_u8": int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32)))),
            }
        else:
            af = a.astype(np.float32)
            bf = b.astype(np.float32)
            rgb_diff = np.abs(af[..., :3] - bf[..., :3])
            mse = float(np.mean(rgb_diff**2))
            psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
            d_diff_mm = np.abs(af[..., 3] - bf[..., 3]) * 1000.0
            report[key] = {
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "rgb_psnr_db": round(psnr, 2),
                "rgb_mae": round(float(np.mean(rgb_diff)), 6),
                "rgb_p99_err": round(float(np.percentile(rgb_diff, 99)), 6),
                "depth_mae_mm": round(float(np.mean(d_diff_mm)), 4),
                "depth_p99_mm": round(float(np.percentile(d_diff_mm, 99)), 4),
                "depth_max_mm": float(d_diff_mm.max()),
                "depth_bad_20mm_fraction": float((d_diff_mm > 20).mean()),
                "finite_all": bool(np.isfinite(af).all() and np.isfinite(bf).all()),
            }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cuda", "metal"])
    p.add_argument("--out", type=Path)
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/spatialrt_parity"))
    p.add_argument("--compare", nargs=2, type=Path, metavar=("CUDA_NPZ", "METAL_NPZ"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.compare:
        compare_suites(args.compare[0], args.compare[1], args.report)
    else:
        assert args.backend and args.out
        run_suite(args.backend, args.out, args.work_dir)


if __name__ == "__main__":
    main()
