# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SpatialRT core schema, capsule I/O, WorldMutator, mesh loaders, and CUDA operators."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import spatialrt
from spatialrt.world.capsule import SceneCapsule
from spatialrt.world.mutator import WorldMutator


class TestSpatialRTCoreCPU(unittest.TestCase):
    def test_version_and_lazy_exports(self) -> None:
        self.assertEqual(spatialrt.__version__, "0.1.0")
        self.assertIn("SplitSpaceSensor", spatialrt.__all__)
        self.assertIn("attach_spatialrt_to_robolab_env", spatialrt.__all__)
        self.assertIn("strip_rtx_cameras_from_env_cfg", spatialrt.__all__)
        self.assertIn("strip_hydra_cameras_from_env_cfg", spatialrt.__all__)
        self.assertIn("attach_spatialrt_to_mujoco", spatialrt.__all__)

    def test_scene_capsule_roundtrip_and_summary(self) -> None:
        p_pos = np.array([[0.0, 0.0, 1.2], [2.0, -1.0, 1.2]], dtype=np.float32)
        p_rgb = np.full((2, 6, 32, 32, 3), 128, dtype=np.uint8)
        p_rad = np.full((2, 6, 32, 32), 350.0, dtype=np.float32)
        esdf = np.ones((8, 8, 6), dtype=np.float32) * 1.25
        bounds = np.array([-4.0, 4.0, -4.0, 4.0, 0.0, 3.0], dtype=np.float32)

        cap = SceneCapsule(p_pos, p_rgb, p_rad, esdf_m=esdf, esdf_bounds_m=bounds)
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "unit_capsule.npz"
            cap.save(out_file)
            loaded = SceneCapsule.load(out_file)
            summary = loaded.summary()
            self.assertEqual(summary.num_probes, 2)
            self.assertEqual(summary.face_res, 32)
            self.assertTrue(summary.has_esdf)
            self.assertEqual(summary.esdf_shape, (8, 8, 6))

    def test_world_mutator_intervention_and_deterministic_rollback(self) -> None:
        mut = WorldMutator()
        r1 = mut.spawn_obstacle("road_barrier", pos_m=(2.0, 0.5, 0.0))
        r2 = mut.set_door_state("room_01/door_north", mode="closed")
        r3 = mut.mutate_furniture("room_01", "room_01/Layout_Chair/0", pose={"p": [1.0, 2.0, 0.0]}, hidden=False)
        self.assertTrue(r1["ok"] and r2["ok"] and r3["ok"])
        self.assertEqual(len(mut.history), 3)

        rb = mut.rollback()
        self.assertEqual(rb["rolled_back_mutations"], 3)
        self.assertEqual(len(mut.history), 0)

    def test_cuda_source_files_bundled(self) -> None:
        repo_root = Path(spatialrt.__file__).resolve().parents[1]
        cu_file = repo_root / "csrc" / "splitspace_kernels.cu"
        h_file = repo_root / "csrc" / "splitspace_kernels.h"
        inl_file = repo_root / "csrc" / "ue5_plugin" / "SpatialRTRLBatch.inl"
        self.assertTrue(cu_file.exists())
        self.assertTrue(h_file.exists())
        self.assertTrue(inl_file.exists())
        cu_text = cu_file.read_text(encoding="utf-8")
        h_text = h_file.read_text(encoding="utf-8")
        py_text = (repo_root / "spatialrt" / "ops" / "splitspace.py").read_text(encoding="utf-8")
        self.assertIn("spatialrt_cuda_render_lightfield_batch", cu_text)
        self.assertIn("spatialrt_cuda_render_gbuffer_batch", cu_text)
        self.assertIn("#define SPATIALRT_MAX_TILE_TRIS 4096", h_text)
        self.assertIn("MAX_TILE_TRIS = 4096", py_text)
        self.assertIn("CUDA_MAX_GRID_Y = 65535", py_text)

    def test_apache_notice_and_copyright_headers(self) -> None:
        repo_root = Path(spatialrt.__file__).resolve().parents[1]
        license_file = repo_root / "LICENSE"
        notice_file = repo_root / "NOTICE"
        self.assertTrue(license_file.exists(), "Apache-2.0 LICENSE file must exist at repository root")
        self.assertTrue(notice_file.exists(), "Apache-2.0 NOTICE file must exist at repository root")
        notice_text = notice_file.read_text(encoding="utf-8")
        self.assertIn("Copyright 2026 The SpatialRT Team", notice_text)
        self.assertIn("arXiv:2612.14607", notice_text)

        code_suffixes = {
            ".py", ".cu", ".cuh", ".hip", ".h", ".hpp", ".c", ".cpp", ".cc", ".mm", ".metal", ".inl", ".sh"
        }
        missing: list[str] = []
        for root_dir in ("spatialrt", "csrc", "ascend_npu", "rocm_hip", "benchmarks", "examples", "tests"):
            base = repo_root / root_dir
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.is_file() and (p.suffix.lower() in code_suffixes or p.name == "CMakeLists.txt"):
                    head = "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:12])
                    if "Copyright 2026 The SpatialRT Team" not in head:
                        missing.append(str(p.relative_to(repo_root)))
        self.assertEqual(missing, [], f"Source files missing SpatialRT Apache-2.0 copyright header: {missing}")

    def test_high_res_sphere_shared_edge_watertightness(self) -> None:
        import torch

        cu_text = (Path(spatialrt.__file__).resolve().parents[1] / "csrc" / "splitspace_kernels.cu").read_text(
            encoding="utf-8"
        )
        self.assertIn("float dx = sample_x - t.cx;", cu_text)
        self.assertIn("float dy = sample_y - t.cy;", cu_text)

        if not torch.cuda.is_available():
            return

        from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg

        rings, sectors, radius = 24, 32, 0.22
        verts, tris = [], []
        for r in range(rings + 1):
            phi = np.pi * r / rings
            for s in range(sectors):
                theta = 2.0 * np.pi * s / sectors
                nx = float(np.sin(phi) * np.cos(theta))
                ny = float(np.sin(phi) * np.sin(theta))
                nz = float(np.cos(phi))
                verts.append([radius * nx, radius * ny, radius * nz])
        for r in range(rings):
            for s in range(sectors):
                s_next = (s + 1) % sectors
                i0, i1 = r * sectors + s, r * sectors + s_next
                i2, i3 = (r + 1) * sectors + s_next, (r + 1) * sectors + s
                if r != 0:
                    tris.append([i0, i1, i2])
                if r != rings - 1:
                    tris.append([i0, i2, i3])

        reg = DynamicMeshRegistry()
        reg.add_link_mesh(
            np.asarray(verts, dtype=np.float32),
            np.asarray(tris, dtype=np.int32),
            color_rgb=(0.85, 0.35, 0.2),
            roughness=-1.0,
        )

        # Left-handed cm raw pose in bottom-right screen quadrant (large sx, sy away from (0, 0))
        camera = torch.zeros((1, 6), dtype=torch.float32, device="cuda:0")
        poses = torch.tensor([[[100.0, 22.0, -22.0, 0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda:0")

        focal = 0.5 * 128 / np.tan(0.5 * np.radians(60.0))
        yy, xx = np.mgrid[0:128, 0:128]
        rx = (xx + 0.5 - 64.0) / focal
        ry = (64.0 - (yy + 0.5)) / focal
        dirs = np.stack([np.ones_like(rx), rx, ry], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        center_m = np.array([1.0, 0.22, -0.22], dtype=np.float64)
        b_dot = dirs @ center_m
        disc = b_dot * b_dot - (np.dot(center_m, center_m) - radius * radius)
        interior = disc > 0.003
        self.assertGreater(int(interior.sum()), 300)

        # 1) Mode-B spherical light-field path
        with tempfile.TemporaryDirectory() as td:
            cap_path = Path(td) / "seam_capsule.npz"
            SceneCapsule(
                np.zeros((1, 3), dtype=np.float32),
                np.full((1, 6, 16, 16, 3), 40, dtype=np.uint8),
                np.full((1, 6, 16, 16), 500.0, dtype=np.float32),
            ).save(cap_path)
            cfg = SplitSpaceCameraCfg(cap_path, width=128, height=128, fov_deg=60.0, offset_pos=(0, 0, 0))
            sensor = spatialrt.SplitSpaceSensor(cfg, 1, device="cuda:0", dynamic_meshes=reg)
            try:
                rgbd_b = sensor.render_raw_cuda(camera, poses, rgbd=True)[0].detach().cpu().float().numpy()
            finally:
                if hasattr(sensor, "close"):
                    sensor.close()
        self.assertTrue(
            np.all(rgbd_b[..., 3][interior] < 1.05),
            f"Mode-B shared-edge seam leak! max interior depth = {rgbd_b[..., 3][interior].max():.4f} m",
        )

        # 2) Mode-A G-Buffer composition path
        gb_sensor = spatialrt.GBufferSplitSpaceSensor(
            reg,
            np.full((1, 128, 128, 3), 40, dtype=np.uint8),
            np.full((1, 128, 128), 500.0, dtype=np.float32),
            1,
            fov_deg=60.0,
            device="cuda:0",
        )
        rgbd_a = gb_sensor.render(poses, camera, rgbd=True)[0].detach().cpu().float().numpy()
        self.assertTrue(
            np.all(rgbd_a[..., 3][interior] < 1.05),
            f"Mode-A shared-edge seam leak! max interior depth = {rgbd_a[..., 3][interior].max():.4f} m",
        )


if __name__ == "__main__":
    unittest.main()
