# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SpatialRT core schema, capsule I/O, WorldMutator, mesh loaders, and CUDA operators."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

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

        code_suffixes = {".py", ".cu", ".cuh", ".h", ".hpp", ".c", ".cpp", ".cc", ".mm", ".metal", ".inl", ".sh"}
        missing: list[str] = []
        for root_dir in ("spatialrt", "csrc", "ascend_npu", "benchmarks", "examples", "tests"):
            base = repo_root / root_dir
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.is_file() and p.suffix.lower() in code_suffixes:
                    head = "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[:12])
                    if "Copyright 2026 The SpatialRT Team" not in head:
                        missing.append(str(p.relative_to(repo_root)))
        self.assertEqual(missing, [], f"Source files missing SpatialRT Apache-2.0 copyright header: {missing}")


if __name__ == "__main__":
    unittest.main()
