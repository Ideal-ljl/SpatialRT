# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Near-plane integration regressions against independent ray/triangle intersections."""

from __future__ import annotations

import math
import platform
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import spatialrt
from spatialrt.ops.splitspace import DynamicMeshRegistry, SplitSpaceCameraCfg

BACKENDS = (["metal"] if platform.system() == "Darwin" else []) + (
    ["cuda:0"] if torch.cuda.is_available() else []
)
WIDTH, HEIGHT, FOV = 67, 49, 74.0
NEAR = 0.012
COLOR = np.array([0.9, 0.2, 0.1])


def ray_reference(vertices, faces, background_depth):
    """Intersect original triangles; do not reproduce the renderer's clipping algorithm."""
    focal = WIDTH / (2 * math.tan(math.radians(FOV / 2)))
    xx, yy = np.meshgrid(
        (np.arange(WIDTH) + 0.5 - WIDTH / 2) / focal, (HEIGHT / 2 - np.arange(HEIGHT) - 0.5) / focal
    )
    directions = np.stack([np.ones_like(xx), -xx, yy], -1)
    depth = np.broadcast_to(background_depth, (HEIGHT, WIDTH)).copy()
    hit_any = np.zeros((HEIGHT, WIDTH), bool)
    for ids in faces:
        a, b, c = np.asarray(vertices, np.float64)[ids]
        edge1, edge2 = b - a, c - a
        p = np.cross(directions, edge2)
        det = p @ edge1
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-12)
        u = (p @ -a) * inv
        q = np.cross(-a, edge1)
        v = (directions @ q) * inv
        t = float(edge2 @ q) * inv
        hit = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= NEAR) & (t < depth)
        depth[hit] = t[hit]
        hit_any |= hit
    return depth, hit_any


def fixtures():
    original = np.array([[0.005, -0.5, -0.6], [0.5, 0.5, -0.6], [0.5, 0, 0.4]], np.float32)
    cases = {"original_failure": original}
    for name, first_x in (("on_eye_plane", 0.0), ("behind_eye", -0.2), ("on_near_plane", NEAR)):
        tri = original.copy()
        tri[0, 0] = first_x
        cases[name] = tri
    cases.update(
        {
            "two_outside": np.array([[0.005, -0.03, -0.04], [0.005, 0.03, -0.04], [0.2, 0, 0.2]], np.float32),
            "two_behind_eye": np.array([[-0.2, -0.3, -0.3], [-0.1, 0.3, -0.3], [0.5, 0, 0.4]], np.float32),
            "touching_with_outside": np.array(
                [[NEAR, -0.004, -0.003], [0.005, 0.02, -0.02], [0.2, 0, 0.2]], np.float32
            ),
            "degenerate": np.array([[0.005, 0, 0], [0.05, 0, 0], [0.5, 0, 0]], np.float32),
        }
    )
    for name, x in (
        ("all_on_plane", NEAR),
        ("all_before_plane", 0.006),
        ("all_behind_eye", -0.5),
        ("all_visible", 0.4),
    ):
        tri = np.array([[x, -0.007, -0.006], [x, 0.007, -0.006], [x, 0, 0.007]], np.float32)
        if name == "all_visible":
            tri[:, 1:] *= 40
        cases[name] = tri
    return cases


@unittest.skipUnless(BACKENDS, "Requires native Metal or CUDA")
class TestNearPlane(unittest.TestCase):
    def render_case(
        self, vertices, faces, backend, mode, background_m=5.0, pose=None, cam=None, roughness=-1.0
    ):
        registry = DynamicMeshRegistry()
        registry.add_link_mesh(vertices, faces, color_rgb=tuple(COLOR), roughness=roughness)
        camera = np.zeros((1, 6), np.float32) if cam is None else np.asarray(cam, np.float32)[None]
        poses = (
            np.array([[[0, 0, 0, 0, 0, 0, 1]]], np.float32)
            if pose is None
            else np.asarray(pose, np.float32)[None, None]
        )
        if backend != "metal":
            camera, poses = torch.tensor(camera, device=backend), torch.tensor(poses, device=backend)
        with tempfile.TemporaryDirectory() as tmp:
            if mode == "gbuffer":
                sensor = spatialrt.GBufferSplitSpaceSensor(
                    registry,
                    np.full((1, HEIGHT, WIDTH, 3), 32, np.uint8),
                    np.full((1, HEIGHT, WIDTH), background_m * 100, np.float32),
                    1,
                    fov_deg=FOV,
                    device=backend,
                )

                def render(rgbd):
                    return sensor.render(poses, camera, rgbd=rgbd)
            else:
                path = Path(tmp) / "constant.npz"
                spatialrt.SceneCapsule(
                    np.zeros((1, 3), np.float32),
                    np.full((1, 6, 4, 4, 3), 32, np.uint8),
                    np.full((1, 6, 4, 4), background_m * 100, np.float32),
                ).save(path)
                cfg = SplitSpaceCameraCfg(path, width=WIDTH, height=HEIGHT, fov_deg=FOV, offset_pos=(0, 0, 0))
                sensor = spatialrt.SplitSpaceSensor(cfg, 1, device=backend, dynamic_meshes=registry)

                def render(rgbd):
                    return sensor.render_raw_cuda(camera, poses, rgbd=rgbd)

            try:
                rgbd = render(True)[0].detach().cpu().float().numpy().copy()
                rgb = render(False)[0].detach().cpu().numpy().copy()
            finally:
                if hasattr(sensor, "close"):
                    sensor.close()
        return rgbd, rgb

    def check_case(self, vertices, faces, backend, mode, background_m=5.0):
        actual, rgb = self.render_case(vertices, faces, backend, mode, background_m)
        if mode == "lightfield":
            focal = WIDTH / (2 * math.tan(math.radians(FOV / 2)))
            xx, yy = np.meshgrid(
                (np.arange(WIDTH) + 0.5 - WIDTH / 2) / focal, (np.arange(HEIGHT) + 0.5 - HEIGHT / 2) / focal
            )
            background = background_m / np.sqrt(1 + xx * xx + yy * yy)
        else:
            background = background_m
        expected, hit = ray_reference(vertices, faces, background)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual[..., 0] > 0.5, hit)
        np.testing.assert_allclose(actual[..., 3], expected, atol=0.0021, rtol=0)
        if hit.any():
            self.assertGreaterEqual(float(actual[..., 3][hit].min()), NEAR - 0.00001)
            np.testing.assert_allclose(
                actual[..., :3][hit], np.broadcast_to(COLOR, (int(hit.sum()), 3)), atol=0.0005, rtol=0
            )
        expected_rgb = np.uint8(np.clip(actual[..., :3], 0, 1) * 255 + 0.5)
        self.assertLessEqual(int(np.abs(rgb.astype(int) - expected_rgb.astype(int)).max()), 1)

    def test_clipping_depth_and_winding(self):
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                for name, vertices in fixtures().items():
                    for face in ([0, 1, 2], [2, 1, 0]):
                        with self.subTest(backend=backend, mode=mode, case=name, face=face):
                            self.check_case(vertices, np.array([face], np.int32), backend, mode)

    def test_occlusion_and_shared_edge(self):
        # Two triangles form a plane crossing the near plane; their shared edge must not crack.
        vertices = np.array(
            [[0.005, -0.03, -0.03], [0.1, 0.06, -0.03], [0.1, 0.06, 0.04], [0.005, -0.03, 0.04]], np.float32
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                for background_m in (0.06, 5.0):
                    with self.subTest(backend=backend, mode=mode, background=background_m):
                        self.check_case(vertices, faces, backend, mode, background_m)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA v4 tile-index regression")
    def test_large_mesh_clipped_piece_indices(self):
        # Only the final triangle is visible. Its two clipped pieces straddle
        # the uint16/int32 index boundary at 32,768 original triangles.
        offscreen = np.array([[1, 100, 100], [1, 101, 100], [1, 100, 101]], np.float32)
        visible = fixtures()["original_failure"]
        vertices = np.concatenate([offscreen, visible])
        expected_faces = np.array([[3, 4, 5]], np.int32)
        for mode in ("gbuffer", "lightfield"):
            expected, expected_rgb = self.render_case(vertices, expected_faces, "cuda:0", mode)
            for triangle_count in (32768, 32769):
                faces = np.tile(np.array([[0, 1, 2]], np.int32), (triangle_count, 1))
                faces[-1] = expected_faces[0]
                with self.subTest(mode=mode, triangle_count=triangle_count):
                    actual, rgb = self.render_case(vertices, faces, "cuda:0", mode)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(rgb, expected_rgb)

    def test_camera_and_link_transform(self):
        vertices = fixtures()["behind_eye"]
        faces = np.array([[0, 1, 2]], np.int32)
        angle = math.radians(37)
        # Rotate and translate the camera and object together in LH centimeters.
        pose = [120, -70, 30, 0, 0, math.sin(angle / 2), math.cos(angle / 2)]
        cam = [120, -70, 30, 0, 37, 0]
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                original, _ = self.render_case(vertices, faces, backend, "gbuffer")
                transformed, _ = self.render_case(vertices, faces, backend, "gbuffer", pose=pose, cam=cam)
                np.testing.assert_array_equal(transformed[..., 0] > 0.5, original[..., 0] > 0.5)
                np.testing.assert_allclose(transformed[..., 3], original[..., 3], atol=0.0005, rtol=0)

    def test_clipped_material_tag(self):
        vertices = fixtures()["original_failure"]
        faces = np.array([[0, 1, 2]], np.int32)
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                with self.subTest(backend=backend, mode=mode):
                    unlit, _ = self.render_case(vertices, faces, backend, mode)
                    oak, _ = self.render_case(vertices, faces, backend, mode, roughness=-2.0)
                    np.testing.assert_array_equal(oak[..., 3], unlit[..., 3])
                    self.assertTrue(np.isfinite(oak).all())
                    self.assertGreater(int(np.any(oak[..., :3] != unlit[..., :3], axis=-1).sum()), 100)


if __name__ == "__main__":
    unittest.main()
