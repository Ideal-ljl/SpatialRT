# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native color regressions independent of screen-space raster interpolation."""

import platform
import unittest

import numpy as np
import torch

from benchmarks.validate_vertex_colors import cases, metrics, reference, render

BACKENDS = (["metal"] if platform.system() == "Darwin" else []) + (
    ["cuda:0"] if torch.cuda.is_available() else []
)


@unittest.skipUnless(BACKENDS, "Requires native Metal or CUDA")
class TestVertexColors(unittest.TestCase):
    def test_ray_reference_and_winding(self):
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                for name, (vertices, faces, colors) in cases().items():
                    for reverse in (False, True):
                        with self.subTest(backend=backend, mode=mode, case=name, reverse=reverse):
                            winding = faces[:, ::-1].copy() if reverse else faces
                            actual, rgb = render(vertices, winding, colors, backend, mode)
                            expected, foreground = reference(vertices, faces, colors, mode)
                            row = metrics(actual, rgb, expected, foreground)
                            self.assertTrue(row["pass"], row)

    def test_quad_triangulation_invariance(self):
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                with self.subTest(backend=backend, mode=mode):
                    a, _ = render(*cases()["quad_diagonal_a"], backend, mode)
                    b, _ = render(*cases()["quad_diagonal_b"], backend, mode)
                    np.testing.assert_allclose(a[..., :3], b[..., :3], atol=0.0005, rtol=0)
                    np.testing.assert_allclose(a[..., 3], b[..., 3], atol=0.004, rtol=0)

    def test_coplanar_priority_and_separated_surface_occlusion(self):
        vertices = np.array(
            [[1, -0.7, -0.6], [1, 0.7, -0.6], [1, 0, 0.7], [1, -0.2, -0.2], [1, 0.2, -0.2], [1, 0, 0.2]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        colors = np.array([[0.8, 0.2, 0.1]] * 3 + [[0.1, 0.8, 0.2]] * 3, dtype=np.float32)
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                outer, _ = render(vertices, faces[:1], colors, backend, mode)
                inner, _ = render(vertices, faces[1:], colors, backend, mode)
                inner_mask = inner[..., 1] > 0.7
                self.assertGreater(int(inner_mask.sum()), 10)
                inner_over_outer = outer.copy()
                inner_over_outer[inner_mask] = inner[inner_mask]
                for reverse in (False, True):
                    ordered = faces[::-1].copy() if reverse else faces
                    expected = inner_over_outer if reverse else outer
                    for repeat in range(4):
                        with self.subTest(backend=backend, mode=mode, reverse=reverse, repeat=repeat):
                            actual, _ = render(vertices, ordered, colors, backend, mode)
                            np.testing.assert_allclose(actual, expected, atol=0.0005, rtol=0)
                # 0.1 mm separation at 1 m is larger than the roundoff tie tolerance.
                # The nearer surface must win even though its primitive ID is higher.
                separated = vertices.copy()
                separated[3:, 0] -= 0.0001
                actual, _ = render(separated, faces, colors, backend, mode)
                expected, foreground = reference(separated, faces, colors, mode)
                np.testing.assert_allclose(actual[foreground], expected[foreground], atol=0.0005, rtol=0)


if __name__ == "__main__":
    unittest.main()
