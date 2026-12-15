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


if __name__ == "__main__":
    unittest.main()
