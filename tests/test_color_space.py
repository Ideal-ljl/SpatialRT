# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Color contracts across material ingestion, adapters, baking and native rendering."""

import importlib.util
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from spatialrt import DynamicMeshRegistry, linear_to_srgb, srgb_to_linear
from spatialrt.baker.mesh_baker import bake_capsule_from_mesh_gpu, load_urdf_dynamic_links
from spatialrt.ops.visual_dr import VisualDRCfg, VisualDRController
from spatialrt.world.mutator import WorldMutator

VERTICES = np.array([[1, -0.4, -0.4], [1, 0.4, -0.4], [1, 0, 0.4]], np.float32)
FACES = np.array([[0, 1, 2]], np.int32)
BACKENDS = (["metal"] if platform.system() == "Darwin" else []) + (
    ["cuda:0"] if torch.cuda.is_available() else []
)


def decode_reference(rgb):
    """Float64 scalar reference, independent of the vectorized library helper."""
    a = np.asarray(rgb, np.float64)
    return np.array([c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in a.flat]).reshape(
        a.shape
    )


def registry(colors, space="srgb", roughness=0.4):
    reg = DynamicMeshRegistry()
    reg.add_link_mesh(VERTICES, FACES, vertex_colors_rgb=colors, roughness=roughness, color_space=space)
    return reg


class TestColorSpaceCPU(unittest.TestCase):
    def test_transfer_known_values_and_random_roundtrip(self):
        # Includes the low-intensity linear segment and the transfer-function knee.
        values = np.array([0, 0.001, 0.02, 0.04045, 0.05, 0.18, 0.5, 0.8, 1], np.float32)
        linear = np.array(
            [
                0,
                0.00007739938,
                0.00154798762,
                0.00313080495,
                0.0039359395,
                0.02721178095,
                0.21404114048,
                0.60382733886,
                1,
            ],
            np.float32,
        )
        for tensor in (False, True):
            with self.subTest(tensor=tensor):
                source = np.repeat(values[:, None], 3, axis=1)
                actual = srgb_to_linear(torch.tensor(source) if tensor else source)
                np.testing.assert_allclose(
                    actual, np.repeat(linear[:, None], 3, axis=1), atol=1e-7, rtol=1e-6
                )
                np.testing.assert_allclose(linear_to_srgb(actual), source, atol=2e-7, rtol=0)
        colors = np.random.default_rng(719).uniform(0, 1, (256, 3)).astype(np.float32)
        np.testing.assert_allclose(srgb_to_linear(colors), decode_reference(colors), atol=3e-7, rtol=0)
        np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(colors)), colors, atol=2e-7, rtol=0)

    def test_default_and_explicit_linear_all_material_modes(self):
        colors = np.array([[0.02, 0.5, 1], [0.1, 0.8, 0.3], [0, 0.04045, 0.6]], np.float32)
        linear = decode_reference(colors).astype(np.float32)
        for roughness in (-2, -1.5, -1, 0, 0.05, 0.4, 1):
            with self.subTest(roughness=roughness):
                srgb = registry(colors, roughness=roughness).build_dict()["v_col"]
                explicit = registry(linear, "linear", roughness).build_dict()["v_col"]
                expected = colors if -1.5 <= roughness < 0 else linear
                np.testing.assert_allclose(srgb[:, :3], expected, atol=1.5e-7, rtol=0)
                np.testing.assert_allclose(explicit, srgb, atol=1.5e-7, rtol=0)

    def test_primitives_and_empty_mesh_preserve_contract(self):
        color = (0.5, 0.2, 0.04)
        for kind in ("box", "cylinder", "empty", "table"):
            for space in ("srgb", "linear"):
                with self.subTest(kind=kind, space=space):
                    reg = DynamicMeshRegistry()
                    kwargs = {"color_rgb": color, "color_space": space}
                    if kind == "box":
                        reg.add_box_link((1, 1, 1), **kwargs)
                    elif kind == "cylinder":
                        reg.add_cylinder_link(0.1, 0.2, **kwargs)
                    elif kind == "table":
                        reg.add_procedural_tabletop(**kwargs)
                    else:
                        reg.add_link_mesh(np.empty((0, 3)), np.empty((0, 3)), roughness=-1, **kwargs)
                    data = reg.build_dict()["v_col"]
                    expected = np.array(color) if space == "linear" else decode_reference(color)
                    if kind == "empty":
                        expected = np.array(color) if space == "srgb" else linear_to_srgb(color)
                        np.testing.assert_array_equal(data[:, 3], -1)
                    np.testing.assert_allclose(
                        data[:, :3], np.broadcast_to(expected, data[:, :3].shape), atol=1e-7
                    )

    def test_mixed_vertex_materials_and_no_input_mutation(self):
        colors = np.full((9, 3), 0.5, np.float32)
        roughness = np.repeat([-1, 0.4, -2], 3).astype(np.float32)
        for space, values in (("srgb", colors), ("linear", decode_reference(colors).astype(np.float32))):
            original = values.copy()
            reg = DynamicMeshRegistry()
            reg.add_link_mesh(
                np.tile(VERTICES, (3, 1)),
                np.arange(9).reshape(3, 3),
                vertex_colors_rgb=values,
                vertex_roughness=roughness,
                color_space=space,
            )
            data = reg.build_dict()["v_col"]
            np.testing.assert_allclose(data[:3, :3], 0.5, atol=1e-7)
            np.testing.assert_allclose(data[3:, :3], 0.21404114048, atol=1e-7)
            np.testing.assert_array_equal(values, original)
            # Registry retains a snapshot, even if a caller reuses its input buffer.
            values[:] = 0
            np.testing.assert_array_equal(reg.build_dict()["v_col"], data)

    def test_invalid_input_fails_without_registering_partial_mesh(self):
        invalid = [
            {"color_rgb": (255, 128, 0)},
            {"color_rgb": (-0.1, 0.5, 1)},
            {"color_rgb": (np.nan, 0, 1)},
            {"color_rgb": (np.inf, 0, 1)},
            {"color_rgb": (0.5, 0.5)},
            {"color_space": "sgrb"},
            {"vertex_colors_rgb": np.zeros((3, 4))},
            {"vertex_colors_rgb": np.zeros(9)},
            {"vertex_roughness": [0.5, 0.5]},
            {"vertex_roughness": [0.5, np.nan, 0.5]},
        ]
        reg = DynamicMeshRegistry()
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    reg.add_link_mesh(VERTICES, FACES, **kwargs)
                self.assertEqual(reg.num_links, 0)
                self.assertEqual(reg._v_offset, 0)
        for func in (linear_to_srgb, srgb_to_linear):
            for bad in ([0, 2, 0], [np.nan, 0, 0], [0, 0]):
                with self.assertRaises(ValueError):
                    func(bad)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is optional")
    def test_mujoco_matches_public_color_input(self):
        import mujoco
        from spatialrt.adapters.mujoco import extract_mujoco_dynamic_meshes

        colors = [(0.02, 0.2, 0.5), (0.9, 0.4, 0.15), (0, 1, 0.6)]
        bodies = "".join(
            f'<body name="b{i}"><geom type="box" size=".1 .1 .1" rgba="{r} {g} {b} 1"/></body>'
            for i, (r, g, b) in enumerate(colors)
        )
        model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
        extracted, ids = extract_mujoco_dynamic_meshes(model)
        direct = DynamicMeshRegistry()
        for c in colors:
            direct.add_box_link((0.2, 0.2, 0.2), color_rgb=c, roughness=0.4)
        self.assertEqual(len(ids), len(colors))
        np.testing.assert_array_equal(extracted.build_dict()["v_col"], direct.build_dict()["v_col"])

    def test_usd_authored_linear_color_not_decoded(self):
        from spatialrt.adapters.robolab import _inspect_material_props

        shader = SimpleNamespace(
            GetInput=lambda name: SimpleNamespace(Get=lambda: (0.2, 0.5, 0.03))
            if name == "diffuse_color_constant"
            else None
        )
        prim = SimpleNamespace(IsValid=lambda: True, GetChildren=lambda: [shader])
        material = SimpleNamespace(GetPrim=lambda: prim, GetPath=lambda: "/material")
        usd_shade = SimpleNamespace(Shader=lambda s: s)
        color, _, _, _ = _inspect_material_props(material, "/object", usd_shade)
        np.testing.assert_array_equal(color, [0.2, 0.5, 0.03])

    def test_urdf_and_world_mutator_use_the_public_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robot.urdf"
            path.write_text(
                '<robot name="r"><link name="b"><visual><geometry><box size="1 1 1"/>'
                "</geometry></visual></link></robot>"
            )
            reg = load_urdf_dynamic_links(path, default_color=(0.5, 0.5, 0.5))
            np.testing.assert_allclose(reg.build_dict()["v_col"][:, :3], 0.21404114, atol=1e-7)
            reg = load_urdf_dynamic_links(path, default_color=(0.5, 0.5, 0.5), color_space="linear")
            np.testing.assert_array_equal(reg.build_dict()["v_col"][:, :3], 0.5)
        mutator = WorldMutator()
        mutator.spawn_obstacle("crate", (0, 0, 0), color_rgb=(0.5, 0.5, 0.5))
        reg = DynamicMeshRegistry()
        mutator.register_into_dynamic_meshes(reg)
        np.testing.assert_allclose(reg.build_dict()["v_col"][:, :3], 0.21404114, atol=1e-7)

    def test_static_baker_srgb_and_linear_equivalence(self):
        colors = np.array([[0.5, 0.2, 0.02]], np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for space, c in (("srgb", colors), ("linear", decode_reference(colors))):
                path = bake_capsule_from_mesh_gpu(
                    VERTICES,
                    FACES,
                    np.zeros((1, 3), np.float32),
                    Path(tmp) / (space + ".npz"),
                    tri_colors_rgb=c,
                    face_res=4,
                    esdf_res_m=2,
                    device="cpu",
                    cast_sun_shadows=False,
                    color_space=space,
                )
                with np.load(path) as data:
                    frames.append((data["probes_rgb_u8"].copy(), data["probes_rad_cm"].copy()))
            np.testing.assert_array_equal(frames[0][0], frames[1][0])
            np.testing.assert_array_equal(frames[0][1], frames[1][1])

    def test_dr_override_uses_declared_space_and_validates_range(self):
        def make(cfg):
            return VisualDRController(cfg, 2, 2, 1, 1, ["box"], 32, 32, 74, 10, torch.device("cpu"))

        for space, expected in (("srgb", 0.21404114), ("linear", 0.5)):
            dr = make(
                VisualDRCfg(
                    enabled=True,
                    enable_link_material_dr=True,
                    full_color_link_indices=(0,),
                    full_color_rgb_range=(0.5, 0.5),
                    full_color_space=space,
                )
            )
            dr.reset()
            np.testing.assert_allclose(dr.link_mat_dr[..., :3], expected, atol=1e-7)
        for kwargs in (
            {"full_color_space": "bad"},
            {"full_color_rgb_range": (0, 255)},
            {"full_color_rgb_range": (0.8, 0.2)},
        ):
            with self.assertRaises(ValueError):
                make(VisualDRCfg(**kwargs))


@unittest.skipUnless(BACKENDS, "Requires native Metal or CUDA")
class TestColorSpaceNative(unittest.TestCase):
    def test_absolute_lit_and_unlit_rgb_against_float64_reference(self):
        from benchmarks.validate_color_contract import check, configurations

        for backend in BACKENDS:
            for mode, view, roughness, palette, colors in configurations():
                with self.subTest(
                    backend=backend, mode=mode, view=view, roughness=roughness, palette=palette
                ):
                    row, _, _ = check(backend, mode, view, roughness, colors)
                    self.assertTrue(row["pass"], row)

    def test_srgb_linear_equivalence_for_multiple_colors_materials_and_views(self):
        from benchmarks.validate_vertex_colors import cases, render

        rng = np.random.default_rng(591)
        palettes = [np.array([[0, 0.02, 0.5], [0.04045, 0.8, 1], [0.6, 0.2, 0.1]], np.float32)]
        palettes.extend(rng.uniform(0, 1, (3, 3)).astype(np.float32) for _ in range(5))
        for backend in BACKENDS:
            for mode in ("gbuffer", "lightfield"):
                for name in ("tilted_triangle", "near_crossing"):
                    vertices, faces, _ = cases()[name]
                    for roughness in (-1, 0.05, 0.4, 1):
                        for colors in palettes:
                            with self.subTest(backend=backend, mode=mode, view=name, roughness=roughness):
                                srgb, rgb_s = render(
                                    vertices, faces, colors, backend, mode, roughness=roughness
                                )
                                linear, rgb_l = render(
                                    vertices,
                                    faces,
                                    decode_reference(colors),
                                    backend,
                                    mode,
                                    roughness=roughness,
                                    color_space="linear",
                                )
                                self.assertTrue(np.isfinite(srgb).all())
                                np.testing.assert_array_equal(srgb[..., 3], linear[..., 3])
                                np.testing.assert_allclose(
                                    srgb[..., :3], linear[..., :3], atol=0.0005, rtol=0
                                )
                                self.assertLessEqual(
                                    int(np.abs(rgb_s.astype(int) - rgb_l.astype(int)).max()), 1
                                )

    @unittest.skipUnless(torch.cuda.is_available(), "Visual DR requires CUDA")
    def test_unlit_dr_override_is_encoded_once(self):
        from spatialrt import GBufferSplitSpaceSensor

        reg = DynamicMeshRegistry()
        reg.add_link_mesh(VERTICES, FACES, color_rgb=(0.8, 0.2, 0.1), roughness=-1)
        cfg = VisualDRCfg(
            enabled=True,
            enable_link_material_dr=True,
            full_color_link_indices=(0,),
            full_color_rgb_range=(0.5, 0.5),
            link_roughness_jitter=0,
        )
        sensor = GBufferSplitSpaceSensor(
            reg,
            np.zeros((1, 48, 64, 3), np.uint8),
            np.full((1, 48, 64), 500, np.float32),
            1,
            device="cuda:0",
            visual_dr=cfg,
        )
        poses = torch.tensor([[[0, 0, 0, 0, 0, 0, 1]]], dtype=torch.float32, device="cuda:0")
        cam = torch.zeros((1, 6), device="cuda:0")
        result = sensor.render(poses, cam)[0].float().cpu().numpy()
        foreground = result[..., 3] < 2
        self.assertGreater(foreground.sum(), 100)
        np.testing.assert_allclose(result[..., :3][foreground], 0.5, atol=0.0005, rtol=0)


if __name__ == "__main__":
    unittest.main()
