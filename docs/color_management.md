<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Color input contract

Public mesh/material inputs now default to **normalized sRGB**. A color's meaning
no longer changes when roughness switches between lit and unlit modes. The
library handles conversion; applications and examples do not need gamma fixes.

```python
from spatialrt import DynamicMeshRegistry

meshes = DynamicMeshRegistry()
meshes.add_box_link((0.2, 0.2, 0.2), color_rgb=(0.8, 0.4, 0.15))

# Already-linear material data, e.g. authored USD diffuseColor:
meshes.add_link_mesh(vertices, triangles,
                    vertex_colors_rgb=linear_albedo,
                    color_space="linear")
```

## Scope and validation

| Input | Behavior |
| --- | --- |
| `add_link_mesh` | `color_rgb` / `[V,3]` `vertex_colors_rgb` default to sRGB; explicit `color_space="linear"` accepts linear albedo |
| `add_box_link`, `add_cylinder_link`, `add_procedural_tabletop` | Same keyword and validation |
| `load_urdf_dynamic_links` | `default_color` defaults to sRGB; explicit linear supported |
| `bake_capsule_from_mesh_gpu` | `[F,3]` `tri_colors_rgb` defaults to sRGB; explicit linear supported |
| MuJoCo geom colors | Forwarded as sRGB; the registry performs conversion |
| RoboLab/USD | Authored linear material values are explicitly tagged linear; textures use the shared decoder |
| Visual DR full overrides | `full_color_space="srgb"`; use `"linear"` for a linear sampling range |
| AirSim, quickstart, CLI and offline WorldMutator | Ordinary registry calls inherit the sRGB default |

Inputs must have the documented shape, be finite and lie in `[0,1]`. Unknown
space names, 0–255 values, NaN/Inf, and invalid vertex color/roughness shapes
raise `ValueError` before registering a partial mesh. There is no automatic
range guessing or silent clipping. Convert bytes explicitly with
`rgb_u8.astype(np.float32) / 255`.

`spatialrt.srgb_to_linear` and `spatialrt.linear_to_srgb` support NumPy/Torch and
use the piecewise [sRGB transfer functions](https://www.w3.org/TR/css-color-4/#color-conversion-code).
CUDA, Metal and the PyTorch baker use the corresponding display transfer after
tone mapping, replacing their gamma-2.2 approximation.

Mesh conversion happens once at registration. The native ABI still stores
linear albedo for lit materials and display RGB for unlit ones; this is now an
internal distinction. Per-vertex roughness is handled individually. Procedural
oak retains its separate palette. Cubemap/G-buffer images are already display
RGB and are not decoded again as material albedo.

Visual DR full overrides become linear albedo once at reset; CUDA encodes them
when they target unlit materials. Multiplicative tint remains a dimensionless
gain. Tabletop palettes and sensor-image controls retain their display-space
semantics.

## Migration

**The default interpretation of lit mesh and static-baker colors has changed.**
External callers that already supply linear albedo or manually decode textures
must add `color_space="linear"`, or remove that decode and pass original sRGB.
Use `full_color_space="linear"` to preserve a linear DR sampling distribution.
The library cannot infer a misdeclared space from numeric values alone.

Repository MuJoCo/RoboLab imports are migrated. Manual conversions have been
removed from both material validation scripts; they use the ordinary API.
RoboLab's auto-bake cache key includes material colors and a new version marker
to avoid reusing an old color bake. User-supplied capsules are not rewritten;
re-bake if their original colors were interpreted incorrectly. Because the
display transfer also changed, old rendered datasets are not promised to be
pixel-identical even with explicit linear input.

## Regression checks

`tests/test_color_space.py` checks known transfer values, 256 random RGB colors,
primitive/mesh registration, mixed materials, invalid input, empty-mesh fallback,
input-buffer ownership, actual MuJoCo extraction, USD material-value inspection,
URDF/offline WorldMutator, static baking and Visual DR.

Native CUDA/Metal checks include:

- 96 source-space equivalence configurations per backend: two compositors,
  tilted/near-clipped geometry, four roughness modes and six color sets. Each
  checks RGB-D and uint8 output from equivalent sRGB/linear inputs.
- 128 absolute-color configurations per backend: dark, grayscale, saturated,
  pastel and four seeded random color sets, four material modes, two views and
  two compositors. Float64 lighting and independent ray/triangle intersections
  supply the reference without calling production conversion helpers. This
  validates SpatialRT's lighting model, not physical parity with another renderer.
- Existing near-plane, perspective-color, geometry, buffer and Visual DR tests.

```bash
python -m unittest discover -s tests -v
python -m benchmarks.validate_color_contract --backend cuda:0 --out outputs/color_contract/cuda
python -m benchmarks.validate_color_contract --backend metal --out outputs/color_contract/metal
```

The validator saves metrics and a color matrix, and exits nonzero on failure.
`.github/workflows/color-contract.yml` runs the CPU test suite, including color contracts, scratch capacity and license headers, with MuJoCo on
Python 3.10/3.12 for pushes and PRs. Native tests require the relevant GPU.
Native GPU tests skip in this CPU workflow. Hosted CI status is reported on the PR.

The original pre-v4 validation on 2026-12-15 used H100/CUDA and M4 Pro/Metal.
See [the upstream merge validation](upstream_merge_validation.md) for the current CUDA v4 integration.

Original results:

| Check | CUDA | Metal |
| --- | ---: | ---: |
| Full unittest suite | 31 passed, 7 platform skips | 29 passed, 9 platform skips |
| Source-space equivalence configurations | 96/96 | 96/96 |
| Absolute-color configurations | 128/128 | 128/128 |
| Maximum foreground RGB error on [0,1] | 0.00027617 | 0.00027631 |

Both RGB-D and uint8 outputs are checked. The 128-case gate requires finite
pixels, foreground RGB maximum error below 0.001, uint8 error below 0.51 code
levels against the unquantized reference, and depth error below 4.1 mm (including
far-background float16 quantization). Existing near-plane tests also pass.
Full RoboLab runtime is not implied by the CPU USD material-value test.

Local artifacts for Cursor:

```text
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/color_contract/metal/color_matrix.png
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/color_contract/metal/color_contract.json
/home/hadoop-mlm/zhangpingrui/SpatialRT/outputs/color_contract/cuda/color_contract.json
```

Full Isaac Sim/RoboLab and live UE daemon runtime validation are unavailable
here. Different lighting models, LF reprojection, overlapping-surface ambiguity
and the separate procedural-oak backend discrepancy remain separate findings.
