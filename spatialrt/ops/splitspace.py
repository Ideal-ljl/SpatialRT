# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CUDA SplitSpace RGB-D Sensor & Dynamic Articulated Mesh Registry.

Implements both:
  1. `SplitSpaceSensor` (`RoboLabCudaCamera` drop-in compatible):
     360-deg Spherical Light-Field Capsule + Dynamic Articulated Link Z-Buffer Fusion
     with native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
  2. `GBufferSplitSpaceSensor`:
     Live UE 5.8.2 G-Buffer background + Batched CUDA Dynamic Link Z-Buffer Compositor.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .compiler import ensure_spatialrt_cuda_lib
from .color import ColorSpace, material_colors, validate_color_space
from .esdf import ESDFCollider
from .visual_dr import VisualDRCfg, VisualDRController

TILE_SZ = 16
MAX_TILE_TRIS = 4096
CUDA_MAX_GRID_Y = 65535


@dataclass
class SplitSpaceCameraCfg:
    """Camera configuration compatible with Isaac Lab's `TiledCameraCfg` (`ros` and `opengl` conventions)."""

    capsule_path: str | Path
    width: int = 128
    height: int = 128
    fov_deg: float = 78.0
    offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12)
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    convention: str = "ros"  # "ros" (+X fwd, +Y left, +Z up) or "opengl" (-Z fwd, +X right, +Y up)
    max_depth_m: float = 25.0
    exposure_scale: float = 0.98
    contact_shadow: bool = False
    cams_per_world: int = 1
    max_scratch_cams: int = 8192
    visual_dr: VisualDRCfg | None = None

    @classmethod
    def from_pinhole_params(
        cls,
        capsule_path: str | Path,
        width: int,
        height: int,
        focal_length: float,
        horizontal_aperture: float,
        offset_pos: tuple[float, float, float],
        offset_quat_wxyz: tuple[float, float, float, float],
        convention: str = "opengl",
        cams_per_world: int = 1,
    ) -> "SplitSpaceCameraCfg":
        hfov_deg = 2.0 * math.atan(0.5 * float(horizontal_aperture) / max(float(focal_length), 1e-6)) * (180.0 / math.pi)
        return cls(
            capsule_path=capsule_path,
            width=width,
            height=height,
            fov_deg=hfov_deg,
            offset_pos=offset_pos,
            offset_quat_wxyz=offset_quat_wxyz,
            convention=convention,
            cams_per_world=cams_per_world,
        )


@dataclass
class _CameraDataCompat:
    output: dict[str, torch.Tensor]
    pos_w: torch.Tensor
    quat_w_ros: torch.Tensor
    focal_px: torch.Tensor | None = None
    principal_point_px: torch.Tensor | None = None
    fov_deg: torch.Tensor | None = None
    intrinsic_matrices: torch.Tensor | None = None


class DynamicMeshRegistry:
    """RH meter-space meshes with normalized sRGB color inputs by default.

    Declare ``color_space="linear"`` for already-linear albedo. Color-space
    conversion and validation happen at registration, never per render call.
    """

    def __init__(self) -> None:
        self._v_pos: list[np.ndarray] = []
        self._v_nrm: list[np.ndarray] = []
        self._v_col: list[np.ndarray] = []
        self._v_link: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._v_offset: int = 0
        self.num_links: int = 0
        self.link_names: list[str] = []

    def add_link_mesh(
        self,
        verts_m: np.ndarray,
        tris: np.ndarray,
        color_rgb: tuple[float, float, float] = (0.82, 0.84, 0.88),
        roughness: float = 0.40,
        vertex_colors_rgb: np.ndarray | None = None,
        vertex_normals_m: np.ndarray | None = None,
        vertex_roughness: np.ndarray | None = None,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        """Register an RH, meter-space mesh.

        color_rgb and vertex_colors_rgb use color_space for every material mode.
        Defaults to normalized sRGB; already-linear albedo needs explicit
        color_space="linear". Unlit materials (-1.5 <= roughness < 0) bypass
        lighting/tone mapping. Roughness below -1.5 selects a separate oak palette.
        """
        validate_color_space(color_space)
        v_m = np.asarray(verts_m, dtype=np.float32).reshape(-1, 3)
        f_i = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        if len(v_m) == 0 or len(f_i) == 0:
            return self.add_box_link(
                (0.001, 0.001, 0.001), color_rgb=color_rgb, roughness=roughness,
                name=name, color_space=color_space,
            )

        v_lh = np.empty_like(v_m)
        v_lh[:, 0] = v_m[:, 0] * 100.0
        v_lh[:, 1] = -v_m[:, 1] * 100.0
        v_lh[:, 2] = v_m[:, 2] * 100.0
        f_lh = f_i[:, [0, 2, 1]].copy()

        p0, p1, p2 = v_lh[f_lh[:, 0]], v_lh[f_lh[:, 1]], v_lh[f_lh[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        auto_nrm = np.zeros_like(v_lh)
        np.add.at(auto_nrm, f_lh[:, 0], fn)
        np.add.at(auto_nrm, f_lh[:, 1], fn)
        np.add.at(auto_nrm, f_lh[:, 2], fn)
        auto_nrm /= np.maximum(np.linalg.norm(auto_nrm, axis=1, keepdims=True), 1e-8)

        if vertex_normals_m is not None and len(vertex_normals_m) == len(v_m):
            nm = np.asarray(vertex_normals_m, dtype=np.float32).reshape(len(v_m), 3)
            nrm = np.stack([nm[:, 0], -nm[:, 1], nm[:, 2]], axis=-1)
            n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
            bad = n_len[:, 0] < 1e-6
            nrm = nrm / np.maximum(n_len, 1e-8)
            if np.any(bad):
                nrm[bad] = auto_nrm[bad]
        else:
            nrm = auto_nrm

        if vertex_roughness is not None:
            vr = np.asarray(vertex_roughness, dtype=np.float32)
            if vr.shape not in ((len(v_lh),), (len(v_lh), 1)):
                raise ValueError(f"vertex_roughness must have shape ({len(v_lh)},) or ({len(v_lh)}, 1)")
            vr = vr.reshape(len(v_lh), 1)
        else:
            vr = np.full((len(v_lh), 1), float(roughness), dtype=np.float32)
        if not np.isfinite(vr).all():
            raise ValueError("roughness must contain only finite values")

        if vertex_colors_rgb is not None:
            vc = np.asarray(vertex_colors_rgb, dtype=np.float32)
            if vc.shape != (len(v_lh), 3):
                raise ValueError(f"vertex_colors_rgb must have shape ({len(v_lh)}, 3), got {vc.shape}")
        else:
            color = np.asarray(color_rgb, dtype=np.float32)
            if color.shape != (3,):
                raise ValueError(f"color_rgb must have shape (3,), got {color.shape}")
            vc = np.tile(color, (len(v_lh), 1))
        col = np.concatenate([material_colors(vc, vr[:, 0], color_space), vr], axis=1)

        lid = self.num_links
        self._v_pos.append(v_lh)
        self._v_nrm.append(nrm)
        self._v_col.append(col)
        self._v_link.append(np.full((len(v_lh),), lid, dtype=np.int32))
        self._tris.append(f_lh + self._v_offset)
        self._v_offset += len(v_lh)
        self.num_links += 1
        self.link_names.append(name or f"link_{lid}")
        return lid

    def add_box_link(
        self,
        size_xyz_m: tuple[float, float, float],
        color_rgb: tuple[float, float, float] = (0.85, 0.38, 0.15),
        roughness: float = 0.42,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        hx, hy, hz = 0.5 * size_xyz_m[0], 0.5 * size_xyz_m[1], 0.5 * size_xyz_m[2]
        verts = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=roughness, name=name, color_space=color_space,
        )

    def add_cylinder_link(
        self,
        radius_m: float,
        height_m: float,
        segs: int = 20,
        color_rgb: tuple[float, float, float] = (0.72, 0.74, 0.78),
        roughness: float = 0.32,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * height_m
        vb = np.stack([radius_m * ca, radius_m * sa, np.full(segs, -hz)], axis=1)
        vt = np.stack([radius_m * ca, radius_m * sa, np.full(segs, hz)], axis=1)
        verts = np.concatenate([vb, vt, [[0.0, 0.0, -hz]], [[0.0, 0.0, hz]]], axis=0).astype(np.float32)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, j, segs + j], [i, segs + j, segs + i], [cb, j, i], [ct, segs + i, segs + j]])
        return self.add_link_mesh(
            verts, np.asarray(tris, dtype=np.int32), color_rgb=color_rgb,
            roughness=roughness, name=name, color_space=color_space,
        )

    def add_procedural_tabletop(
        self,
        size_xy_m: tuple[float, float] = (1.20, 1.40),
        thickness_m: float = 0.04,
        z_top_m: float = 0.0,
        color_rgb: tuple[float, float, float] = (0.76, 0.60, 0.42),
        name: str = "procedural_tabletop",
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        """Adds a zero-texture-VRAM 3D procedural tabletop link (`roughness=-2.0` tag) supporting per-world Visual DR."""
        hx, hy = 0.5 * float(size_xy_m[0]), 0.5 * float(size_xy_m[1])
        z0, z1 = float(z_top_m) - float(thickness_m), float(z_top_m)
        verts = np.array([
            [-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0],
            [-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=-2.0, name=name, color_space=color_space,
        )

    def build_dict(self) -> dict[str, np.ndarray | int]:
        if self.num_links == 0:
            self.add_box_link((0.01, 0.01, 0.01), name="_dummy_hidden")
        return {
            "num_links": self.num_links,
            "num_verts": int(self._v_offset),
            "num_tris": int(sum(len(t) for t in self._tris)),
            "v_pos": np.concatenate(self._v_pos, axis=0).astype(np.float32),
            "v_nrm": np.concatenate(self._v_nrm, axis=0).astype(np.float32),
            "v_col": np.concatenate(self._v_col, axis=0).astype(np.float32),
            "v_link": np.concatenate(self._v_link, axis=0).astype(np.int32),
            "tris": np.concatenate(self._tris, axis=0).astype(np.int32),
        }


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., :1]
    qv = q[..., 1:]
    tt = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * tt + torch.linalg.cross(qv, tt, dim=-1)


class SplitSpaceSensor:
    """High-throughput Pure-CUDA SplitSpace RGB-D Sensor (`sm_80` / `sm_86` / `sm_89` / `sm_90+`).

    Drop-in compatible with Isaac Lab 2.x & 3.0 (`SensorBase` / `TiledCamera`), MuJoCo, AirSim,
    and OpenFlyV2, while supporting native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
    """

    def __new__(
        cls,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, torch.Tensor] | None = None,
        visual_dr: VisualDRCfg | None = None,
    ) -> "SplitSpaceSensor":
        if cls is SplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalSplitSpaceSensor

            return object.__new__(MetalSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, torch.Tensor] | None = None,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)  # Total camera streams N_cams = N_worlds * cams_per_world
        self.cams_per_world = max(1, int(cfg.cams_per_world))
        self.num_worlds = max(1, (self.num_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.dev = torch.device(device)

        lib_path = ensure_spatialrt_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.spatialrt_cuda_render_lightfield_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_lightfield_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 19
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        self._has_user_dyn = dynamic_meshes is not None and dynamic_meshes.num_links > 0
        reg = dynamic_meshes if self._has_user_dyn else DynamicMeshRegistry()
        md = reg.build_dict()
        self.link_names = list(reg.link_names)

        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.W = int(cfg.width)
        self.H = int(cfg.height)

        with torch.cuda.device(self.dev):
            if shared_scene_tensors is not None:
                self.probes_pos = shared_scene_tensors["probes_pos"]
                self.probes_rgb = shared_scene_tensors["probes_rgb"]
                self.probes_rad = shared_scene_tensors["probes_rad"]
                self.esdf_collider: ESDFCollider | None = shared_scene_tensors.get("esdf_collider")  # type: ignore[assignment]
                self.has_esdf = self.esdf_collider is not None
                self.v_pos = shared_scene_tensors.get("v_pos")
                self.v_nrm = shared_scene_tensors.get("v_nrm")
                self.v_col = shared_scene_tensors.get("v_col")
                self.v_link = shared_scene_tensors.get("v_link")
                self.tris = shared_scene_tensors.get("tris")
            else:
                cap = np.load(Path(cfg.capsule_path), allow_pickle=False)
                if "probes_pos_cm" in cap.files:
                    p_pos_cm = cap["probes_pos_cm"].astype(np.float32)
                else:
                    pm = cap["probes_pos_m"].astype(np.float32)
                    p_pos_cm = np.stack([pm[:, 0] * 100.0, -pm[:, 1] * 100.0, pm[:, 2] * 100.0], axis=-1)
                p_rgb = cap["probes_rgb_u8"].astype(np.uint8)
                p_rad_cm = (
                    cap["probes_rad_cm"].astype(np.float32)
                    if "probes_rad_cm" in cap.files
                    else (cap["probes_rad_m"].astype(np.float32) * 100.0)
                )
                self.probes_pos = torch.from_numpy(p_pos_cm).to(self.dev).contiguous()
                self.probes_rgb = torch.from_numpy(p_rgb).to(self.dev).contiguous()
                self.probes_rad = torch.from_numpy(p_rad_cm).to(self.dev).contiguous()
                self.has_esdf = "esdf_m" in cap.files and "esdf_bounds_m" in cap.files
                if self.has_esdf:
                    self.esdf_collider = ESDFCollider(cap["esdf_m"], cap["esdf_bounds_m"], device=self.dev)
                else:
                    self.esdf_collider = None
                self.v_pos = None

            if self.v_pos is None:
                self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
                self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
                self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
                self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
                self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            self.P = int(self.probes_pos.shape[0])
            self.S = int(self.probes_rgb.shape[2])

            self._offset_pos = torch.tensor(cfg.offset_pos, dtype=torch.float32, device=self.dev).view(1, 3)
            oq = torch.tensor(cfg.offset_quat_wxyz, dtype=torch.float32, device=self.dev)
            self._offset_quat = (oq / torch.linalg.norm(oq).clamp_min(1e-8)).view(1, 4)

            if cfg.convention.lower() == "opengl":
                self._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.dev)
            else:
                self._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            # Hardware gridDim.y cap is 65,535; static scenes up to 65,535 envs execute in 1 zero-slice launch
            max_safe_grid_y = max(self.cams_per_world, (CUDA_MAX_GRID_Y // self.cams_per_world) * self.cams_per_world)
            if self._has_user_dyn:
                bytes_per_cam = max(1, num_tiles * MAX_TILE_TRIS * 4 + max(1, self.V) * 32 + num_tiles * 4 + 80)
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(self.dev)
                    out_bytes = self.num_envs * self.H * self.W * 8
                    budget_bytes = max(256 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
                    vram_cap = max(self.cams_per_world, budget_bytes // bytes_per_cam)
                except Exception:
                    vram_cap = int(cfg.max_scratch_cams)
                target_cams = min(int(cfg.max_scratch_cams), vram_cap, max_safe_grid_y)
                aligned_chunk = max(
                    self.cams_per_world,
                    min(max_safe_grid_y, (target_cams // self.cams_per_world) * self.cams_per_world),
                )
                self._scratch_cams = min(self.num_envs, aligned_chunk)
            else:
                self._scratch_cams = min(self.num_envs, max_safe_grid_y)

            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty(
                (self._scratch_cams, max(1, self.V), 8) if self._has_user_dyn else (1, 1, 8),
                dtype=torch.float32,
                device=self.dev,
            )
            self.tile_counts = torch.empty((self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev)
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * MAX_TILE_TRIS,) if self._has_user_dyn else (1,),
                dtype=torch.int32,
                device=self.dev,
            )
            self.out_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None
            self.out_rgb_u8: torch.Tensor | None = None

            self._dummy_lh_poses = torch.zeros((self.num_worlds, self.num_links, 7), dtype=torch.float32, device=self.dev)
            self._dummy_lh_poses[:, :, 2] = -999999.0
            self._dummy_lh_poses[:, :, 6] = 1.0

            self.data = _CameraDataCompat(
                output={},
                pos_w=torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev),
                quat_w_ros=torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev),
            )

            eff_dr_cfg = visual_dr if visual_dr is not None else cfg.visual_dr
            self.visual_dr: VisualDRController | None = None
            if eff_dr_cfg is not None and eff_dr_cfg.enabled:
                self.visual_dr = VisualDRController(
                    cfg=eff_dr_cfg,
                    num_cams=self.num_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=float(cfg.fov_deg),
                    max_depth_m=float(cfg.max_depth_m),
                    device=self.dev,
                    allow_cam_geom_dr=True,
                )
                if eff_dr_cfg.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )
                self._sync_camera_data_intrinsics()

    # ---- Isaac Lab 2.x & 3.0 SensorBase / TiledCamera Drop-In Compatibility Interface ----
    has_debug_vis_implementation: bool = False
    supports_batch_update: bool = False
    is_initialized: bool = True
    _is_visualizing: bool = False

    @property
    def device(self) -> str:
        return str(self.dev)

    @property
    def num_instances(self) -> int:
        return self.num_envs

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.H, self.W)

    def _sync_camera_data_intrinsics(self) -> None:
        if self.visual_dr is not None:
            self.data.focal_px = self.visual_dr.cam_intrinsics[:, 0]
            self.data.principal_point_px = self.visual_dr.cam_intrinsics[:, 1:3]
            self.data.fov_deg = self.visual_dr.fov_deg_eff
            self.data.intrinsic_matrices = self.visual_dr.build_intrinsic_matrices()

    def reset(self, env_ids=None, seed: int | None = None, *args, cam_ids=None, **kwargs) -> None:
        if self.visual_dr is not None:
            seed_val = int(seed) if (isinstance(seed, int) and not isinstance(seed, bool)) else None
            self.visual_dr.reset(env_ids=env_ids, seed=seed_val, cam_ids=cam_ids)
            self._sync_camera_data_intrinsics()

    def update(self, dt: float = 0.0, force_recompute: bool = False, *args, **kwargs) -> None:
        pass

    def set_debug_vis(self, debug_vis: bool) -> bool:
        return False

    def _clear_callbacks(self) -> None:
        pass

    def export_shared_tensors(self) -> dict[str, object]:
        """Shares static LightField + dynamic link mesh buffers across multi-camera rigs with 0 extra VRAM."""
        return {
            "probes_pos": self.probes_pos,
            "probes_rgb": self.probes_rgb,
            "probes_rad": self.probes_rad,
            "esdf_collider": self.esdf_collider,
            "v_pos": self.v_pos,
            "v_nrm": self.v_nrm,
            "v_col": self.v_col,
            "v_link": self.v_link,
            "tris": self.tris,
        }

    def convert_rh_cam_to_cuda_deg(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pos_loc = base_pos_w - env_origins if env_origins is not None else base_pos_w
        q_base = F.normalize(base_quat_wxyz, dim=-1)
        n = pos_loc.shape[0]
        if self.visual_dr is not None and self.visual_dr.cfg.has_cam_extrinsics_dr:
            off_pos = self._offset_pos + self.visual_dr.ext_pos_delta_m[:n]
            off_quat = F.normalize(_quat_mul_wxyz(self._offset_quat.expand(n, 4), self.visual_dr.ext_quat_delta[:n]), dim=-1)
        else:
            off_pos = self._offset_pos.expand_as(pos_loc)
            off_quat = self._offset_quat.expand_as(q_base)
        cam_pos_m = pos_loc + _quat_rotate_wxyz(q_base, off_pos)
        cam_q = F.normalize(_quat_mul_wxyz(q_base, off_quat), dim=-1)

        self.data.pos_w = cam_pos_m + (env_origins if env_origins is not None else 0.0)
        self.data.quat_w_ros = cam_q

        n = cam_pos_m.shape[0]
        f_rh = _quat_rotate_wxyz(cam_q, self._basis_fwd.expand(n, 3))
        r_rh = _quat_rotate_wxyz(cam_q, self._basis_rgt.expand(n, 3))
        u_rh = _quat_rotate_wxyz(cam_q, self._basis_up.expand(n, 3))

        fx, fy, fz = f_rh[:, 0], -f_rh[:, 1], f_rh[:, 2]
        rz = r_rh[:, 2]
        uz = u_rh[:, 2]

        rad2deg = 180.0 / 3.141592653589793
        pitch_deg = torch.asin(fz.clamp(-1.0, 1.0)) * rad2deg
        yaw_deg = torch.atan2(fy, fx) * rad2deg
        roll_deg = torch.atan2(-rz, uz) * rad2deg

        return torch.stack([
            cam_pos_m[:, 0] * 100.0,
            -cam_pos_m[:, 1] * 100.0,
            cam_pos_m[:, 2] * 100.0,
            pitch_deg,
            yaw_deg,
            roll_deg,
        ], dim=-1).contiguous()

    @staticmethod
    def convert_rh_links_to_cuda(
        link_states_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Converts right-handed meter poses `[N_worlds, L, 7]` (`xyz_m, qw, qx, qy, qz`) to CUDA kernel coordinates."""
        pos_m = link_states_w[:, :, :3]
        if env_origins is not None:
            pos_m = pos_m - env_origins.unsqueeze(1)
        q_wxyz = F.normalize(link_states_w[:, :, 3:7], dim=-1)
        qw, qx, qy, qz = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
        return torch.stack([
            pos_m[..., 0] * 100.0,
            -pos_m[..., 1] * 100.0,
            pos_m[..., 2] * 100.0,
            -qx,
            qy,
            -qz,
            qw,
        ], dim=-1).contiguous()

    # Keep exact alias for RoboLab / Isaac Lab compatibility
    convert_isaac_links_to_cuda = convert_rh_links_to_cuda

    def _apply_sensor_post_dr(self, clean_rgbd: torch.Tensor, stream: int) -> torch.Tensor:
        assert self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr
        n_cams = int(clean_rgbd.shape[0])
        if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
            self.out_obs_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
        obs_buf = self.out_obs_rgbd_f16[:n_cams]
        dr = self.visual_dr
        cfg_dr = dr.cfg
        en_photo = 1 if (cfg_dr.enable_photometric_dr and dr.photo_params is not None) else 0
        en_depth = 1 if (cfg_dr.enable_depth_dr and dr.depth_params is not None) else 0
        need_halo = 1 if cfg_dr.needs_halo_tile else 0
        seed_u64 = int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF
        f_idx = int(dr.frame_idx) & 0xFFFFFFFF

        max_grid = CUDA_MAX_GRID_Y
        for s in range(0, n_cams, max_grid):
            e = min(n_cams, s + max_grid)
            pp_ptr = dr.photo_params[s:e].data_ptr() if (en_photo and dr.photo_params is not None) else 0
            dp_ptr = dr.depth_params[s:e].data_ptr() if (en_depth and dr.depth_params is not None) else 0
            bs_ptr = dr.cam_base_seeds[s:e].data_ptr() if dr.cam_base_seeds is not None else 0
            fi_ptr = dr.cam_frame_indices[s:e].data_ptr() if dr.cam_frame_indices is not None else 0
            err = self._fn_sensor_dr(
                clean_rgbd[s:e].data_ptr(),
                obs_buf[s:e].data_ptr(),
                pp_ptr,
                dp_ptr,
                bs_ptr,
                fi_ptr,
                e - s,
                self.W,
                self.H,
                en_photo,
                en_depth,
                need_halo,
                s,
                seed_u64,
                f_idx,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
        dr.frame_idx += 1
        if dr.cam_frame_indices is not None:
            dr.cam_frame_indices[:n_cams].add_(1)
        return obs_buf

    def render_raw_cuda(
        self,
        cam_deg_gpu: torch.Tensor,
        lh_poses_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        cams_per_world: int | None = None,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        """Direct low-level CUDA launch with `[N_cams, 6]` camera poses and `[N_worlds, L, 7]` link poses.

        Note: Decoupled FP16 sensor post-DR (`enable_photometric_dr` / `enable_depth_dr`) runs when
        `rgbd=True` and `apply_sensor_dr=True`; `rgbd=False` outputs raw 3D-rendered `uint8` RGB directly.
        """
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.num_envs, f"Requested n_cams={n_cams} > max_envs={self.num_envs}"
        k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
        has_dyn = self._has_user_dyn and lh_poses_gpu is not None
        if has_dyn:
            poses_buf = lh_poses_gpu.contiguous()
            v_cnt, t_cnt = self.V, self.T
        else:
            poses_buf = self._dummy_lh_poses
            v_cnt, t_cnt = 0, 0

        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty((self.num_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            out_buf = self.out_rgb_u8[:n_cams]

        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        step = max(k_cams, (self._scratch_cams // k_cams) * k_cams) if self._scratch_cams >= k_cams else self._scratch_cams

        use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr

        if not use_3d_dr:
            if n_cams <= step:
                err = self._fn(
                    self.v_pos.data_ptr(),
                    self.v_nrm.data_ptr(),
                    self.v_col.data_ptr(),
                    self.v_link.data_ptr(),
                    self.tris.data_ptr(),
                    self.probes_pos.data_ptr(),
                    self.probes_rgb.data_ptr(),
                    self.probes_rad.data_ptr(),
                    poses_buf.data_ptr(),
                    cam_ctg.data_ptr(),
                    self.cam_scratch.data_ptr(),
                    self.pv_scratch.data_ptr(),
                    self.tile_counts.data_ptr(),
                    self.tile_lists.data_ptr(),
                    out_buf.data_ptr(),
                    self.P,
                    self.S,
                    n_cams,
                    v_cnt,
                    t_cnt,
                    self.num_links,
                    self.W,
                    self.H,
                    float(self.cfg.fov_deg),
                    float(self.cfg.exposure_scale),
                    1 if self.cfg.contact_shadow else 0,
                    1 if rgbd else 0,
                    k_cams,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT SplitSpace CUDA kernel failed with cudaError_t={err}")
            else:
                for s in range(0, n_cams, step):
                    e = min(n_cams, s + step)
                    chunk_n = e - s
                    poses_chunk = poses_buf[s // k_cams : (e + k_cams - 1) // k_cams] if has_dyn else poses_buf
                    err = self._fn(
                        self.v_pos.data_ptr(),
                        self.v_nrm.data_ptr(),
                        self.v_col.data_ptr(),
                        self.v_link.data_ptr(),
                        self.tris.data_ptr(),
                        self.probes_pos.data_ptr(),
                        self.probes_rgb.data_ptr(),
                        self.probes_rad.data_ptr(),
                        poses_chunk.data_ptr(),
                        cam_ctg[s:e].data_ptr(),
                        self.cam_scratch.data_ptr(),
                        self.pv_scratch.data_ptr(),
                        self.tile_counts.data_ptr(),
                        self.tile_lists.data_ptr(),
                        out_buf[s:e].data_ptr(),
                        self.P,
                        self.S,
                        chunk_n,
                        v_cnt,
                        t_cnt,
                        self.num_links,
                        self.W,
                        self.H,
                        float(self.cfg.fov_deg),
                        float(self.cfg.exposure_scale),
                        1 if self.cfg.contact_shadow else 0,
                        1 if rgbd else 0,
                        k_cams,
                        stream,
                    )
                    if err != 0:
                        raise RuntimeError(f"SpatialRT SplitSpace CUDA kernel failed with cudaError_t={err}")
        else:
            dr = self.visual_dr
            assert dr is not None
            has_intr = dr.cfg.has_cam_intrinsics_dr
            for s in range(0, n_cams, step):
                e = min(n_cams, s + step)
                chunk_n = e - s
                w_s = s // k_cams
                w_e = (e + k_cams - 1) // k_cams
                poses_chunk = poses_buf[w_s:w_e] if has_dyn else poses_buf
                intr_ptr = dr.cam_intrinsics[s:e].data_ptr() if has_intr else 0
                lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (has_dyn and dr.link_mat_dr is not None) else 0
                wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (has_dyn and dr.world_light_dr is not None) else 0
                wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (has_dyn and dr.world_table_dr is not None) else 0
                err = self._fn_dr(
                    self.v_pos.data_ptr(),
                    self.v_nrm.data_ptr(),
                    self.v_col.data_ptr(),
                    self.v_link.data_ptr(),
                    self.tris.data_ptr(),
                    self.probes_pos.data_ptr(),
                    self.probes_rgb.data_ptr(),
                    self.probes_rad.data_ptr(),
                    poses_chunk.data_ptr(),
                    cam_ctg[s:e].data_ptr(),
                    intr_ptr,
                    lmat_ptr,
                    wlgt_ptr,
                    wtbl_ptr,
                    self.cam_scratch.data_ptr(),
                    self.pv_scratch.data_ptr(),
                    self.tile_counts.data_ptr(),
                    self.tile_lists.data_ptr(),
                    out_buf[s:e].data_ptr(),
                    self.P,
                    self.S,
                    chunk_n,
                    v_cnt,
                    t_cnt,
                    self.num_links,
                    self.W,
                    self.H,
                    float(self.cfg.fov_deg),
                    float(self.cfg.exposure_scale),
                    1 if self.cfg.contact_shadow else 0,
                    1 if rgbd else 0,
                    k_cams,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT SplitSpace VisualDR CUDA kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return self._apply_sensor_post_dr(out_buf, stream)
        return out_buf

    def render_from_isaac_states(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        dynamic_link_states_w: torch.Tensor | None = None,
        preconverted_lh_poses: torch.Tensor | None = None,
        cams_per_world: int | None = None,
        return_clean: bool = False,
    ) -> torch.Tensor:
        """Renders `[N_cams, H, W, 4]` FP16 RGB-D directly in GPU HBM from right-handed meter poses."""
        cam_deg = self.convert_rh_cam_to_cuda_deg(base_pos_w, base_quat_wxyz, env_origins)
        lh_poses = None
        if self._has_user_dyn and preconverted_lh_poses is not None:
            lh_poses = preconverted_lh_poses
        elif self._has_user_dyn and dynamic_link_states_w is not None:
            w_origins = env_origins
            k_cams = int(cams_per_world if cams_per_world is not None else self.cams_per_world)
            if w_origins is not None and w_origins.shape[0] != dynamic_link_states_w.shape[0] and k_cams > 1:
                w_origins = w_origins[::k_cams]
            lh_poses = self.convert_rh_links_to_cuda(dynamic_link_states_w[:, : self.num_links, :7], w_origins)

        n_cams = int(cam_deg.shape[0])
        obs_buf = self.render_raw_cuda(cam_deg, lh_poses_gpu=lh_poses, rgbd=True, cams_per_world=cams_per_world)
        clean_buf = self.out_rgbd_f16[:n_cams] if hasattr(self, "out_rgbd_f16") else obs_buf
        max_d = float(self.cfg.max_depth_m)

        obs_rgb = obs_buf[..., :3]
        obs_depth = obs_buf[..., 3:4].clamp(0.0, max_d)
        if obs_buf.data_ptr() == clean_buf.data_ptr():
            # Zero duplicate clamp or tensor allocation when sensor post-DR is inactive (read-only shared views)
            clean_rgb = obs_rgb
            clean_depth = obs_depth
        else:
            clean_rgb = clean_buf[..., :3]
            clean_depth = clean_buf[..., 3:4].clamp(0.0, max_d)

        self.data.output = {
            "rgb": obs_rgb,
            "distance_to_image_plane": obs_depth,
            "rgbd": obs_buf,
            "clean_rgb": clean_rgb,
            "clean_depth": clean_depth,
            "clean_rgbd": clean_buf,
        }
        return clean_buf if return_clean else obs_buf

    def query_esdf_clearance_m(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.has_esdf or self.esdf_collider is None:
            raise RuntimeError("This scene capsule does not include a precomputed 3D-ESDF grid.")
        return self.esdf_collider.query_clearance_m(points_w, env_origins=env_origins)


class GBufferSplitSpaceSensor:
    """Mode A Live G-Buffer SplitSpace Compositor: fuses live UE 5.8.2 `(bg_rgb, bg_depth_cm)` buffers
    with `N` concurrent dynamic articulated robots & interactive items in GPU HBM.
    """

    def __new__(
        cls,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> "GBufferSplitSpaceSensor":
        if cls is GBufferSplitSpaceSensor and str(device).lower().startswith("metal"):
            from .metal import MetalGBufferSplitSpaceSensor

            return object.__new__(MetalGBufferSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
    ) -> None:
        self.dev = torch.device(device)
        lib_path = ensure_spatialrt_cuda_lib(self.dev)
        self.lib = ctypes.CDLL(str(lib_path))
        self._fn = self.lib.spatialrt_cuda_render_gbuffer_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_gbuffer_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 18
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        md = dynamic_meshes.build_dict()
        self.link_names = list(dynamic_meshes.link_names)
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.max_envs = int(max_envs)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.cams_per_world = max(1, int(cams_per_world))
        self.num_worlds = max(1, (self.max_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.max_depth_m = float(max_depth_m)

        with torch.cuda.device(self.dev):
            self.bg_rgb = torch.as_tensor(bg_rgb_u8, dtype=torch.uint8, device=self.dev).contiguous()
            self.bg_depth = torch.as_tensor(bg_depth_cm, dtype=torch.float32, device=self.dev).contiguous()
            assert self.bg_rgb.ndim == 4 and self.bg_rgb.shape[-1] == 3
            self.H = int(self.bg_rgb.shape[1])
            self.W = int(self.bg_rgb.shape[2])

            self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
            self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
            self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
            self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
            self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            max_safe_grid_y = max(self.cams_per_world, (CUDA_MAX_GRID_Y // self.cams_per_world) * self.cams_per_world)
            bytes_per_cam = max(1, num_tiles * MAX_TILE_TRIS * 4 + max(1, self.V) * 32 + num_tiles * 4 + 80)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(self.dev)
                out_bytes = self.max_envs * self.H * self.W * 8
                budget_bytes = max(256 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
                vram_cap = max(self.cams_per_world, budget_bytes // bytes_per_cam)
            except Exception:
                vram_cap = 8192
            target_cams = min(self.max_envs, vram_cap, max_safe_grid_y)
            self._scratch_cams = min(
                self.max_envs,
                max(self.cams_per_world, (target_cams // self.cams_per_world) * self.cams_per_world),
            )
            self.bg_indices = torch.zeros((self.max_envs,), dtype=torch.int32, device=self.dev)
            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty((self._scratch_cams, max(1, self.V), 8), dtype=torch.float32, device=self.dev)
            self.tile_counts = torch.empty((self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev)
            self.tile_lists = torch.empty((self._scratch_cams * num_tiles * MAX_TILE_TRIS,), dtype=torch.int32, device=self.dev)
            self.out_rgb_u8 = torch.empty((self.max_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            self.out_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None

            self.visual_dr: VisualDRController | None = None
            if visual_dr is not None and visual_dr.enabled:
                self.visual_dr = VisualDRController(
                    cfg=visual_dr,
                    num_cams=self.max_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=self.fov_deg,
                    max_depth_m=self.max_depth_m,
                    device=self.dev,
                    allow_cam_geom_dr=False,
                )
                if visual_dr.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )

    def reset(self, env_ids=None, seed: int | None = None, *, cam_ids=None) -> None:
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)

    def render(
        self,
        lh_poses_gpu: torch.Tensor,
        cam_deg_gpu: torch.Tensor,
        bg_indices_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        n_cams = int(cam_deg_gpu.shape[0])
        assert n_cams <= self.max_envs
        bg_idx = bg_indices_gpu.contiguous() if bg_indices_gpu is not None else self.bg_indices[:n_cams]
        out_buf = self.out_rgbd_f16[:n_cams] if rgbd else self.out_rgb_u8[:n_cams]
        poses_ctg = lh_poses_gpu.contiguous()
        cam_ctg = cam_deg_gpu.contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        k_cams = self.cams_per_world
        step = max(k_cams, (self._scratch_cams // k_cams) * k_cams) if self._scratch_cams >= k_cams else self._scratch_cams
        use_3d_dr = self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr

        if not use_3d_dr:
            if n_cams <= step:
                err = self._fn(
                    self.v_pos.data_ptr(),
                    self.v_nrm.data_ptr(),
                    self.v_col.data_ptr(),
                    self.v_link.data_ptr(),
                    self.tris.data_ptr(),
                    self.bg_rgb.data_ptr(),
                    self.bg_depth.data_ptr(),
                    poses_ctg.data_ptr(),
                    cam_ctg.data_ptr(),
                    bg_idx.data_ptr(),
                    self.cam_scratch.data_ptr(),
                    self.pv_scratch.data_ptr(),
                    self.tile_counts.data_ptr(),
                    self.tile_lists.data_ptr(),
                    out_buf.data_ptr(),
                    n_cams,
                    self.V,
                    self.T,
                    self.num_links,
                    self.W,
                    self.H,
                    self.fov_deg,
                    self.exposure_scale,
                    1 if rgbd else 0,
                    k_cams,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT GBuffer CUDA kernel failed with cudaError_t={err}")
            else:
                for s in range(0, n_cams, step):
                    e = min(n_cams, s + step)
                    chunk_n = e - s
                    poses_chunk = poses_ctg[s // k_cams : (e + k_cams - 1) // k_cams]
                    err = self._fn(
                        self.v_pos.data_ptr(),
                        self.v_nrm.data_ptr(),
                        self.v_col.data_ptr(),
                        self.v_link.data_ptr(),
                        self.tris.data_ptr(),
                        self.bg_rgb.data_ptr(),
                        self.bg_depth.data_ptr(),
                        poses_chunk.data_ptr(),
                        cam_ctg[s:e].data_ptr(),
                        bg_idx[s:e].data_ptr(),
                        self.cam_scratch.data_ptr(),
                        self.pv_scratch.data_ptr(),
                        self.tile_counts.data_ptr(),
                        self.tile_lists.data_ptr(),
                        out_buf[s:e].data_ptr(),
                        chunk_n,
                        self.V,
                        self.T,
                        self.num_links,
                        self.W,
                        self.H,
                        self.fov_deg,
                        self.exposure_scale,
                        1 if rgbd else 0,
                        k_cams,
                        stream,
                    )
                    if err != 0:
                        raise RuntimeError(f"SpatialRT GBuffer CUDA kernel failed with cudaError_t={err}")
        else:
            dr = self.visual_dr
            assert dr is not None
            for s in range(0, n_cams, step):
                e = min(n_cams, s + step)
                chunk_n = e - s
                w_s = s // k_cams
                w_e = (e + k_cams - 1) // k_cams
                poses_chunk = poses_ctg[w_s:w_e]
                lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if dr.link_mat_dr is not None else 0
                wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if dr.world_light_dr is not None else 0
                wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if dr.world_table_dr is not None else 0
                err = self._fn_dr(
                    self.v_pos.data_ptr(),
                    self.v_nrm.data_ptr(),
                    self.v_col.data_ptr(),
                    self.v_link.data_ptr(),
                    self.tris.data_ptr(),
                    self.bg_rgb.data_ptr(),
                    self.bg_depth.data_ptr(),
                    poses_chunk.data_ptr(),
                    cam_ctg[s:e].data_ptr(),
                    bg_idx[s:e].data_ptr(),
                    lmat_ptr,
                    wlgt_ptr,
                    wtbl_ptr,
                    self.cam_scratch.data_ptr(),
                    self.pv_scratch.data_ptr(),
                    self.tile_counts.data_ptr(),
                    self.tile_lists.data_ptr(),
                    out_buf[s:e].data_ptr(),
                    chunk_n,
                    self.V,
                    self.T,
                    self.num_links,
                    self.W,
                    self.H,
                    self.fov_deg,
                    self.exposure_scale,
                    1 if rgbd else 0,
                    k_cams,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT GBuffer VisualDR CUDA kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
                self.out_obs_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            obs_buf = self.out_obs_rgbd_f16[:n_cams]
            dr = self.visual_dr
            cfg_dr = dr.cfg
            en_photo = 1 if (cfg_dr.enable_photometric_dr and dr.photo_params is not None) else 0
            en_depth = 1 if (cfg_dr.enable_depth_dr and dr.depth_params is not None) else 0
            need_halo = 1 if cfg_dr.needs_halo_tile else 0
            seed_u64 = int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF
            f_idx = int(dr.frame_idx) & 0xFFFFFFFF
            for s in range(0, n_cams, CUDA_MAX_GRID_Y):
                e = min(n_cams, s + CUDA_MAX_GRID_Y)
                pp_ptr = dr.photo_params[s:e].data_ptr() if (en_photo and dr.photo_params is not None) else 0
                dp_ptr = dr.depth_params[s:e].data_ptr() if (en_depth and dr.depth_params is not None) else 0
                bs_ptr = dr.cam_base_seeds[s:e].data_ptr() if dr.cam_base_seeds is not None else 0
                fi_ptr = dr.cam_frame_indices[s:e].data_ptr() if dr.cam_frame_indices is not None else 0
                err = self._fn_sensor_dr(
                    out_buf[s:e].data_ptr(),
                    obs_buf[s:e].data_ptr(),
                    pp_ptr,
                    dp_ptr,
                    bs_ptr,
                    fi_ptr,
                    e - s,
                    self.W,
                    self.H,
                    en_photo,
                    en_depth,
                    need_halo,
                    s,
                    seed_u64,
                    f_idx,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT GBuffer Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
            dr.frame_idx += 1
            if dr.cam_frame_indices is not None:
                dr.cam_frame_indices[:n_cams].add_(1)
            return obs_buf
        return out_buf


# Drop-in aliases for Isaac Lab / RoboLab scripts
RoboLabCameraCfg = SplitSpaceCameraCfg
RoboLabCudaCamera = SplitSpaceSensor
