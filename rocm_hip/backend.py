# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build/load helpers and a minimal reusable-buffer Mode-B sensor API."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent


def ensure_spatialrt_hip_lib(*, build: bool = True) -> Path:
    """Return the core library, optionally building core and PyTorch adapter.

    No ROCm or torch import occurs until this function is explicitly called.
    """
    library = _ROOT / "_lib" / "libspatialrt_hip.so"
    extension = next(_ROOT.glob("_C*.so"), None)
    if library.is_file() and extension is not None:
        importlib.import_module("rocm_hip._C")
        return library
    if not build:
        raise RuntimeError("ROCm/HIP backend is not built")
    arch = os.environ.get("CMAKE_HIP_ARCHITECTURES") or os.environ.get("PYTORCH_ROCM_ARCH")
    if not arch:
        raise RuntimeError("Set CMAKE_HIP_ARCHITECTURES or PYTORCH_ROCM_ARCH")
    if not library.is_file():
        build_dir = _ROOT / "build"
        subprocess.run([
            "cmake", "-S", str(_ROOT), "-B", str(build_dir),
            f"-DCMAKE_HIP_ARCHITECTURES={arch}", f"-DCMAKE_INSTALL_PREFIX={_ROOT}",
        ], check=True)
        subprocess.run(["cmake", "--build", str(build_dir), "--target", "install", "-j"], check=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_ROCM_ARCH", arch)
    subprocess.run([sys.executable, str(_ROOT / "setup.py"), "build_ext", "--inplace"],
                   cwd=_ROOT, env=env, check=True)
    importlib.invalidate_caches()
    importlib.import_module("rocm_hip._C")
    return library


class SplitSpaceHipSensor:
    """Mode-B spherical light-field renderer with caller-owned reusable buffers.

    Device tensor contents (including indices) are trusted. Host-visible tensor
    metadata is checked by the extension before any allocation, pointer access,
    stream lookup, or device operation.
    """

    def __init__(self) -> None:
        ensure_spatialrt_hip_lib()

    @staticmethod
    def workspace_shapes(n: int, height: int, width: int, vertices: int) -> dict[str, tuple[int, ...]]:
        if not 1 <= n <= 1024:
            raise ValueError("physical batch must be in [1, 1024]")
        if not 1 <= height <= 2048 or not 1 <= width <= 2048:
            raise ValueError("height and width must be in [1, 2048]")
        if not 0 <= vertices <= 100000:
            raise ValueError("vertices must be in [0, 100000]")
        if n * height * width > 67108864:
            raise ValueError("total pixel bound exceeded")
        tiles = n * ((width + 15) // 16) * ((height + 15) // 16)
        if tiles > 262144:
            raise ValueError("tile bound exceeded")
        return {
            "out": (n, height, width, 4),
            "cam_scratch": (n * 80,),
            "pv_scratch": (n * vertices * 32,),
            "tile_counts": (tiles,),
            "tile_lists": (tiles * 4096 if vertices else 0,),
        }

    def render_out(self, *tensors: Any, cams_per_world: int, fov: float = 78.0,
                   exposure: float = 0.98, shadow_mode: int = 0) -> Any:
        import torch

        return torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
            *tensors, cams_per_world, fov, exposure, shadow_mode
        )
