# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import ROCM_HOME, BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent
ROCM = Path(os.environ.get("ROCM_HOME") or ROCM_HOME or "/opt/rocm").resolve()
PREFIX = Path(os.environ.get("SPATIALRT_HIP_PREFIX", ROOT)).resolve()
INCLUDE = PREFIX / "_include"
LIB = PREFIX / "_lib"
if not (INCLUDE / "splitspace_kernels_hip.h").is_file():
    raise RuntimeError("build/install the rocm_hip CMake target before the PyTorch extension")
if not (LIB / "libspatialrt_hip.so").is_file():
    raise RuntimeError("missing installed libspatialrt_hip.so")

# torch.utils.cpp_extension consumes PYTORCH_ROCM_ARCH; it is intentionally not
# defaulted to one accelerator architecture here.
if not os.environ.get("PYTORCH_ROCM_ARCH"):
    raise RuntimeError("Set PYTORCH_ROCM_ARCH for the target ROCm GPU")

qualification_macros = []
if os.environ.get("SPATIALRT_HIP_QUALIFICATION", "0") == "1":
    qualification_macros.append(("SPATIALRT_QUALIFICATION_INSTRUMENTATION", "1"))

setup(
    name="spatialrt-rocm-hip-mode-b",
    version="0.1.0",
    ext_modules=[CppExtension(
        "_C",
        [str(ROOT / "csrc" / "torch_adapter.cpp")],
        include_dirs=[str(INCLUDE), str(ROCM / "include")],
        library_dirs=[str(LIB)],
        libraries=["spatialrt_hip", "c10_hip", "torch_hip"],
        runtime_library_dirs=["$ORIGIN/_lib"],
        define_macros=qualification_macros,
        extra_compile_args=["-O2", "-std=c++20", "-Wall", "-Wextra"],
    )],
    cmdclass={"build_ext": BuildExtension},
)
