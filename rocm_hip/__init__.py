# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, lazy entrypoint for the standalone ROCm/HIP Mode-B backend."""

from __future__ import annotations

from typing import Any

__all__ = ["SplitSpaceHipSensor", "ensure_spatialrt_hip_lib"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .backend import SplitSpaceHipSensor, ensure_spatialrt_hip_lib

        value = {"SplitSpaceHipSensor": SplitSpaceHipSensor,
                 "ensure_spatialrt_hip_lib": ensure_spatialrt_hip_lib}[name]
        globals()[name] = value
        return value
    raise AttributeError(name)
