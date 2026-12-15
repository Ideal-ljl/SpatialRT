# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Normalized sRGB/linear RGB conversion at material input and display boundaries.

Transfer functions: https://www.w3.org/TR/css-color-4/#color-conversion-code
No automatic range detection or clipping: mistyped colors must fail at ingestion.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

ColorSpace = Literal["srgb", "linear"]


def validate_color_space(color_space: str) -> None:
    if color_space not in ("srgb", "linear"):
        raise ValueError(f"color_space must be 'srgb' or 'linear', got {color_space!r}")


def validate_rgb(rgb, *, name: str = "RGB") -> np.ndarray | torch.Tensor:
    """Return float32 RGB in [0, 1], retaining a tensor's device."""
    if isinstance(rgb, torch.Tensor):
        values = rgb.to(dtype=torch.float32)
        finite = torch.isfinite(values).all()
    else:
        values = np.asarray(rgb, dtype=np.float32)
        finite = np.isfinite(values).all()
    if values.ndim < 1 or values.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3), got {tuple(values.shape)}")
    if not finite:
        raise ValueError(f"{name} must contain only finite values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{name} must be normalized to [0, 1]; divide 0-255 RGB by 255 explicitly")
    return values


def srgb_to_linear(rgb) -> np.ndarray | torch.Tensor:
    """Decode normalized display RGB to linear RGB (NumPy or Torch)."""
    values = validate_rgb(rgb)
    where = torch.where if isinstance(values, torch.Tensor) else np.where
    return where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb) -> np.ndarray | torch.Tensor:
    """Encode normalized linear RGB as display RGB (NumPy or Torch)."""
    values = validate_rgb(rgb)
    where = torch.where if isinstance(values, torch.Tensor) else np.where
    return where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def to_linear_rgb(rgb, color_space: ColorSpace = "srgb") -> np.ndarray | torch.Tensor:
    """Validate the declared source space and decode at most once."""
    validate_color_space(color_space)
    return srgb_to_linear(rgb) if color_space == "srgb" else validate_rgb(rgb)


def material_colors(rgb: np.ndarray, roughness: np.ndarray, color_space: ColorSpace) -> np.ndarray:
    """Pack the native ABI: linear albedo for lit modes, display RGB for unlit.

    The public input space never depends on roughness. Conversion happens once
    when registering a mesh, including mixed per-vertex material modes.
    """
    values = validate_rgb(rgb)
    linear = to_linear_rgb(values, color_space)
    packed = linear.copy()
    unlit = (roughness >= -1.5) & (roughness < 0)
    if unlit.any():
        packed[unlit] = values[unlit] if color_space == "srgb" else linear_to_srgb(values[unlit])
    return packed
