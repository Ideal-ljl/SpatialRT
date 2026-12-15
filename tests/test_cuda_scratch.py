# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capacity guarantees for CUDA's clipped-triangle tile lists."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from spatialrt.ops.splitspace import MAX_TILE_TRIS, _compute_v4_scratch_plan


class TestCUDAScratchCapacity(unittest.TestCase):
    def test_clipped_piece_capacity_and_index_width(self):
        props = SimpleNamespace(L2_cache_size=4 * 1024 * 1024, multi_processor_count=64)
        with (
            patch("torch.cuda.get_device_properties", return_value=props),
            patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 8 * 1024**3)),
        ):
            for triangles in (1, 17, 32, 32768, 32769, 65536):
                with self.subTest(triangles=triangles):
                    cams, capacity, use_u16 = _compute_v4_scratch_plan(
                        torch.device("cuda:0"), 8, 2, True, 6, triangles, 32, 32, 4, 8
                    )
                    self.assertGreaterEqual(capacity, min(2 * triangles, MAX_TILE_TRIS))
                    self.assertLessEqual(capacity, MAX_TILE_TRIS)
                    self.assertGreaterEqual(cams, 2)
                    self.assertEqual(cams % 2, 0)
                    max_entry = 2 * (triangles - 1) + 1
                    self.assertEqual(use_u16, max_entry <= torch.iinfo(torch.uint16).max)


if __name__ == "__main__":
    unittest.main()
