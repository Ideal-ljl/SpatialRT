# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""MI210 execution gates for the standalone Mode-B HIP backend."""

from __future__ import annotations

import gc
import importlib

import pytest
import torch
from rocm_hip_fixture import make_fixture, make_workspaces

from rocm_hip import SplitSpaceHipSensor, ensure_spatialrt_hip_lib

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="requires PyTorch ROCm")


@pytest.fixture(scope="module", autouse=True)
def _load_extension():
    if torch.version.hip is not None:
        ensure_spatialrt_hip_lib()
        importlib.import_module("rocm_hip._C")


def render_out(args, h, w, workspaces):
    return torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
        *args, *workspaces, 1, 120.0, 1.0, 0
    )


def test_mi210_build_import_smoke_and_batch_matrix():
    assert "MI210" in torch.cuda.get_device_name(0)
    path = ensure_spatialrt_hip_lib()
    assert path.is_file()
    importlib.import_module("rocm_hip._C")
    sensor = SplitSpaceHipSensor()
    for n in (1, 32, 256):
        args, (h, w) = make_fixture(torch, n)
        ws = make_workspaces(torch, args, h, w)
        pointer = ws[0].data_ptr()
        first = sensor.render_out(
            *args, *ws, cams_per_world=1, fov=120.0, exposure=1.0, shadow_mode=0
        )
        assert first.data_ptr() == pointer
        first_snapshot = first.clone()
        second = render_out(args, h, w, ws)
        torch.cuda.synchronize()
        assert second.data_ptr() == pointer
        assert first.shape == (n, h, w, 4)
        assert first.dtype == torch.float16
        assert torch.isfinite(first).all().item()
        assert torch.equal(first_snapshot, second)


def test_physical_b1024_equals_four_physical_b256_exact():
    args, (h, w) = make_fixture(torch, 1024)
    physical_ws = make_workspaces(torch, args, h, w)
    physical = render_out(args, h, w, physical_ws)
    chunks = []
    for start in range(0, 1024, 256):
        chunk_args = (*args[:8], args[8][start:start + 256].contiguous(),
                      args[9][start:start + 256].contiguous())
        chunk_ws = make_workspaces(torch, chunk_args, h, w)
        chunks.append(render_out(chunk_args, h, w, chunk_ws).clone())
    logical = torch.cat(chunks)
    torch.cuda.synchronize()
    assert torch.equal(physical, logical)
    assert torch.isfinite(physical).all().item()


def test_b1025_rejects_before_pointer_stream_or_dispatch():
    args, (h, w) = make_fixture(torch, 1025, device="cuda")
    ws = make_workspaces(torch, args, h, w)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.max_memory_allocated()
    with pytest.raises(RuntimeError, match="batch"):
        render_out(args, h, w, ws)
    assert torch.cuda.max_memory_allocated() == before


def test_current_stream_ordering_and_recorded_lifetimes():
    args, (h, w) = make_fixture(torch, 32)
    expected_ws = make_workspaces(torch, args, h, w)
    expected = render_out(args, h, w, expected_ws).clone()
    torch.cuda.synchronize()
    delayed = list(make_fixture(torch, 32)[0])
    delayed[6].zero_()
    ws = make_workspaces(torch, delayed, h, w)
    output_ptr = ws[0].data_ptr()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        delay = torch.empty((4096, 4096), device="cuda")
        for _ in range(16):
            delay = delay @ delay
        delayed[6].copy_(args[6])
        producer = torch.cuda.Event()
        producer.record(stream)
        result = render_out(tuple(delayed), h, w, ws)
        consumed = result.clone()
        assert not producer.query()
    del delayed, ws, result, delay
    gc.collect()
    churn = [torch.empty((1 << 20,), dtype=torch.uint8, device="cuda") for _ in range(32)]
    del churn
    stream.synchronize()
    assert consumed.data_ptr() != output_ptr
    assert torch.equal(consumed, expected)
