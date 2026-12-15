# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""MI210 execution gates for the standalone Mode-B HIP backend."""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
from rocm_hip_fixture import make_fixture, make_workspaces

from rocm_hip import SplitSpaceHipSensor, ensure_spatialrt_hip_lib
from rocm_hip import backend as hip_backend
from spatialrt.ops.splitspace import SplitSpaceSensor, _CameraDataCompat

os.environ["SPATIALRT_HIP_QUALIFICATION"] = "1"

pytestmark = pytest.mark.skipif(torch.version.hip is None, reason="requires PyTorch ROCm")


@pytest.fixture(scope="module", autouse=True)
def _load_extension():
    if torch.version.hip is not None:
        root = Path(__file__).resolve().parents[1] / "rocm_hip"
        os.environ["CMAKE_HIP_ARCHITECTURES"] = "gfx90a"
        os.environ["PYTORCH_ROCM_ARCH"] = "gfx90a"
        for directory in (root / "build", root / "_lib", root / "_include"):
            shutil.rmtree(directory, ignore_errors=True)
        for extension in root.glob("_C*.so"):
            extension.unlink()
        (root / hip_backend._STAMP_NAME).unlink(missing_ok=True)
        sys.modules.pop("rocm_hip._C", None)

        library = ensure_spatialrt_hip_lib()
        extension = next(root.glob("_C*.so"))
        stamp_path = root / hip_backend._STAMP_NAME
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        assert stamp == hip_backend._build_fingerprint(root, "gfx90a")
        assert stamp["inputs"]["architecture"]["effective"] == "gfx90a"
        assert stamp["inputs"]["build_options"]["SPATIALRT_HIP_QUALIFICATION"] == "1"
        mtimes = {
            path: path.stat().st_mtime_ns
            for path in (library, root / "_include" / "splitspace_kernels_hip.h", extension, stamp_path)
        }

        assert ensure_spatialrt_hip_lib() == library
        assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes
        module = importlib.import_module("rocm_hip._C")
        assert module.kernel_version() == 0x000100


def render_out(args, h, w, workspaces, *, cams_per_world=1):
    return torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
        *args, *workspaces, cams_per_world, 120.0, 1.0, 0
    )


def qualification_extension():
    module = importlib.import_module("rocm_hip._C")
    assert hasattr(module, "_qualification_stage_counts")
    return module


def upstream_cameras_and_link_poses():
    device = torch.device("cuda")
    sensor = object.__new__(SplitSpaceSensor)
    sensor.visual_dr = None
    sensor._offset_pos = torch.tensor([[0.02, 0.0, 0.01]], device=device)
    sensor._offset_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    sensor._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    sensor._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], device=device)
    sensor._basis_up = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    sensor.data = _CameraDataCompat(
        output={},
        pos_w=torch.empty((0, 3), device=device),
        quat_w_ros=torch.empty((0, 4), device=device),
    )
    base_pos = torch.tensor([
        [0.0, -0.08, 0.0], [0.0, 0.08, 0.0],
        [0.0, -0.08, 0.0], [0.0, 0.08, 0.0],
    ], device=device)
    base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, device=device)
    cams = sensor.convert_rh_cam_to_cuda_deg(base_pos, base_quat)
    link_states = torch.tensor([
        [[0.05, -0.03, 0.02, math.cos(math.pi / 18), 0.0, 0.0,
          math.sin(math.pi / 18)]],
        [[-0.04, 0.02, -0.01, math.cos(math.pi / 24), 0.0,
          math.sin(math.pi / 24), 0.0]],
    ], device=device)
    poses = SplitSpaceSensor.convert_rh_links_to_cuda(link_states)
    assert not torch.equal(poses[..., :3], torch.zeros_like(poses[..., :3]))
    assert not torch.equal(poses[..., 3:6], torch.zeros_like(poses[..., 3:6]))
    return cams, link_states, poses


def test_mi210_build_import_smoke_and_batch_matrix():
    assert "MI210" in torch.cuda.get_device_name(0)
    path = ensure_spatialrt_hip_lib()
    assert path.is_file()
    importlib.import_module("rocm_hip._C")
    sensor = SplitSpaceHipSensor()
    for n in (1, 32, 256, 1024):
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
    ext = qualification_extension()
    ext._reset_qualification_stage_counts()
    physical = render_out(args, h, w, physical_ws)
    assert ext._qualification_stage_counts()["native_checked_dispatch"] == 1
    ext._reset_qualification_stage_counts()
    chunks = []
    for start in range(0, 1024, 256):
        chunk_args = (*args[:8], args[8][start:start + 256].contiguous(),
                      args[9][start:start + 256].contiguous())
        chunk_ws = make_workspaces(torch, chunk_args, h, w)
        chunks.append(render_out(chunk_args, h, w, chunk_ws).clone())
    logical = torch.cat(chunks)
    torch.cuda.synchronize()
    assert ext._qualification_stage_counts()["native_checked_dispatch"] == 4
    assert torch.equal(physical, logical)
    assert torch.isfinite(physical).all().item()


def test_b1025_rejects_before_pointer_stream_or_dispatch():
    args, (h, w) = make_fixture(torch, 1025, device="cuda")
    ws = make_workspaces(torch, args, h, w)
    out_ptr = ws[0].data_ptr()
    workspace_ptrs = tuple(t.data_ptr() for t in ws[1:])
    for index, tensor in enumerate(ws):
        tensor.fill_(index + 11)
    sentinels = tuple(t.clone() for t in ws)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.max_memory_allocated()
    ext = qualification_extension()
    ext._reset_qualification_stage_counts()
    with pytest.raises(RuntimeError, match="batch"):
        render_out(args, h, w, ws)
    assert ext._qualification_stage_counts() == {
        "guard": 0,
        "current_stream": 0,
        "pointer_extraction": 0,
        "native_checked_dispatch": 0,
    }
    assert torch.cuda.max_memory_allocated() == before
    assert ws[0].data_ptr() == out_ptr
    assert tuple(t.data_ptr() for t in ws[1:]) == workspace_ptrs
    assert all(torch.equal(actual, expected) for actual, expected in zip(ws, sentinels))


def test_upstream_pose_converters_dynamic_mesh_and_two_world_camera_isolation():
    args, (h, w) = make_fixture(torch, 4)
    cams, link_states, poses = upstream_cameras_and_link_poses()
    dynamic_args = (*args[:8], poses, cams)
    dynamic = render_out(dynamic_args, h, w,
                         make_workspaces(torch, dynamic_args, h, w),
                         cams_per_world=2).clone()

    empty = (
        torch.empty((0, 3), dtype=torch.float32, device="cuda"),
        torch.empty((0, 3), dtype=torch.float32, device="cuda"),
        torch.empty((0, 4), dtype=torch.float32, device="cuda"),
        torch.empty((0,), dtype=torch.int32, device="cuda"),
        torch.empty((0, 3), dtype=torch.int32, device="cuda"),
    )
    static_args = (*empty, *args[5:8],
                   torch.empty((2, 0, 7), dtype=torch.float32, device="cuda"), cams)
    static = render_out(static_args, h, w,
                        make_workspaces(torch, static_args, h, w),
                        cams_per_world=2).clone()
    torch.cuda.synchronize()
    changed_by_mesh = torch.any(dynamic != static, dim=-1)
    assert changed_by_mesh.any(dim=(1, 2)).tolist() == [True, True, True, True]

    moved_states = link_states.clone()
    moved_states[0, 0, :3] = torch.tensor([0.05, -0.03, 4.0], device="cuda")
    moved_poses = SplitSpaceSensor.convert_rh_links_to_cuda(moved_states)
    moved_args = (*args[:8], moved_poses, cams)
    moved = render_out(moved_args, h, w,
                       make_workspaces(torch, moved_args, h, w),
                       cams_per_world=2).clone()
    torch.cuda.synchronize()
    changed_by_pose = torch.any(dynamic != moved, dim=-1).any(dim=(1, 2))
    assert changed_by_pose.tolist() == [True, True, False, False]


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
