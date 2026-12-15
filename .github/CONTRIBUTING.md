<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to SpatialRT

Thank you for your interest in SpatialRT. New simulator adapters, scene bakers, benchmarks, docs and bug fixes are all welcome. Ports of the SplitSpace operator to additional GPUs and AI accelerators (AMD ROCm, Intel SYCL, Apple Metal, Cambricon MLU, Hygon DCU, Moore Threads, MetaX) — as well as community verification PRs for our standalone **Huawei Ascend 910B / 910C NPU backend ([`ascend_npu/`](../ascend_npu/README.md))** — are especially welcome!

## Development setup

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT
pip install -e ".[dev]"

pytest                 # unit tests, no GPU needed
ruff check .           # lint
spatialrt smoke-test   # end-to-end check, needs a GPU
```

## Where things go

| You are adding | Put it in | Also update |
| :--- | :--- | :--- |
| A change to the CUDA operator | `csrc/splitspace_kernels.cu` and `.h` (the only copy) | [Architecture](../docs/architecture.md) if a kernel changes |
| A simulator adapter | `spatialrt/adapters/<name>.py`, exported in `spatialrt/__init__.py` | [Simulator Adapters](../docs/adapters.md), a script in `examples/simulators/` |
| A scene baker | `spatialrt/baker/` | [Scene Capsules](../docs/scene_capsules.md) |
| A benchmark | `benchmarks/` | |
| A test | `tests/` | |

## Pull requests

- Keep each pull request to one change, with a short description of what it does and how you checked it.
- New code should pass `pytest` and `ruff check .`.
- Changes to the kernels should say which GPUs they were run on and show `spatialrt smoke-test` before and after.
- Start new files with the license header used in the rest of the repository:

  ```python
  # Copyright 2026 The SpatialRT Team. All Rights Reserved.
  # SPDX-License-Identifier: Apache-2.0
  ```

## Reporting issues

Please open a GitHub [Issue](https://github.com/xkqin/SpatialRT/issues) with the output of `spatialrt info` and the smallest script that shows the problem.
