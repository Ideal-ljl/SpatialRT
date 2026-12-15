# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare a saved baseline Metal library with the current one on the same Mac.

Run before editing the backend to record the baseline library path:
    python -c 'from spatialrt.ops.compiler import ensure_spatialrt_metal_lib; print(ensure_spatialrt_metal_lib())'
Then, after editing:
    python -m benchmarks.benchmark_metal_buffer_reuse --baseline-library /path/to/baseline.dylib

Both libraries use the same shaders and Python API. Render calls are synchronous;
timings include pose conversion, uploads, compute, waiting, and output readback.
Scene baking, sensor creation, physics, and background generation are excluded.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import statistics
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.benchmark_metal_batch import make_runner
from examples.generate_metal_videos import make_room_capsule
from spatialrt.ops.compiler import ensure_spatialrt_metal_lib


def _worker(connection, library: Path) -> None:
    """One dylib per process: Objective-C class names are process-global."""
    runner = None
    try:
        with patch("spatialrt.ops.metal.ensure_spatialrt_metal_lib", return_value=library):
            while True:
                command, payload = connection.recv()
                if command == "exit":
                    break
                if command == "setup":
                    mode, batch, capsule = payload
                    runner = make_runner(mode, batch, 128, 128, capsule)
                    connection.send({"frame": runner.render().numpy().copy(), "device": runner.device_name})
                elif command == "measure":
                    for _ in range(12):
                        runner.render()
                    samples = []
                    for _ in range(payload):
                        start = time.perf_counter_ns()
                        runner.render()
                        samples.append((time.perf_counter_ns() - start) / 1e6)
                    connection.send(samples)
                elif command == "close":
                    runner.close()
                    runner = None
                    connection.send(None)
    except Exception:
        connection.send({"error": traceback.format_exc()})
    finally:
        if runner is not None:
            runner.close()
        connection.close()


def _request(connection, command: str, payload=None):
    connection.send((command, payload))
    result = connection.recv()
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(result["error"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-library", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 128])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("outputs/metal_buffer_reuse/comparison.json"))
    args = parser.parse_args()
    if not args.baseline_library.is_file():
        parser.error("--baseline-library must point to the saved, unmodified Metal dylib")
    if min(args.batches + [args.rounds, args.iterations]) <= 0:
        parser.error("Batch sizes, rounds, and iterations must be positive")
    current = ensure_spatialrt_metal_lib()
    if current.resolve() == args.baseline_library.resolve():
        parser.error("Baseline and current libraries must differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    capsule = make_room_capsule(args.output.parent / "room.npz")
    report = {
        "platform": platform.platform(), "torch": torch.__version__,
        "baseline_library": str(args.baseline_library), "current_library": str(current),
        "resolution": [128, 128], "rounds": args.rounds, "iterations": args.iterations,
        "timing": "synchronous rendering including Python pose conversion and native output readback",
        "results": [],
    }
    context = multiprocessing.get_context("spawn")
    workers = {}
    try:
        for name, library in (("baseline", args.baseline_library), ("optimized", current)):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, library))
            process.start()
            child.close()
            workers[name] = (parent, process)
        for mode in ("lightfield", "gbuffer", "mujoco"):
            for batch in args.batches:
                frames = {name: _request(conn, "setup", (mode, batch, capsule))
                          for name, (conn, _) in workers.items()}
                np.testing.assert_array_equal(frames["baseline"]["frame"].view(np.uint16),
                                              frames["optimized"]["frame"].view(np.uint16))
                samples = {"baseline": [], "optimized": []}
                for repeat in range(args.rounds):
                    order = list(workers)
                    if repeat % 2:
                        order.reverse()
                    for name in order:
                        samples[name].extend(_request(workers[name][0], "measure", args.iterations))
                before = statistics.median(samples["baseline"])
                after = statistics.median(samples["optimized"])
                row = {
                    "mode": mode, "batch": batch, "bit_exact": True,
                    "baseline_median_ms": before, "optimized_median_ms": after,
                    "baseline_fps": 1000 * batch / before, "optimized_fps": 1000 * batch / after,
                    "speedup": before / after, "samples_ms": samples,
                }
                report["device"] = frames["optimized"]["device"]
                report["results"].append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(f"{mode:10} batch={batch:3}: {before:.3f} -> {after:.3f} ms, "
                      f"{before / after:.2f}x, bit-exact", flush=True)
                for conn, _ in workers.values():
                    _request(conn, "close")
    finally:
        for conn, process in workers.values():
            if process.is_alive():
                conn.send(("exit", None))
            conn.close()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
