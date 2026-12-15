# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded RGB-D control baselines in MuJoCo with an independent ray reference.

These are simple visual controllers, not learned policies or grasping benchmarks.
The controller receives images only; simulator state is used for camera placement
and evaluation. Both renderers see identical visible geometry and camera settings.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from benchmarks.validate_render_quality import BoxRenderer, FOV, box, box_reference, montage, rays


def model_for(boxes):
    geoms = []
    for i, b in enumerate(boxes):
        size = " ".join(str(x / 2) for x in b["size"])
        pos = " ".join(str(x) for x in b["center"])
        geoms.append(f'<geom name="object{i}" type="box" size="{size}" pos="{pos}"/>')
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option timestep=".01" gravity="0 0 0" integrator="implicitfast"/>
      <worldbody>{"".join(geoms)}
      <body name="robot" pos="0 0 .3">
        <joint name="x" type="slide" axis="1 0 0" damping=".1"/>
        <joint name="y" type="slide" axis="0 1 0" damping=".1"/>
        <joint name="yaw" type="hinge" axis="0 0 1" damping=".1"/>
        <geom type="sphere" size=".08" mass="1"/>
      </body></worldbody>
      <actuator><velocity joint="x" kv="20"/><velocity joint="y" kv="20"/>
      <velocity joint="yaw" kv="2"/></actuator></mujoco>""")


def run_episode(task, boxes, initial_yaw, source, out, record=False):
    model = model_for(boxes)
    data = mujoco.MjData(model)
    data.qpos[2] = initial_yaw
    mujoco.mj_forward(model, data)
    sensor = BoxRenderer(boxes, "metal", 96, 64) if source == "metal" else None
    writer = imageio.get_writer(out, fps=10, macro_block_size=None) if record else None
    traces = []
    stopped = False
    collision = False
    missing_frames = 0
    focal = 96 / (2 * math.tan(math.radians(FOV / 2)))
    try:
        for step in range(220):
            x, y, yaw = data.qpos
            eye = np.array([x, y, 0.3])
            target = eye + np.array([math.cos(yaw), math.sin(yaw), 0])
            if sensor:
                image, directions = sensor.render(boxes, eye, target)
            else:
                _, _, _, directions = rays(eye, target, 96, 64)
                image = box_reference(boxes, eye, directions)
            angular, speed = 0.0, 0.4
            observed_depth, bearing = 10.0, 0.0
            if task == "target_approach":
                rgb = image[..., :3]
                mask = (rgb[..., 0] > 0.6) & (rgb[..., 1] < 0.3) & (rgb[..., 2] < 0.3)
                if mask.sum() < 3:
                    speed, angular = 0.0, 0.4
                    missing_frames += 1
                else:
                    cols = np.nonzero(mask)[1]
                    bearing = math.atan((float(cols.mean()) + 0.5 - 48) / focal)
                    observed_depth = float(np.median(image[..., 3][mask]))
                    angular = float(np.clip(-2.5 * bearing, -1.2, 1.2))
                    speed *= max(0.0, math.cos(3 * bearing))
                    stopped = observed_depth <= 0.5 and abs(bearing) < 0.08
            else:
                # A conservative, image-only frontal safety stop.
                observed_depth = float(np.min(image[20:44, 45:51, 3]))
                stopped = observed_depth <= 0.45
            if stopped:
                speed = angular = 0.0
            data.ctrl[:] = (speed * math.cos(yaw), speed * math.sin(yaw), angular)
            traces.append([step, x, y, yaw, observed_depth, bearing, speed, angular])
            if writer:
                reference = box_reference(boxes, eye, directions)
                writer.append_data(
                    montage(image, reference, f"{task}: {source}, step {step}, d={observed_depth:.3f}m")
                )
            for _ in range(10):
                mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or np.max(np.abs(data.qvel)) > 10:
                    raise RuntimeError("Unstable control fixture: state/velocity exceeded validation bounds")
                collision |= data.ncon > 0
            if collision or stopped:
                break
        # Evaluate against geometry and contacts, not the controller's own estimate.
        nearest = boxes[0]
        outside = np.maximum(np.abs(data.qpos[:2] - nearest["center"][:2]) - nearest["size"][:2] / 2, 0)
        clearance = float(np.linalg.norm(outside) - 0.08)
        success = bool(stopped and not collision and 0.15 <= clearance <= 0.6)
        result = {
            "source": source,
            "task": task,
            "success": success,
            "collision": bool(collision),
            "controller_stopped": bool(stopped),
            "steps": len(traces),
            "clearance_m": clearance,
            "final_xy": data.qpos[:2].tolist(),
            "target_missing_frames": missing_frames,
        }
        return result, np.array(traces)
    finally:
        if sensor:
            sensor.close()
        if writer:
            writer.close()


def run(out, episodes, seed):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    report = {
        "seed": seed,
        "episodes_per_task_per_renderer": episodes,
        "controller": "image-only proportional visual servo / frontal depth safety stop",
        "physics": "MuJoCo, 10 ms steps; 10 physics steps per 100 ms control decision",
        "robot_radius_m": 0.08,
        "success_clearance_range_m": [0.15, 0.6],
        "limitations": "Procedural boxes and simple controllers; no learned policy, grasping, or sim-to-real claim.",
        "episodes": [],
        "summary": {},
    }
    for task in ("target_approach", "obstacle_stop"):
        for i in range(episodes):
            distance = float(rng.uniform(2.0, 3.2))
            if task == "target_approach":
                boxes = [box((0.3, 0.3, 0.5), (distance, float(rng.uniform(-0.65, 0.65)), 0.3))]
                yaw = float(rng.uniform(-0.25, 0.25))
            else:
                width = [0.005, 0.01, 0.02, 0.05, 0.15, 0.4][i % 6]
                boxes = [
                    box(
                        (0.15, width, 0.5),
                        (distance, float(rng.uniform(-0.015, 0.015)), 0.3),
                        (0.1, 0.3, 0.9),
                    )
                ]
                yaw = 0.0
            for source in ("reference", "metal"):
                name = f"{task}_{i:02d}_{source}"
                result, trace = run_episode(
                    task, boxes, yaw, source, out / f"{name}.mp4", record=source == "metal" and i < 2
                )
                result.update(
                    {
                        "episode": i,
                        "object_center": boxes[0]["center"].tolist(),
                        "object_size": boxes[0]["size"].tolist(),
                        "initial_yaw": yaw,
                    }
                )
                report["episodes"].append(result)
                np.save(out / f"{name}_trace.npy", trace)
                print(
                    task,
                    i,
                    source,
                    "success",
                    result["success"],
                    "collision",
                    result["collision"],
                    "clearance",
                    round(result["clearance_m"], 3),
                    flush=True,
                )
            (out / "closed_loop.json").write_text(json.dumps(report, indent=2) + "\n")
    for task in ("target_approach", "obstacle_stop"):
        for source in ("reference", "metal"):
            rows = [r for r in report["episodes"] if r["task"] == task and r["source"] == source]
            report["summary"][f"{task}_{source}"] = {
                "episodes": len(rows),
                "successes": sum(r["success"] for r in rows),
                "collisions": sum(r["collision"] for r in rows),
                "mean_clearance_m": float(np.mean([r["clearance_m"] for r in rows])),
            }
        paired = [r for r in report["episodes"] if r["task"] == task]
        report["summary"][f"{task}_paired"] = {
            "success_disagreements": sum(
                paired[j]["success"] != paired[j + 1]["success"] for j in range(0, len(paired), 2)
            ),
            "max_clearance_delta_m": max(
                abs(paired[j]["clearance_m"] - paired[j + 1]["clearance_m"]) for j in range(0, len(paired), 2)
            ),
        }
    (out / "closed_loop.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/render_quality/tasks"))
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261215)
    args = p.parse_args()
    run(args.out, args.episodes, args.seed)
