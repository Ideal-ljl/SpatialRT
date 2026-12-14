#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controlled Closed-Loop Simulated RGB-D Visuomotor Reaching (Online DAgger) Visual DR Ablation.

Trains a scratch Spatial-Soft-Argmax CNN visuomotor policy (`obs_rgbd [N, 4, 64, 64]` + proprioception `[N, 3]`
-> 3D end-effector delta command `[N, 3]`) via online DAgger expert-velocity supervision across `N=256`
parallel kinematic tabletop worlds with asynchronous `sensor.reset(done_env_ids)`.
Note: Evaluates simulated closed-loop visuomotor reaching (not contact-rich physical grasping or physical hardware transfer).

Compares 4 training regimes across 3 independent random seeds:
  1. `no_dr`             : Baseline (`visual_dr=None`)
  2. `photo_2d_only`     : 2D Photometric / Blur / Shot-Read Noise DR only
  3. `geom_mat_3d_only`  : SpatialRT 3D Camera Extrinsics/Intrinsics + Link/Object + Procedural Tabletop DR
  4. `full_spatialrt_dr` : Full SpatialRT 3D DR + Photometric DR + Stereo Depth Noise & Edge/Patch Dropout

Evaluates autonomous closed-loop policies (`256` episodes/seed = `768` episodes/cell) on 5 suites:
  - `in_domain`          : Canonical oak table, red target cube, blue distractor cylinder, clean RGB-D
  - `ood_appearance`     : Adversarial color swap (red distractor cylinder, non-red target cube, unseen table)
  - `ood_camera_geom`    : Unseen camera mount offset (+/-3.5cm, +/-3.5deg) & lens FOV (+/-6deg) / cx,cy shift
  - `ood_sensor_rgbd`    : Harsh lighting + blur + heavy stereo depth edge dropout (80%) & speckle holes (5%)
  - `ood_full_sim2real`  : All OOD appearance, tabletop, camera geometry, lighting, and depth shifts combined
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spatialrt import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    VisualDRCfg,
    build_demo_arena_capsule,
)

TABLE_Z = 0.72
CUBE_HALF = 0.055
SUCCESS_THRESH_M = 0.030
EPISODE_LEN = 24
MAX_STEP_M = 0.048


def build_manip_registry() -> DynamicMeshRegistry:
    """Builds an 11-link tabletop manipulation rig with distinct target cube vs tall distractor cylinder."""
    reg = DynamicMeshRegistry()
    reg.add_procedural_tabletop(size_xy_m=(0.95, 1.10), thickness_m=0.045, z_top_m=TABLE_Z, name="work_tabletop")
    for leg_name in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
        reg.add_cylinder_link(0.030, TABLE_Z - 0.04, segs=12, color_rgb=(0.22, 0.24, 0.27), roughness=0.45, name=leg_name)
    reg.add_cylinder_link(0.055, 0.14, segs=18, color_rgb=(0.30, 0.32, 0.36), roughness=0.42, name="arm_base")
    reg.add_cylinder_link(0.036, 0.26, segs=18, color_rgb=(0.82, 0.84, 0.88), roughness=0.32, name="arm_upper")
    reg.add_cylinder_link(0.032, 0.24, segs=18, color_rgb=(0.80, 0.82, 0.86), roughness=0.34, name="arm_forearm")
    reg.add_box_link((0.065, 0.09, 0.045), color_rgb=(0.24, 0.26, 0.30), roughness=0.40, name="ee_palm")
    reg.add_box_link((0.12, 0.12, 0.12), color_rgb=(0.92, 0.14, 0.10), roughness=0.35, name="target_cube")
    reg.add_cylinder_link(0.042, 0.25, segs=18, color_rgb=(0.12, 0.58, 0.92), roughness=0.34, name="distractor_cylinder")
    assert reg.num_links == 11
    return reg


def quat_from_two_vectors(v_from: torch.Tensor, v_to: torch.Tensor) -> torch.Tensor:
    """Computes `[N, 4]` `(w, x, y, z)` rotation aligning unit `v_from` to `v_to`."""
    u = F.normalize(v_from, dim=-1)
    v = F.normalize(v_to, dim=-1)
    dot = (u * v).sum(dim=-1, keepdim=True)
    cross = torch.linalg.cross(u, v, dim=-1)
    q = torch.cat([1.0 + dot, cross], dim=-1)
    # Fallback if nearly opposite
    anti = dot.squeeze(-1) < -0.999
    if bool(anti.any()):
        q[anti] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=q.dtype, device=q.device)
    return F.normalize(q, dim=-1)


class TabletopReachingEnv:
    """Batched GPU 11-link tabletop reaching environment powered by SpatialRT `SplitSpaceSensor`."""

    def __init__(
        self,
        cap_path: Path,
        num_envs: int,
        dr_cfg: VisualDRCfg | None,
        device: torch.device,
        res: int = 64,
        seed: int = 100,
    ) -> None:
        self.num_envs = int(num_envs)
        self.dev = device
        self.reg = build_manip_registry()
        self.cam_cfg = SplitSpaceCameraCfg(
            capsule_path=cap_path,
            width=res,
            height=res,
            fov_deg=60.0,
            offset_pos=(0.0, 0.0, 0.0),
            contact_shadow=True,
            visual_dr=dr_cfg,
        )
        self.sensor = SplitSpaceSensor(self.cam_cfg, num_envs=self.num_envs, device=self.dev, dynamic_meshes=self.reg)

        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

        self.cam_pos = torch.tensor([[-0.12, -0.06, TABLE_Z + 0.48]], dtype=torch.float32, device=self.dev).expand(
            self.num_envs, 3
        ).contiguous()
        self.cam_quat = torch.tensor([[0.932, -0.020, 0.356, 0.062]], dtype=torch.float32, device=self.dev).expand(
            self.num_envs, 4
        ).contiguous()

        self.base_anchor = torch.tensor([0.12, -0.28, TABLE_Z + 0.07], dtype=torch.float32, device=self.dev)
        self.ee_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.target_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.distractor_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.cube_yaw_q = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev)
        self.step_count = torch.zeros((self.num_envs,), dtype=torch.long, device=self.dev)
        self.hold_count = torch.zeros((self.num_envs,), dtype=torch.long, device=self.dev)

        self.links = torch.zeros((self.num_envs, 11, 7), dtype=torch.float32, device=self.dev)
        self.links[:, :, 3] = 1.0
        self.links[:, 0, :3] = torch.tensor([0.36, 0.0, 0.0], device=self.dev)
        leg_z = 0.5 * (TABLE_Z - 0.04)
        self.links[:, 1, :3] = torch.tensor([-0.10, -0.54, leg_z], device=self.dev)
        self.links[:, 2, :3] = torch.tensor([-0.10,  0.54, leg_z], device=self.dev)
        self.links[:, 3, :3] = torch.tensor([ 0.82, -0.54, leg_z], device=self.dev)
        self.links[:, 4, :3] = torch.tensor([ 0.82,  0.54, leg_z], device=self.dev)
        self.links[:, 5, :3] = self.base_anchor

        self._z_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)
        self.adversarial_color_swap: bool = False
        self.reset_envs(None)

    def _u(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32, device=self.dev).uniform_(lo, hi, generator=self.gen)

    def reset_envs(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            idx = slice(None)
            m = self.num_envs
        else:
            if env_ids.numel() == 0:
                return
            idx = env_ids
            m = int(env_ids.numel())

        # Sample target cube on tabletop workspace
        tx = self._u((m,), 0.22, 0.54)
        ty = self._u((m,), -0.24, 0.24)
        tz = torch.full((m,), TABLE_Z + CUBE_HALF, dtype=torch.float32, device=self.dev)
        t_pos = torch.stack([tx, ty, tz], dim=-1)

        # Sample distractor cylinder kept >= 14 cm away from target cube
        dx = self._u((m,), 0.20, 0.56)
        dy = self._u((m,), -0.27, 0.27)
        too_close = ((dx - tx).square() + (dy - ty).square()) < (0.15 * 0.15)
        dy = torch.where(too_close, torch.where(ty >= 0.0, ty - 0.18, ty + 0.18).clamp(-0.28, 0.28), dy)
        d_pos = torch.stack([dx, dy, torch.full((m,), TABLE_Z + 0.115, device=self.dev)], dim=-1)

        # Sample initial end-effector pose above tabletop
        ex = self._u((m,), 0.16, 0.46)
        ey = self._u((m,), -0.20, 0.20)
        ez = self._u((m,), TABLE_Z + 0.20, TABLE_Z + 0.34)
        yaw = self._u((m,), -0.6, 0.6)
        cq = torch.stack([
            torch.cos(0.5 * yaw),
            torch.zeros_like(yaw),
            torch.zeros_like(yaw),
            torch.sin(0.5 * yaw),
        ], dim=-1)

        self.target_pos[idx] = t_pos
        self.distractor_pos[idx] = d_pos
        self.ee_pos[idx] = torch.stack([ex, ey, ez], dim=-1)
        self.cube_yaw_q[idx] = cq
        self.step_count[idx] = 0
        self.hold_count[idx] = 0

        self.sensor.reset(env_ids=env_ids)

        # Optional OOD adversarial appearance swap: force distractor cylinder bright RED and target cube Blue/Green/Gold
        if self.adversarial_color_swap and self.sensor.visual_dr is not None and self.sensor.visual_dr.link_mat_dr is not None:
            pal = torch.tensor(
                [[0.14, 0.62, 0.92], [0.16, 0.82, 0.36], [0.92, 0.78, 0.14], [0.68, 0.24, 0.90]],
                dtype=torch.float32,
                device=self.dev,
            )
            picks = torch.randint(0, 4, (m,), generator=self.gen, device=self.dev)
            cube_rgb = pal[picks]
            self.sensor.visual_dr.link_mat_dr[idx, 9, :3] = cube_rgb
            self.sensor.visual_dr.link_mat_dr[idx, 9, 3] = 0.35
            self.sensor.visual_dr.link_mat_dr[idx, 10, :3] = torch.tensor([0.92, 0.18, 0.14], device=self.dev)
            self.sensor.visual_dr.link_mat_dr[idx, 10, 3] = 0.34

    def _update_kinematics(self) -> None:
        # Simple 2-segment analytical arm chain from `base_anchor` -> `elbow` -> `wrist (ee_pos + 5cm)`
        wrist = self.ee_pos + torch.tensor([0.0, 0.0, 0.045], device=self.dev)
        mid = 0.5 * (self.base_anchor.unsqueeze(0) + wrist)
        elbow = mid + torch.tensor([0.0, 0.0, 0.13], device=self.dev)

        seg1 = elbow - self.base_anchor.unsqueeze(0)
        seg2 = wrist - elbow
        z_rep = self._z_axis.expand(self.num_envs, 3)

        self.links[:, 6, :3] = 0.5 * (self.base_anchor.unsqueeze(0) + elbow)
        self.links[:, 6, 3:7] = quat_from_two_vectors(z_rep, seg1)
        self.links[:, 7, :3] = 0.5 * (elbow + wrist)
        self.links[:, 7, 3:7] = quat_from_two_vectors(z_rep, seg2)
        self.links[:, 8, :3] = wrist
        self.links[:, 9, :3] = self.target_pos
        self.links[:, 9, 3:7] = self.cube_yaw_q
        self.links[:, 10, :3] = self.distractor_pos

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._update_kinematics()
        obs_rgbd = self.sensor.render_from_isaac_states(
            self.cam_pos, self.cam_quat, dynamic_link_states_w=self.links
        )
        # Convert [N, H, W, 4] FP16 -> [N, 4, H, W] FP32 normalized observation
        rgb = obs_rgbd[..., :3].float()
        depth_norm = (obs_rgbd[..., 3:4].float().clamp(0.0, 3.0)) * (1.0 / 3.0)
        img = torch.cat([rgb, depth_norm], dim=-1).permute(0, 3, 1, 2).contiguous()
        proprio = self.ee_pos - self.base_anchor.unsqueeze(0)
        return img, proprio

    def expert_action(self) -> torch.Tensor:
        """Privileged oracle velocity toward target hover-grasp point `(tx, ty, tz + 0.015)`."""
        goal = self.target_pos + torch.tensor([0.0, 0.0, 0.015], device=self.dev)
        delta = goal - self.ee_pos
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
        step = torch.minimum(dist, torch.full_like(dist, MAX_STEP_M))
        return (delta / dist) * (step / MAX_STEP_M)

    def step(self, action_norm: torch.Tensor, auto_reset: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        act = action_norm.clamp(-1.0, 1.0) * MAX_STEP_M
        nxt = self.ee_pos + act
        nxt[:, 0] = nxt[:, 0].clamp(0.12, 0.62)
        nxt[:, 1] = nxt[:, 1].clamp(-0.32, 0.32)
        nxt[:, 2] = nxt[:, 2].clamp(TABLE_Z + 0.055, TABLE_Z + 0.40)
        self.ee_pos = nxt
        self.step_count += 1

        goal = self.target_pos + torch.tensor([0.0, 0.0, 0.015], device=self.dev)
        err = torch.linalg.norm(self.ee_pos - goal, dim=-1)
        within = err < SUCCESS_THRESH_M
        self.hold_count = torch.where(within, self.hold_count + 1, torch.zeros_like(self.hold_count))

        succeeded = self.hold_count >= 2
        timed_out = self.step_count >= EPISODE_LEN
        done = succeeded | timed_out
        if auto_reset and bool(done.any()):
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)
        return err, succeeded


class SpatialSoftArgmax2d(nn.Module):
    """Differentiable 2D spatial soft-argmax with learnable inverse-temperature sharpening."""

    def __init__(self, height: int, width: int, init_alpha: float = 12.0) -> None:
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, -1))
        self.register_buffer("grid_y", gy.reshape(1, 1, -1))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(init_alpha), dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        b, c, h, w = logits.shape
        alpha = self.log_alpha.exp().clamp(1.0, 80.0)
        prob = F.softmax(logits.reshape(b, c, h * w) * alpha, dim=-1)
        ex = (prob * self.grid_x).sum(dim=-1)
        ey = (prob * self.grid_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class PixelE2EVisuomotorPolicy(nn.Module):
    """Scratch CoordConv CNN + SpatialSoftArgmax + Proprioception MLP visuomotor policy (~118K params)."""

    def __init__(self, in_ch: int = 4, res: int = 64) -> None:
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, res)
        xs = torch.linspace(-1.0, 1.0, res)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_uv", torch.stack([gx, gy], dim=0).unsqueeze(0))

        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch + 2, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )
        # Unnormalized raw spatial attention logits for sharp SpatialSoftArgmax keypoint localization
        self.keypoint_logits = nn.Conv2d(64, 32, kernel_size=1)
        self.pool_grid = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(64, 16, kernel_size=1),
            nn.SiLU(),
        )
        self.ssa = SpatialSoftArgmax2d(16, 16, init_alpha=14.0)
        self.head = nn.Sequential(
            nn.Linear(64 + 16 * 16 + 3, 192),
            nn.SiLU(),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 3),
            nn.Tanh(),
        )

    def forward(self, img: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        b = img.shape[0]
        x_in = torch.cat([img, self.coord_uv.expand(b, -1, -1, -1)], dim=1)
        feat = self.backbone(x_in)
        kp = self.ssa(self.keypoint_logits(feat))
        grid_f = self.pool_grid(feat).reshape(b, -1)
        x = torch.cat([kp, grid_f, proprio], dim=-1)
        return self.head(x)


def make_training_dr_cfg(regime: str, seed: int) -> VisualDRCfg | None:
    if regime == "no_dr":
        return None
    if regime == "photo_2d_only":
        return VisualDRCfg(
            enabled=True,
            seed=seed,
            enable_photometric_dr=True,
            blur_range=(0.0, 0.35),
        )
    if regime == "geom_mat_3d_only":
        return VisualDRCfg(
            enabled=True,
            seed=seed,
            extrinsics_pos_jitter_m=(0.025, 0.025, 0.025),
            extrinsics_rpy_jitter_deg=(2.5, 2.5, 2.5),
            fov_jitter_deg=4.5,
            principal_point_jitter_px=(2.0, 2.0),
            enable_link_material_dr=True,
            link_tint_range=(0.78, 1.22),
            full_color_link_names=("target_cube", "distractor_cylinder"),
            link_roughness_jitter=0.18,
            key_light_dir_jitter_deg=20.0,
            key_light_exposure_range=(0.88, 1.14),
            enable_tabletop_dr=True,
        )
    if regime == "full_spatialrt_dr":
        cfg = VisualDRCfg.tabletop_manipulation_preset(
            seed=seed,
            full_color_link_names=("target_cube", "distractor_cylinder"),
            include_depth_dr=True,
        )
        cfg.extrinsics_pos_jitter_m = (0.025, 0.025, 0.025)
        cfg.extrinsics_rpy_jitter_deg = (2.5, 2.5, 2.5)
        cfg.fov_jitter_deg = 4.5
        cfg.depth_edge_dropout_prob = 0.65
        cfg.depth_patch_dropout_prob = 0.03
        return cfg
    raise ValueError(f"Unknown regime {regime}")


def make_eval_suite(suite: str, seed: int) -> tuple[VisualDRCfg | None, bool]:
    if suite == "in_domain":
        return None, False
    if suite == "ood_appearance":
        cfg = VisualDRCfg(
            enabled=True,
            seed=seed,
            enable_link_material_dr=True,
            link_tint_range=(0.72, 1.28),
            full_color_link_names=("target_cube", "distractor_cylinder"),
            key_light_dir_jitter_deg=24.0,
            enable_tabletop_dr=True,
            tabletop_styles=(2, 3),  # Checkerboard & Terrazzo unseen by No-DR / Photo-Only
            tabletop_color_range=(0.18, 0.78),
            tabletop_contrast_range=(0.65, 1.25),
        )
        return cfg, True  # Adversarial red distractor + non-red target cube!
    if suite == "ood_camera_geom":
        cfg = VisualDRCfg(
            enabled=True,
            seed=seed,
            extrinsics_pos_jitter_m=(0.035, 0.035, 0.035),
            extrinsics_rpy_jitter_deg=(3.5, 3.5, 3.5),
            fov_jitter_deg=6.0,
            principal_point_jitter_px=(3.0, 3.0),
        )
        return cfg, False
    if suite == "ood_sensor_rgbd":
        cfg = VisualDRCfg(
            enabled=True,
            seed=seed,
            enable_photometric_dr=True,
            exposure_gain_range=(0.68, 1.32),
            white_balance_jitter=0.18,
            saturation_range=(0.65, 1.35),
            hue_jitter_deg=16.0,
            blur_range=(0.20, 0.55),
            vignette_range=(0.10, 0.30),
            rgb_shot_noise_std=0.025,
            rgb_read_noise_std=0.014,
            enable_depth_dr=True,
            depth_randomize_strength=False,
            depth_noise_base_m=0.004,
            depth_noise_quad_m=0.006,
            depth_edge_grad_thresh=0.05,
            depth_edge_dropout_prob=0.80,
            depth_patch_dropout_prob=0.05,
            depth_quant_step_m=0.002,
        )
        return cfg, False
    if suite == "ood_full_sim2real":
        cfg = VisualDRCfg(
            enabled=True,
            seed=seed,
            extrinsics_pos_jitter_m=(0.032, 0.032, 0.032),
            extrinsics_rpy_jitter_deg=(3.2, 3.2, 3.2),
            fov_jitter_deg=5.5,
            principal_point_jitter_px=(2.5, 2.5),
            enable_link_material_dr=True,
            link_tint_range=(0.72, 1.28),
            full_color_link_names=("target_cube", "distractor_cylinder"),
            key_light_dir_jitter_deg=24.0,
            enable_tabletop_dr=True,
            tabletop_styles=(1, 2, 3),
            tabletop_color_range=(0.18, 0.80),
            tabletop_contrast_range=(0.60, 1.25),
            enable_photometric_dr=True,
            exposure_gain_range=(0.70, 1.30),
            white_balance_jitter=0.16,
            hue_jitter_deg=15.0,
            blur_range=(0.15, 0.50),
            vignette_range=(0.08, 0.28),
            rgb_shot_noise_std=0.022,
            rgb_read_noise_std=0.012,
            enable_depth_dr=True,
            depth_randomize_strength=False,
            depth_noise_base_m=0.004,
            depth_noise_quad_m=0.0055,
            depth_edge_grad_thresh=0.05,
            depth_edge_dropout_prob=0.78,
            depth_patch_dropout_prob=0.045,
            depth_quant_step_m=0.002,
        )
        return cfg, True
    raise ValueError(f"Unknown eval suite {suite}")


@torch.no_grad()
def evaluate_policy(
    policy: nn.Module,
    cap_path: Path,
    suite: str,
    device: torch.device,
    num_episodes: int = 256,
    eval_seed: int = 7777,
) -> dict[str, float]:
    policy.eval()
    dr_cfg, adv_swap = make_eval_suite(suite, seed=eval_seed)
    env = TabletopReachingEnv(cap_path, num_envs=num_episodes, dr_cfg=dr_cfg, device=device, res=64, seed=eval_seed)
    env.adversarial_color_swap = adv_swap
    env.reset_envs(None)

    ever_succeeded = torch.zeros((num_episodes,), dtype=torch.bool, device=device)
    last5_ok = torch.ones((num_episodes,), dtype=torch.bool, device=device)
    final_err = torch.zeros((num_episodes,), dtype=torch.float32, device=device)

    for step_i in range(EPISODE_LEN):
        img, proprio = env.get_obs()
        pred_act = policy(img, proprio)
        err, succ = env.step(pred_act, auto_reset=False)
        ever_succeeded |= succ
        if step_i >= EPISODE_LEN - 5:
            last5_ok &= (err < SUCCESS_THRESH_M)
        final_err = err

    final_ok = final_err < SUCCESS_THRESH_M
    return {
        "success_rate_pct": round(float(ever_succeeded.float().mean().item()) * 100.0, 2),
        "final_step_success_pct": round(float(final_ok.float().mean().item()) * 100.0, 2),
        "last5_hold_success_pct": round(float(last5_ok.float().mean().item()) * 100.0, 2),
        "mean_final_err_cm": round(float(final_err.mean().item()) * 100.0, 2),
    }


def train_and_eval_single_run(
    cap_path: Path,
    regime: str,
    seed: int,
    train_steps: int,
    num_envs: int,
    device: torch.device,
    save_ckpt_dir: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dr_cfg = make_training_dr_cfg(regime, seed=1000 + seed)
    env = TabletopReachingEnv(cap_path, num_envs=num_envs, dr_cfg=dr_cfg, device=device, res=64, seed=2000 + seed)
    policy = PixelE2EVisuomotorPolicy(in_ch=4).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps * 3, eta_min=1.5e-4)

    # GPU ring replay buffer (4,096 transitions) to decorrelate consecutive online DAgger rollout frames
    buf_cap = 4096
    buf_img = torch.empty((buf_cap, 4, 64, 64), dtype=torch.float32, device=device)
    buf_prop = torch.empty((buf_cap, 3), dtype=torch.float32, device=device)
    buf_act = torch.empty((buf_cap, 3), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    curve: list[dict] = []
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for step in range(1, train_steps + 1):
        img, proprio = env.get_obs()
        target_act = env.expert_action()

        end_p = buf_ptr + num_envs
        if end_p <= buf_cap:
            buf_img[buf_ptr:end_p].copy_(img)
            buf_prop[buf_ptr:end_p].copy_(proprio)
            buf_act[buf_ptr:end_p].copy_(target_act)
        else:
            k1 = buf_cap - buf_ptr
            buf_img[buf_ptr:].copy_(img[:k1])
            buf_prop[buf_ptr:].copy_(proprio[:k1])
            buf_act[buf_ptr:].copy_(target_act[:k1])
            buf_img[: end_p - buf_cap].copy_(img[k1:])
            buf_prop[: end_p - buf_cap].copy_(proprio[k1:])
            buf_act[: end_p - buf_cap].copy_(target_act[k1:])
        buf_ptr = end_p % buf_cap
        buf_len = min(buf_cap, buf_len + num_envs)

        policy.train()
        last_loss = 0.0
        n_upd = 3 if buf_len >= 512 else 1
        for _ in range(n_upd):
            if buf_len >= 512:
                b_idx = torch.randint(0, buf_len, (512,), device=device)
                b_im, b_pr, b_ta = buf_img[b_idx], buf_prop[b_idx], buf_act[b_idx]
            else:
                b_im, b_pr, b_ta = img, proprio, target_act
            pred_b = policy(b_im, b_pr)
            loss = F.mse_loss(pred_b, b_ta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.5)
            opt.step()
            sched.step()
            last_loss = float(loss.detach().item())

        with torch.no_grad():
            policy.eval()
            pred_act = policy(img, proprio)
        beta = max(0.0, 0.40 * (1.0 - step / max(1.0, 0.30 * train_steps)))
        exec_act = beta * target_act + (1.0 - beta) * pred_act
        err, _ = env.step(exec_act, auto_reset=True)

        if step == 1 or step % max(1, train_steps // 8) == 0 or step == train_steps:
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            curve.append({
                "step": step,
                "env_steps": step * num_envs,
                "wall_s": round(elapsed, 3),
                "loss": round(last_loss, 5),
                "online_err_cm": round(float(err.mean().item()) * 100.0, 2),
            })

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t0
    train_sps = (train_steps * num_envs) / train_wall_s

    if save_ckpt_dir is not None and seed == 0:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(policy.state_dict(), save_ckpt_dir / f"policy_{regime}_seed0.pt")

    suites = ("in_domain", "ood_appearance", "ood_camera_geom", "ood_sensor_rgbd", "ood_full_sim2real")
    eval_metrics = {
        s: evaluate_policy(policy, cap_path, s, device=device, num_episodes=256, eval_seed=9000 + seed * 17)
        for s in suites
    }
    return {
        "regime": regime,
        "seed": seed,
        "train_steps": train_steps,
        "num_envs": num_envs,
        "train_wall_s": round(train_wall_s, 3),
        "train_env_steps_per_sec": round(train_sps, 1),
        "curve": curve,
        "eval": eval_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Pixel-E2E Visual DR Sim-to-Real Ablation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--train-steps", type=int, default=360)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    dev = torch.device(args.device)
    cap_path = Path(tempfile.gettempdir()) / "spatialrt_vdr_ablation_arena.npz"
    if not cap_path.exists():
        build_demo_arena_capsule(cap_path, device=dev, face_res=160)

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    regimes = ("no_dr", "photo_2d_only", "geom_mat_3d_only", "full_spatialrt_dr")
    suites = ("in_domain", "ood_appearance", "ood_camera_geom", "ood_sensor_rgbd", "ood_full_sim2real")

    runs: list[dict] = []
    for reg_name in regimes:
        for sd in args.seeds:
            print(f"[PixelE2E-Ablation] Training regime={reg_name} seed={sd} ...", flush=True)
            res = train_and_eval_single_run(
                cap_path=cap_path,
                regime=reg_name,
                seed=sd,
                train_steps=args.train_steps,
                num_envs=args.num_envs,
                device=dev,
                save_ckpt_dir=ckpt_dir,
            )
            ev = res["eval"]
            print(
                f"  -> done in {res['train_wall_s']:.2f}s ({res['train_env_steps_per_sec']:,.0f} env-steps/s) | "
                + " | ".join(f"{s}: {ev[s]['success_rate_pct']:.1f}%" for s in suites),
                flush=True,
            )
            runs.append(res)

    # Aggregate mean +/- std across seeds
    summary: dict[str, dict] = {}
    for reg_name in regimes:
        sub = [r for r in runs if r["regime"] == reg_name]
        sps_vals = [r["train_env_steps_per_sec"] for r in sub]
        wall_vals = [r["train_wall_s"] for r in sub]
        suite_agg: dict[str, dict] = {}
        for s in suites:
            sr = [r["eval"][s]["success_rate_pct"] for r in sub]
            fr = [r["eval"][s]["final_step_success_pct"] for r in sub]
            l5 = [r["eval"][s]["last5_hold_success_pct"] for r in sub]
            er = [r["eval"][s]["mean_final_err_cm"] for r in sub]
            suite_agg[s] = {
                "success_mean_pct": round(float(np.mean(sr)), 2),
                "success_std_pct": round(float(np.std(sr)), 2),
                "final_step_mean_pct": round(float(np.mean(fr)), 2),
                "final_step_std_pct": round(float(np.std(fr)), 2),
                "last5_hold_mean_pct": round(float(np.mean(l5)), 2),
                "last5_hold_std_pct": round(float(np.std(l5)), 2),
                "err_mean_cm": round(float(np.mean(er)), 2),
                "err_std_cm": round(float(np.std(er)), 2),
            }
        summary[reg_name] = {
            "num_seeds": len(sub),
            "train_sps_mean": round(float(np.mean(sps_vals)), 1),
            "train_wall_s_mean": round(float(np.mean(wall_vals)), 2),
            "suites": suite_agg,
        }

    payload = {
        "gpu": torch.cuda.get_device_name(dev),
        "num_envs": args.num_envs,
        "train_steps": args.train_steps,
        "seeds": args.seeds,
        "summary": summary,
        "runs": runs,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[PixelE2E-Ablation] Saved complete receipt -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
