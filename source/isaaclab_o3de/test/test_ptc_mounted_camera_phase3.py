# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Mounted-camera phase 3: dual torso+head RGB on G1, no cross-write.

Kitless tests never open a Native Host. The real-Host path is gated by
``ISAACLAB_MOUNTED_CAMERA_PHASE3_REAL_HOST`` and must run in a fresh process
(no Close+Create in the same process).

Phase 3 does **not** reuse Cartpole multi-camera isolation (PTC-41) as proof.
It does not open num_envs>1, does not mark PTC-79 done, and does not alter
phase-1 / phase-2 / world side-view defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import torch

from isaaclab.utils import validate
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_tasks.core.cartpole.cartpole_common import CartpoleTiledCameraCfg
from isaaclab_tasks.core.cartpole.cartpole_mounted_pose_follow_cfg import (
    CartpoleMountedPoseFollowCameraCfg,
    MOUNTED_POSE_FOLLOW_DATA_TYPES,
)
from isaaclab_tasks.core.velocity.config.g1.g1_dual_mounted_camera_cfg import (
    DUAL_MOUNTED_FIXTURE_NAME,
    DUAL_MOUNTED_FIXTURE_NOTE,
    G1DualMountedCameraEnvCfg,
    G1HeadMountedRgbCameraCfg,
    G1TorsoMountedRgbCameraCfg,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab.app import add_launcher_args

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TZ = ZoneInfo("Asia/Shanghai")
TASK = "Isaac-Velocity-Flat-G1-DualMountedCamera"
WORLD_SIDE_TASK = "Isaac-Cartpole-Camera-Direct"
PHASE1_TASK = "Isaac-Cartpole-MountedPoseFollow-Camera-Direct"
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
EVIDENCE_ROOT = Path(r"C:\Users\cloud.jin\Workspace\tmp\ptc_mounted_camera_phase3_20261211")
PLANNED_ENV_STEPS = 24
CASE_TIMEOUT_SEC = 2400
WARMUP_BLACK_MEAN_MAX = 1.0


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z Asia/Shanghai")


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_MOUNTED_CAMERA_PHASE3_REAL_HOST", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "run",
    }


def _parse_argv(argv: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


def _image_stats(tensor: torch.Tensor) -> dict:
    arr = tensor.detach().float().cpu()
    flat = arr.reshape(-1)
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(torch.isfinite(flat).all().item()) if flat.numel() else False,
        "min": float(flat.min().item()) if flat.numel() else None,
        "max": float(flat.max().item()) if flat.numel() else None,
        "mean": float(flat.mean().item()) if flat.numel() else None,
        "std": float(flat.std(unbiased=False).item()) if flat.numel() else None,
        "nonzero": int((flat != 0).sum().item()) if flat.numel() else 0,
        "constant": bool((flat == flat[0]).all().item()) if flat.numel() else True,
        "numel": int(flat.numel()),
        "sha256": hashlib.sha256(arr.contiguous().numpy().tobytes()).hexdigest(),
        "data_ptr": int(tensor.untyped_storage().data_ptr()) if tensor.numel() else None,
    }


def _rgb_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().mean().item())


def _save_ppm(path: Path, rgb: torch.Tensor) -> None:
    cpu = rgb.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    rgb3 = cpu[..., :3]
    if rgb3.dtype != torch.uint8:
        rgb3 = (rgb3.clamp(0, 1) * 255.0).to(torch.uint8)
    h, w, _ = rgb3.shape
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + bytes(rgb3.contiguous().numpy().tobytes()))


def test_fixture_cfg_dual_mounted_not_world_sideview_or_phase1():
    torso = G1TorsoMountedRgbCameraCfg()
    head = G1HeadMountedRgbCameraCfg()
    assert torso.update_latest_camera_pose is True
    assert head.update_latest_camera_pose is True
    assert "torso_link" in torso.prim_path and "TorsoCam" in torso.prim_path
    assert "head_link" in head.prim_path and "HeadCam" in head.prim_path
    assert torso.data_types == ["rgb"]
    assert head.data_types == ["rgb"]
    assert isinstance(torso.renderer_cfg, O3DERendererCfg)
    assert isinstance(head.renderer_cfg, O3DERendererCfg)
    assert torso.renderer_cfg == head.renderer_cfg  # configclass copies; equality shares Host
    assert torso.offset.convention == "world"
    assert head.offset.convention == "ros"
    # World side-view and phase-1 defaults untouched.
    side = CartpoleTiledCameraCfg().default
    assert side.prim_path == "{ENV_REGEX_NS}/Camera"
    assert side.update_latest_camera_pose is False
    phase1 = CartpoleMountedPoseFollowCameraCfg()
    assert "pole" in phase1.prim_path
    assert phase1.update_latest_camera_pose is True
    assert set(MOUNTED_POSE_FOLLOW_DATA_TYPES) >= {"rgb", "depth", "semantic_segmentation", "instance_segmentation", "normals"}


def test_gym_register_dual_mounted_distinct():
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    assert TASK in gym.envs.registry
    spec = gym.spec(TASK)
    assert "g1_dual_mounted_camera_cfg:G1DualMountedCameraEnvCfg" in str(spec.kwargs["env_cfg_entry_point"])
    assert WORLD_SIDE_TASK in gym.envs.registry
    assert PHASE1_TASK in gym.envs.registry
    assert gym.spec(WORLD_SIDE_TASK).kwargs["env_cfg_entry_point"] != spec.kwargs["env_cfg_entry_point"]
    assert gym.spec(PHASE1_TASK).kwargs["env_cfg_entry_point"] != spec.kwargs["env_cfg_entry_point"]


def test_resolve_task_config_dual_o3de_rgb():
    args, overrides = _parse_argv(["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp"])
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    assert isinstance(env_cfg, G1DualMountedCameraEnvCfg) or hasattr(env_cfg.scene, "torso_camera")
    torso = env_cfg.scene.torso_camera
    head = env_cfg.scene.head_camera
    assert torso.update_latest_camera_pose is True
    assert head.update_latest_camera_pose is True
    assert torso.data_types == ["rgb"]
    assert head.data_types == ["rgb"]
    assert isinstance(torso.renderer_cfg, O3DERendererCfg)
    assert isinstance(head.renderer_cfg, O3DERendererCfg)
    assert int(env_cfg.scene.num_envs) == 1
    validate(env_cfg)


@pytest.mark.skipif(not _real_host_requested(), reason="set ISAACLAB_MOUNTED_CAMERA_PHASE3_REAL_HOST=1")
def test_real_host_dual_mounted_isolation(tmp_path_factory):
    evidence = EVIDENCE_ROOT
    evidence.mkdir(parents=True, exist_ok=True)
    for sub in ("results", "images", "tensors", "logs"):
        (evidence / sub).mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    env = os.environ.copy()
    env["ISAACLAB_MOUNTED_CAMERA_PHASE3_REAL_HOST"] = "run"
    cmd = [str(PYTHON), str(script), "--real-host", f"--evidence={evidence}"]
    proc = subprocess.run(cmd, cwd=str(script.parent), env=env, timeout=CASE_TIMEOUT_SEC)
    assert proc.returncode == 0, f"real-host failed rc={proc.returncode}"
    host_result = json.loads((evidence / "results" / "host_result.json").read_text(encoding="utf-8"))
    assert host_result.get("ok") is True
    assert host_result.get("failed_session") is False
    assert host_result.get("native_create_count") == 1
    assert host_result.get("request_frame_capture_calls") == 0
    gates = host_result.get("gates", {})
    assert gates.get("rgb_streams_differ") is True
    assert gates.get("each_follows_own_parent") is True
    assert gates.get("mutate_one_does_not_pollute_other") is True


def _body_pose(robot, body_name: str):
    ids = robot.find_bodies(body_name)[0]
    if len(ids) == 0:
        raise RuntimeError(f"body {body_name!r} not found")
    bid = int(ids[0])
    pos = robot.data.body_pos_w[:, bid].detach()
    quat = robot.data.body_quat_w[:, bid].detach()
    return pos, quat


def _run_real_host(evidence: Path) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    log_path = evidence / "logs" / "host.log"
    result: dict = {
        "ok": False,
        "failed_session": True,
        "case": "g1_dual_mounted_phase3",
        "fixture_name": DUAL_MOUNTED_FIXTURE_NAME,
        "fixture_note": DUAL_MOUNTED_FIXTURE_NOTE,
        "pid": os.getpid(),
        "task": TASK,
        "started_at_asia_shanghai": _now(),
        "planned_env_steps": PLANNED_ENV_STEPS,
        "n02_resource_release_gap_open": True,
        "phase3_complete": False,
        "ptc79_complete": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
        "author_self_check_only": True,
        "independent_accept": False,
    }

    def _log(msg: str) -> None:
        line = f"{_now()} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _write() -> None:
        (evidence / "results" / "host_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    try:
        ensure_curated_deps()
        native = load_native()
        if native.is_open():
            raise RuntimeError("Host already open; this case must run in a fresh process")

        default_cfg = O3DERendererCfg()
        result["product_headless_default"] = bool(default_cfg.headless)
        result["product_frame_transport_default"] = str(default_cfg.frame_transport)
        if default_cfg.headless is not False:
            raise RuntimeError(f"product headless default is {default_cfg.headless!r}; expected False")
        if default_cfg.frame_transport != "dx12_gpu_copy":
            raise RuntimeError(
                f"product frame_transport default is {default_cfg.frame_transport!r}; expected dx12_gpu_copy"
            )

        args, overrides = _parse_argv(["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp"])
        env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
        env_cfg.scene.num_envs = 1
        env_cfg.seed = 42
        if torch.cuda.is_available():
            env_cfg.sim.device = "cuda:0"
        else:
            env_cfg.sim.device = "cpu"

        torso_cfg = env_cfg.scene.torso_camera
        head_cfg = env_cfg.scene.head_camera
        for name, cam_cfg in (("torso", torso_cfg), ("head", head_cfg)):
            if not isinstance(cam_cfg.renderer_cfg, O3DERendererCfg):
                raise RuntimeError(f"{name} renderer_cfg not O3DERendererCfg: {type(cam_cfg.renderer_cfg)}")
            if cam_cfg.update_latest_camera_pose is not True:
                raise RuntimeError(f"{name} update_latest_camera_pose must be True")
            if cam_cfg.data_types != ["rgb"]:
                raise RuntimeError(f"{name} expected rgb only, got {cam_cfg.data_types}")
        if "torso_link" not in torso_cfg.prim_path:
            raise RuntimeError(f"torso prim_path unexpected: {torso_cfg.prim_path!r}")
        if "head_link" not in head_cfg.prim_path:
            raise RuntimeError(f"head prim_path unexpected: {head_cfg.prim_path!r}")
        validate(env_cfg)
        result["camera_cfgs"] = {
            "torso": {
                "prim_path": torso_cfg.prim_path,
                "parent_link": "torso_link",
                "update_latest_camera_pose": True,
                "offset_pos": list(torso_cfg.offset.pos),
                "offset_rot": list(torso_cfg.offset.rot),
                "offset_convention": torso_cfg.offset.convention,
                "data_types": list(torso_cfg.data_types),
                "renderer_cfg_type": type(torso_cfg.renderer_cfg).__name__,
                "frame_transport": str(torso_cfg.renderer_cfg.frame_transport),
                "width": int(torso_cfg.width),
                "height": int(torso_cfg.height),
            },
            "head": {
                "prim_path": head_cfg.prim_path,
                "parent_link": "head_link",
                "update_latest_camera_pose": True,
                "offset_pos": list(head_cfg.offset.pos),
                "offset_rot": list(head_cfg.offset.rot),
                "offset_convention": head_cfg.offset.convention,
                "data_types": list(head_cfg.data_types),
                "renderer_cfg_type": type(head_cfg.renderer_cfg).__name__,
                "frame_transport": str(head_cfg.renderer_cfg.frame_transport),
                "width": int(head_cfg.width),
                "height": int(head_cfg.height),
            },
        }

        snapshots: dict[str, dict] = {}
        env = None
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            torso_cam = unwrapped.scene["torso_camera"]
            head_cam = unwrapped.scene["head_camera"]
            robot = unwrapped.scene["robot"]
            torso_renderer = torso_cam._renderer
            head_renderer = head_cam._renderer
            if not isinstance(torso_renderer, O3DERenderer):
                raise RuntimeError(f"torso renderer is {type(torso_renderer)}, not O3DERenderer")
            if not isinstance(head_renderer, O3DERenderer):
                raise RuntimeError(f"head renderer is {type(head_renderer)}, not O3DERenderer")
            result["renderers_are_same_object"] = torso_renderer is head_renderer
            result["num_envs"] = int(unwrapped.num_envs)
            result["sim_device"] = str(unwrapped.sim.device)

            ctx = getattr(torso_renderer, "_context", None)
            if ctx is not None and hasattr(ctx, "native_create_count"):
                result["native_create_count"] = int(ctx.native_create_count)
            else:
                result["native_create_count"] = "KEY_ABSENT"

            def _rfc(r):
                if hasattr(r, "_request_frame_capture_calls"):
                    return int(r._request_frame_capture_calls)
                return "KEY_ABSENT"

            result["request_frame_capture_calls_torso"] = _rfc(torso_renderer)
            result["request_frame_capture_calls_head"] = _rfc(head_renderer)
            # Product ledger key used by gates: max / shared.
            rfc_vals = [v for v in (result["request_frame_capture_calls_torso"], result["request_frame_capture_calls_head"]) if v != "KEY_ABSENT"]
            result["request_frame_capture_calls"] = max(rfc_vals) if rfc_vals else "KEY_ABSENT"

            def _view_ids(renderer, cam):
                rd = getattr(cam, "_render_data", None)
                if rd is None:
                    objs = getattr(renderer, "_render_data_objects", None) or []
                    rd = objs[0] if objs else None
                if rd is None:
                    return None, None
                isolation = getattr(rd, "isolation", None) or {}
                return list(getattr(rd, "view_ids", []) or []), isolation


            def _capture(tag: str) -> dict:
                # Official path: sensor.data.output after task loop update_camera/read_output.
                torso_rgb = torso_cam.data.output["rgb"].torch
                head_rgb = head_cam.data.output["rgb"].torch
                torso_pos = torso_cam.data.pos_w.torch.detach().cpu()
                head_pos = head_cam.data.pos_w.torch.detach().cpu()
                torso_quat = torso_cam.data.quat_w_world.torch.detach().cpu()
                head_quat = head_cam.data.quat_w_world.torch.detach().cpu()
                parent_torso_pos, parent_torso_quat = _body_pose(robot, "torso_link")
                parent_head_pos, parent_head_quat = _body_pose(robot, "head_link")
                t_views, t_iso = _view_ids(torso_renderer, torso_cam)
                h_views, h_iso = _view_ids(head_renderer, head_cam)
                record = {
                    "tag": tag,
                    "torso": {
                        "rgb_stats": _image_stats(torso_rgb),
                        "pos_w": torso_pos.tolist(),
                        "quat_w_world": torso_quat.tolist(),
                        "parent_body": "torso_link",
                        "parent_pos_w": parent_torso_pos.detach().cpu().tolist(),
                        "parent_quat_w": parent_torso_quat.detach().cpu().tolist(),
                        "view_ids": t_views,
                        "isolation": t_iso,
                        "prim_path": str(torso_cam.cfg.prim_path),
                    },
                    "head": {
                        "rgb_stats": _image_stats(head_rgb),
                        "pos_w": head_pos.tolist(),
                        "quat_w_world": head_quat.tolist(),
                        "parent_body": "head_link",
                        "parent_pos_w": parent_head_pos.detach().cpu().tolist(),
                        "parent_quat_w": parent_head_quat.detach().cpu().tolist(),
                        "view_ids": h_views,
                        "isolation": h_iso,
                        "prim_path": str(head_cam.cfg.prim_path),
                    },
                    "rgb_l1_torso_vs_head": _rgb_l1(torso_rgb, head_rgb),
                    "pos_l1_torso_vs_head": float((torso_pos.float() - head_pos.float()).abs().mean().item()),
                }
                _save_ppm(evidence / "images" / f"{tag}_torso_rgb.ppm", torso_rgb)
                _save_ppm(evidence / "images" / f"{tag}_head_rgb.ppm", head_rgb)
                np.save(evidence / "tensors" / f"{tag}_torso_rgb.npy", torso_rgb.detach().cpu().numpy())
                np.save(evidence / "tensors" / f"{tag}_head_rgb.npy", head_rgb.detach().cpu().numpy())
                snapshots[tag] = record
                _log(tag + " " + json.dumps({
                    "torso_mean": record["torso"]["rgb_stats"]["mean"],
                    "head_mean": record["head"]["rgb_stats"]["mean"],
                    "l1": record["rgb_l1_torso_vs_head"],
                    "torso_pos": record["torso"]["pos_w"],
                    "head_pos": record["head"]["pos_w"],
                }, default=str))
                return record

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]

            # Warm up past possible all-black reset frames; those must not be follow evidence.
            warm = None
            for warm_i in range(8):
                with torch.inference_mode():
                    zeros = torch.zeros(unwrapped.action_space.shape, device=unwrapped.device)
                    env.step(zeros)
                warm = _capture(f"warmup_{warm_i:02d}")
                t_mean = warm["torso"]["rgb_stats"]["mean"] or 0.0
                h_mean = warm["head"]["rgb_stats"]["mean"] or 0.0
                if t_mean > WARMUP_BLACK_MEAN_MAX and h_mean > WARMUP_BLACK_MEAN_MAX:
                    break
            else:
                _log("warning: warmup frames still near-black; continuing but follow gates may fail")

            before = _capture("step_00_before_motion")
            torso_rgb_before = torso_cam.data.output["rgb"].torch.detach().clone()
            head_rgb_before = head_cam.data.output["rgb"].torch.detach().clone()
            torso_pos_before = torso_cam.data.pos_w.torch.detach().clone()
            head_pos_before = head_cam.data.pos_w.torch.detach().clone()

            # Drive locomotion actions so torso/head world poses change.
            action = torch.zeros(unwrapped.action_space.shape, device=unwrapped.device)
            # Bias first half of action dims (joint targets) to induce torso yaw/pitch motion.
            n_act = action.shape[-1]
            action[..., : max(1, n_act // 3)] = 0.85

            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    env.step(action)
                if step_i in {1, 8, 16, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}")

            after = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]
            torso_rgb_after = torso_cam.data.output["rgb"].torch.detach().clone()
            head_rgb_after = head_cam.data.output["rgb"].torch.detach().clone()
            torso_pos_after = torso_cam.data.pos_w.torch.detach().clone()
            head_pos_after = head_cam.data.pos_w.torch.detach().clone()

            # Isolation / non-pollution: mutate ONE camera at a time via set_world_poses,
            # then re-read both through official sensor.data.output["rgb"].torch.
            # Do NOT restore+rebaseline between directions (that re-read pattern can
            # drive Camera._frame behind the Host watermark). After mutate-head,
            # leave head at the mutated pose and mutate torso next; the untouched
            # camera must keep the same RGB hash.
            def _rgb_sha(t: torch.Tensor) -> str:
                arr = t.detach().cpu().contiguous().numpy().tobytes()
                return hashlib.sha256(arr).hexdigest()

            def _is_all_black(t: torch.Tensor) -> bool:
                flat = t.detach().float().reshape(-1)
                return bool(flat.numel()) and bool((flat == 0).all().item())

            torso_ptr = torso_rgb_after.untyped_storage().data_ptr()
            head_ptr = head_rgb_after.untyped_storage().data_ptr()
            buffers_distinct = int(torso_ptr) != int(head_ptr)
            hashes_differ = (
                before["torso"]["rgb_stats"]["sha256"] != before["head"]["rgb_stats"]["sha256"]
                and after["torso"]["rgb_stats"]["sha256"] != after["head"]["rgb_stats"]["sha256"]
            )

            iso_torso_before = torso_rgb_after.detach().clone()
            iso_head_before = head_rgb_after.detach().clone()
            if _is_all_black(iso_torso_before) or _is_all_black(iso_head_before):
                raise RuntimeError("isolation baseline RGB is all-black; refuse warmup as proof")
            iso_torso_sha_before = _rgb_sha(iso_torso_before)
            iso_head_sha_before = _rgb_sha(iso_head_before)
            _save_ppm(evidence / "images" / "iso_before_mutate_torso_rgb.ppm", iso_torso_before)
            _save_ppm(evidence / "images" / "iso_before_mutate_head_rgb.ppm", iso_head_before)

            # --- Direction A: mutate ONLY head ---
            head_pos0, head_quat0 = head_cam.get_world_poses(convention="world")
            head_pos_mut = head_pos0.clone() + torch.tensor(
                [[0.55, -0.35, 0.40]], device=head_pos0.device, dtype=head_pos0.dtype
            )
            head_cam.set_world_poses(positions=head_pos_mut, orientations=head_quat0, convention="world")
            mutate_note = (
                "mutate_head_then_mutate_torso_set_world_poses; official .data reads; "
                "no idle_step_alias_check; no restore between directions"
            )

            iso_head_after = head_cam.data.output["rgb"].torch.detach().clone()
            iso_torso_after = torso_cam.data.output["rgb"].torch.detach().clone()
            iso_torso_sha_after = _rgb_sha(iso_torso_after)
            iso_head_sha_after = _rgb_sha(iso_head_after)
            _save_ppm(evidence / "images" / "iso_after_mutate_head_torso_rgb.ppm", iso_torso_after)
            _save_ppm(evidence / "images" / "iso_after_mutate_head_head_rgb.ppm", iso_head_after)

            torso_unchanged = iso_torso_sha_before == iso_torso_sha_after
            head_changed = iso_head_sha_before != iso_head_sha_after
            head_polluted_torso = not torso_unchanged

            # --- Direction B: mutate ONLY torso (head left at mutated pose; not restored) ---
            iso2_head_before = iso_head_after.detach().clone()
            iso2_torso_before = iso_torso_after.detach().clone()
            iso2_head_sha_before = _rgb_sha(iso2_head_before)
            iso2_torso_sha_before = _rgb_sha(iso2_torso_before)
            _save_ppm(evidence / "images" / "iso_before_mutate_torso_only_torso_rgb.ppm", iso2_torso_before)
            _save_ppm(evidence / "images" / "iso_before_mutate_torso_only_head_rgb.ppm", iso2_head_before)

            torso_pos0, torso_quat0 = torso_cam.get_world_poses(convention="world")
            torso_pos_mut = torso_pos0.clone() + torch.tensor(
                [[-0.45, 0.40, 0.25]], device=torso_pos0.device, dtype=torso_pos0.dtype
            )
            torso_cam.set_world_poses(positions=torso_pos_mut, orientations=torso_quat0, convention="world")

            iso2_torso_after = torso_cam.data.output["rgb"].torch.detach().clone()
            iso2_head_after = head_cam.data.output["rgb"].torch.detach().clone()
            iso2_torso_sha_after = _rgb_sha(iso2_torso_after)
            iso2_head_sha_after = _rgb_sha(iso2_head_after)
            _save_ppm(evidence / "images" / "iso_after_mutate_torso_only_torso_rgb.ppm", iso2_torso_after)
            _save_ppm(evidence / "images" / "iso_after_mutate_torso_only_head_rgb.ppm", iso2_head_after)

            head_unchanged_on_torso_mutate = iso2_head_sha_before == iso2_head_sha_after
            torso_changed_on_torso_mutate = iso2_torso_sha_before != iso2_torso_sha_after
            torso_polluted_head = not head_unchanged_on_torso_mutate
            polluted = (
                head_polluted_torso
                or torso_polluted_head
                or (not buffers_distinct)
                or (not head_changed)
                or (not torso_changed_on_torso_mutate)
            )

            isolation_detail = {
                "mutate_head": {
                    "torso_sha_before": iso_torso_sha_before,
                    "torso_sha_after": iso_torso_sha_after,
                    "head_sha_before": iso_head_sha_before,
                    "head_sha_after": iso_head_sha_after,
                    "torso_unchanged": torso_unchanged,
                    "head_changed": head_changed,
                    "delta_pos_xyz": [0.55, -0.35, 0.40],
                },
                "mutate_torso": {
                    "torso_sha_before": iso2_torso_sha_before,
                    "torso_sha_after": iso2_torso_sha_after,
                    "head_sha_before": iso2_head_sha_before,
                    "head_sha_after": iso2_head_sha_after,
                    "head_unchanged": head_unchanged_on_torso_mutate,
                    "torso_changed": torso_changed_on_torso_mutate,
                    "delta_pos_xyz": [-0.45, 0.40, 0.25],
                    "note": "head left at post-mutate-head pose; not restored before torso mutate",
                },
            }
            (evidence / "results" / "isolation_mutate_one.json").write_text(
                json.dumps(isolation_detail, indent=2), encoding="utf-8"
            )

            torso_l1 = _rgb_l1(torso_rgb_before, torso_rgb_after)
            head_l1 = _rgb_l1(head_rgb_before, head_rgb_after)
            streams_differ = after["rgb_l1_torso_vs_head"] > 1.0
            torso_moved = float((torso_pos_after - torso_pos_before).abs().max().item())
            head_moved = float((head_pos_after - head_pos_before).abs().max().item())

            parent_t_pos, _ = _body_pose(robot, "torso_link")
            parent_h_pos, _ = _body_pose(robot, "head_link")
            torso_parent_err = float((torso_pos_after.to(parent_t_pos.device) - parent_t_pos).abs().mean().item())
            head_parent_err = float((head_pos_after.to(parent_h_pos.device) - parent_h_pos).abs().mean().item())
            follows_parent = torso_parent_err < 1.25 and head_parent_err < 1.25

            ledgers = list(getattr(torso_renderer, "timing_ledgers", []) or [])
            if not ledgers:
                ledgers = list(getattr(head_renderer, "timing_ledgers", []) or [])
            result["timing_ledger_count"] = len(ledgers)
            if ledgers:
                last = ledgers[-1]
                result["last_ledger"] = {
                    "frame_transport": last.get("frame_transport", "KEY_ABSENT"),
                    "zero_copy": last.get("zero_copy", "KEY_ABSENT"),
                    "gpu_time": last.get("gpu_time", "KEY_ABSENT"),
                    "keys": sorted(last.keys()),
                }
                transport = last.get("frame_transport")
                fallback = bool(getattr(torso_renderer, "_transport_fallback_to_cpu", False)) or bool(
                    getattr(head_renderer, "_transport_fallback_to_cpu", False)
                )
                result["transport_fallback_to_cpu"] = fallback
                result["transport_fallback_reason"] = getattr(
                    torso_renderer, "_transport_fallback_reason", None
                ) or getattr(head_renderer, "_transport_fallback_reason", None)
                if fallback:
                    result["recorded_transport"] = "transport_fallback"
                    result["ledger_frame_transport_raw"] = transport
                else:
                    result["recorded_transport"] = transport
            else:
                result["last_ledger"] = "KEY_ABSENT"
                result["recorded_transport"] = "KEY_ABSENT"
                result["transport_fallback_to_cpu"] = False
                result["transport_fallback_reason"] = None

            result["motion"] = {
                "torso_rgb_l1": torso_l1,
                "head_rgb_l1": head_l1,
                "torso_pos_delta_max": torso_moved,
                "head_pos_delta_max": head_moved,
                "streams_l1_after": after["rgb_l1_torso_vs_head"],
                "torso_parent_err": torso_parent_err,
                "head_parent_err": head_parent_err,
            }
            result["isolation"] = {
                "buffers_distinct_data_ptr": buffers_distinct,
                "hashes_differ_before_and_after": hashes_differ,
                "torso_view_ids": before["torso"]["view_ids"],
                "head_view_ids": before["head"]["view_ids"],
                "mutate_note": mutate_note,
                "head_polluted_by_torso_mutate": bool(head_polluted_torso),
                "torso_polluted_by_head_mutate": bool(head_polluted_torso),
                "head_polluted_by_torso_only_mutate": bool(torso_polluted_head),
                "mutate_head_torso_unchanged": bool(torso_unchanged),
                "mutate_head_head_changed": bool(head_changed),
                "mutate_torso_head_unchanged": bool(head_unchanged_on_torso_mutate),
                "mutate_torso_torso_changed": bool(torso_changed_on_torso_mutate),
                "isolation_detail_path": "results/isolation_mutate_one.json",
                "renderers_same_object": result["renderers_are_same_object"],
            }
            result["snapshots_keys"] = sorted(snapshots.keys())

            # Re-read rfc after run.
            result["request_frame_capture_calls_torso"] = _rfc(torso_renderer)
            result["request_frame_capture_calls_head"] = _rfc(head_renderer)
            rfc_vals = [v for v in (result["request_frame_capture_calls_torso"], result["request_frame_capture_calls_head"]) if v != "KEY_ABSENT"]
            result["request_frame_capture_calls"] = max(rfc_vals) if rfc_vals else "KEY_ABSENT"

            result["gates"] = {
                "constructed_with_o3de_renderer": isinstance(torso_renderer, O3DERenderer) and isinstance(head_renderer, O3DERenderer),
                "update_latest_both_true": bool(torso_cam.cfg.update_latest_camera_pose)
                and bool(head_cam.cfg.update_latest_camera_pose),
                "prim_paths_correct": "torso_link" in str(torso_cam.cfg.prim_path)
                and "head_link" in str(head_cam.cfg.prim_path),
                "rgb_present_both": "rgb" in torso_cam.data.output and "rgb" in head_cam.data.output,
                "rgb_shape_ok": list(torso_rgb_after.shape) == [1, 96, 96, 3]
                and list(head_rgb_after.shape) == [1, 96, 96, 3],
                "rgb_finite_both": bool(torch.isfinite(torso_rgb_after.float()).all().item())
                and bool(torch.isfinite(head_rgb_after.float()).all().item()),
                "rgb_streams_differ": streams_differ and hashes_differ,
                "each_follows_own_parent": follows_parent and (torso_moved > 1e-4 or head_moved > 1e-4 or torso_l1 > 1e-3),
                "pose_buffers_changed": torso_moved > 1e-5 or head_moved > 1e-5,
                "mutate_one_does_not_pollute_other": (
                    (not polluted)
                    and buffers_distinct
                    and torso_unchanged
                    and head_changed
                    and head_unchanged_on_torso_mutate
                    and torso_changed_on_torso_mutate
                ),
                "view_ids_distinct": (
                    before["torso"]["view_ids"] != before["head"]["view_ids"]
                    if before["torso"]["view_ids"] and before["head"]["view_ids"]
                    else buffers_distinct
                ),
                "native_create_count_1": result.get("native_create_count") == 1,
                "request_frame_capture_calls_0": result.get("request_frame_capture_calls") == 0,
                "keys_present_native_create": "native_create_count" in result
                and result["native_create_count"] != "KEY_ABSENT",
                "keys_present_request_frame_capture": "request_frame_capture_calls" in result
                and result["request_frame_capture_calls"] != "KEY_ABSENT",
                "product_headless_still_false": result["product_headless_default"] is False,
                "zero_copy_false_if_present": (
                    result.get("last_ledger") == "KEY_ABSENT"
                    or (
                        isinstance(result.get("last_ledger"), dict)
                        and result["last_ledger"].get("zero_copy") is False
                    )
                ),
                "transport_honest": (
                    result.get("recorded_transport")
                    in {"dx12_gpu_copy", "cpu_readback", "transport_fallback", "KEY_ABSENT"}
                ),
            }
            if isinstance(result.get("last_ledger"), dict):
                gt = result["last_ledger"].get("gpu_time", "KEY_ABSENT")
                if gt == "KEY_ABSENT":
                    result["gates"]["gpu_time_not_fabricated_zero"] = True
                elif isinstance(gt, dict):
                    result["gates"]["gpu_time_not_fabricated_zero"] = gt.get("measured") is not True or gt.get("status") == "unmeasured"
                else:
                    result["gates"]["gpu_time_not_fabricated_zero"] = gt != 0
            else:
                result["gates"]["gpu_time_not_fabricated_zero"] = True

            result["ok"] = all(bool(v) for v in result["gates"].values())
            result["failed_session"] = not result["ok"]
            result["finished_at_asia_shanghai"] = _now()
            (evidence / "results" / "snapshots.json").write_text(
                json.dumps(snapshots, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            _write()
            _log("host_result ok=" + str(result["ok"]) + " gates=" + json.dumps(result["gates"]))
            return 0 if result["ok"] else 2
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["failed_session"] = True
        result["ok"] = False
        result["finished_at_asia_shanghai"] = _now()
        _write()
        _log("FAILED " + result["error"])
        return 1
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    if "--real-host" in argv:
        evidence = EVIDENCE_ROOT
        for i, a in enumerate(argv):
            if a.startswith("--evidence="):
                evidence = Path(a.split("=", 1)[1])
            elif a == "--evidence" and i + 1 < len(argv):
                evidence = Path(argv[i + 1])
        evidence.mkdir(parents=True, exist_ok=True)
        for sub in ("results", "images", "tensors", "logs"):
            (evidence / sub).mkdir(exist_ok=True)
        os.environ["ISAACLAB_MOUNTED_CAMERA_PHASE3_REAL_HOST"] = "run"
        return _run_real_host(evidence)
    # kitless pytest path when imported/collected
    return pytest.main([__file__, "-q"])


if __name__ == "__main__":
    raise SystemExit(main())
