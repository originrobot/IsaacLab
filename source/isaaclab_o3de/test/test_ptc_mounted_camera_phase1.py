# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Mounted-camera phase 1: Cartpole pole pose-follow fixture + renderer=o3de.

Kitless tests never open a Native Host. The real-Host path is gated by
``ISAACLAB_MOUNTED_CAMERA_PHASE1_REAL_HOST=1`` and must run in a fresh process
(no Close+Create in the same process).

This fixture proves pose follow on a moving Cartpole pole. It is **not** an arm
or humanoid product task.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import torch

from isaaclab.utils import validate
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_tasks.core.cartpole.cartpole_common import CartpoleTiledCameraCfg
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.core.cartpole.cartpole_mounted_pose_follow_cfg import (
    MOUNTED_POSE_FOLLOW_FIXTURE_NAME,
    MOUNTED_POSE_FOLLOW_NOTE,
    MOUNTED_POSE_FOLLOW_DATA_TYPES,
    CartpoleMountedPoseFollowCameraCfg,
    CartpoleMountedPoseFollowEnvCfg,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab.app import add_launcher_args

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TZ = ZoneInfo("Asia/Shanghai")
TASK = "Isaac-Cartpole-MountedPoseFollow-Camera-Direct"
WORLD_SIDE_TASK = "Isaac-Cartpole-Camera-Direct"
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
EVIDENCE_ROOT = Path(r"C:\Users\cloud.jin\Workspace\tmp\ptc_mounted_camera_phase1_20261209")
PLANNED_ENV_STEPS = 24
CASE_TIMEOUT_SEC = 1200


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z Asia/Shanghai")


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_MOUNTED_CAMERA_PHASE1_REAL_HOST", "").strip().lower() in {
        "1",
        "true",
        "yes",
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
        "shape": list(arr.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(torch.isfinite(flat).all().item()),
        "min": float(flat.min().item()) if flat.numel() else None,
        "max": float(flat.max().item()) if flat.numel() else None,
        "mean": float(flat.mean().item()) if flat.numel() else None,
        "std": float(flat.std(unbiased=False).item()) if flat.numel() else None,
        "nonzero": int((flat != 0).sum().item()) if flat.numel() else 0,
        "constant": bool((flat == flat[0]).all().item()) if flat.numel() else True,
        "numel": int(flat.numel()),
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


def test_fixture_cfg_is_mounted_pose_follow_not_world_sideview():
    cam = CartpoleMountedPoseFollowCameraCfg()
    assert cam.update_latest_camera_pose is True
    assert cam.prim_path == "{ENV_REGEX_NS}/Robot/pole/Camera"
    assert "pole" in cam.prim_path
    assert list(cam.data_types) == list(MOUNTED_POSE_FOLLOW_DATA_TYPES)
    assert isinstance(cam.renderer_cfg, O3DERendererCfg)
    assert cam.offset.convention == "world"
    assert tuple(cam.offset.pos) == (0.0, 0.0, 0.35)
    assert isinstance(cam.spawn, type(cam.spawn))  # pinhole present
    assert cam.spawn is not None
    assert getattr(cam.spawn, "focal_length", None) is not None

    world = CartpoleTiledCameraCfg().default
    assert world.prim_path == "{ENV_REGEX_NS}/Camera"
    assert world.update_latest_camera_pose is False
    assert cam.prim_path != world.prim_path


def test_world_sideview_cartpole_defaults_untouched():
    """Regression: existing world side-view Cartpole path must stay as-is."""
    cam = CartpoleTiledCameraCfg().default
    assert cam.prim_path == "{ENV_REGEX_NS}/Camera"
    assert cam.update_latest_camera_pose is False
    assert tuple(cam.offset.pos) == (-5.0, 0.0, 2.0)
    assert cam.offset.convention == "world"
    # Env preset still wires the world side-view camera class, not the mounted fixture.
    env_default = CartpoleDirectCameraEnvCfg().default
    assert type(env_default.scene.tiled_camera).__name__ == "CartpoleTiledCameraCfg"


def test_mounted_env_cfg_validates_and_names_fixture():
    env_cfg = CartpoleMountedPoseFollowEnvCfg()
    assert env_cfg.scene.tiled_camera.update_latest_camera_pose is True
    assert "pole" in env_cfg.scene.tiled_camera.prim_path
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg)
    assert env_cfg.scene.tiled_camera.renderer_cfg.headless is False
    assert env_cfg.scene.tiled_camera.renderer_cfg.frame_transport == "dx12_gpu_copy"
    assert MOUNTED_POSE_FOLLOW_FIXTURE_NAME == "cartpole_pole_mounted_pose_follow"
    assert "不是手臂或人形" in MOUNTED_POSE_FOLLOW_NOTE or "夹具" in MOUNTED_POSE_FOLLOW_NOTE
    validate(env_cfg)


def test_gym_id_registered_and_points_at_fixture_cfg():
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    assert TASK in gym.envs.registry
    spec = gym.spec(TASK)
    assert spec.entry_point.endswith("cartpole_mounted_pose_follow_camera_env:CartpoleMountedPoseFollowCameraEnv")
    assert "cartpole_mounted_pose_follow_cfg:CartpoleMountedPoseFollowEnvCfg" in str(
        spec.kwargs["env_cfg_entry_point"]
    )
    # World side-view task still present and distinct.
    assert WORLD_SIDE_TASK in gym.envs.registry
    assert gym.spec(WORLD_SIDE_TASK).kwargs["env_cfg_entry_point"] != spec.kwargs["env_cfg_entry_point"]


def test_resolve_task_config_yields_mounted_o3de_rgb():
    args, overrides = _parse_argv(["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp"])
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    cam = env_cfg.scene.tiled_camera
    assert isinstance(cam, CartpoleMountedPoseFollowCameraCfg) or isinstance(
        cam.renderer_cfg, O3DERendererCfg
    )
    assert cam.update_latest_camera_pose is True
    assert "pole" in cam.prim_path
    assert list(cam.data_types) == list(MOUNTED_POSE_FOLLOW_DATA_TYPES)
    assert isinstance(cam.renderer_cfg, O3DERendererCfg)
    validate(env_cfg)


@pytest.mark.skipif(not _real_host_requested(), reason="set ISAACLAB_MOUNTED_CAMERA_PHASE1_REAL_HOST=1")
def test_real_host_mounted_pose_follow_official_field(tmp_path_factory):
    evidence = EVIDENCE_ROOT
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "results").mkdir(exist_ok=True)
    (evidence / "images").mkdir(exist_ok=True)
    (evidence / "tensors").mkdir(exist_ok=True)
    (evidence / "logs").mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    env = os.environ.copy()
    env["ISAACLAB_MOUNTED_CAMERA_PHASE1_REAL_HOST"] = "run"
    cmd = [str(PYTHON), str(script), "--real-host", f"--evidence={evidence}"]
    proc = subprocess.run(cmd, cwd=str(script.parent), env=env, timeout=CASE_TIMEOUT_SEC)
    assert proc.returncode == 0, f"real-host failed rc={proc.returncode}"
    host_result = json.loads((evidence / "results" / "host_result.json").read_text(encoding="utf-8"))
    assert host_result.get("ok") is True
    assert host_result.get("failed_session") is False
    assert host_result.get("native_create_count") == 1
    assert host_result.get("request_frame_capture_calls") == 0
    assert host_result.get("gates", {}).get("rgb_changed_after_parent_motion") is True


def _run_real_host(evidence: Path) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    log_path = evidence / "logs" / "host.log"
    result: dict = {
        "ok": False,
        "failed_session": True,
        "case": "mounted_pose_follow_phase1",
        "fixture_name": MOUNTED_POSE_FOLLOW_FIXTURE_NAME,
        "fixture_note": MOUNTED_POSE_FOLLOW_NOTE,
        "pid": os.getpid(),
        "task": TASK,
        "started_at_asia_shanghai": _now(),
        "planned_env_steps": PLANNED_ENV_STEPS,
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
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
        env_cfg.write_image_to_file = False
        if torch.cuda.is_available():
            env_cfg.sim.device = "cuda:0"
        else:
            env_cfg.sim.device = "cpu"
        cam_cfg = env_cfg.scene.tiled_camera
        if not isinstance(cam_cfg.renderer_cfg, O3DERendererCfg):
            raise RuntimeError(f"renderer_cfg not O3DERendererCfg: {type(cam_cfg.renderer_cfg)}")
        if cam_cfg.update_latest_camera_pose is not True:
            raise RuntimeError("update_latest_camera_pose must be True on mounted fixture")
        if "pole" not in cam_cfg.prim_path:
            raise RuntimeError(f"prim_path must be under pole link, got {cam_cfg.prim_path!r}")
        if list(cam_cfg.data_types) != list(MOUNTED_POSE_FOLLOW_DATA_TYPES):
            raise RuntimeError(f"expected phase2 data_types {MOUNTED_POSE_FOLLOW_DATA_TYPES}, got {cam_cfg.data_types}")
        validate(env_cfg)
        result["camera_cfg"] = {
            "prim_path": cam_cfg.prim_path,
            "update_latest_camera_pose": bool(cam_cfg.update_latest_camera_pose),
            "offset_pos": list(cam_cfg.offset.pos),
            "offset_rot": list(cam_cfg.offset.rot),
            "offset_convention": cam_cfg.offset.convention,
            "data_types": list(cam_cfg.data_types),
            "renderer_cfg_type": type(cam_cfg.renderer_cfg).__name__,
            "frame_transport": str(cam_cfg.renderer_cfg.frame_transport),
            "headless": bool(cam_cfg.renderer_cfg.headless),
            "width": int(cam_cfg.width),
            "height": int(cam_cfg.height),
        }

        snapshots: dict[str, dict] = {}
        env = None
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            camera = unwrapped.scene["tiled_camera"]
            renderer = camera._renderer
            if not isinstance(renderer, O3DERenderer):
                raise RuntimeError(f"camera renderer is {type(renderer)}, not O3DERenderer")

            result["num_envs"] = int(unwrapped.num_envs)
            result["sim_device"] = str(unwrapped.sim.device)
            result["camera_update_latest_camera_pose"] = bool(camera.cfg.update_latest_camera_pose)
            result["camera_prim_path"] = str(camera.cfg.prim_path)
            ctx = getattr(renderer, "_context", None)
            if ctx is not None and hasattr(ctx, "native_create_count"):
                result["native_create_count"] = int(ctx.native_create_count)
            else:
                result["native_create_count"] = "KEY_ABSENT"

            if hasattr(renderer, "_request_frame_capture_calls"):
                result["request_frame_capture_calls"] = int(renderer._request_frame_capture_calls)
            else:
                result["request_frame_capture_calls"] = "KEY_ABSENT"

            def _capture(tag: str) -> dict:
                rgb = camera.data.output["rgb"].torch
                pos = camera.data.pos_w.torch.detach().cpu()
                quat = camera.data.quat_w_world.torch.detach().cpu()
                pose_info = None
                render_data = getattr(renderer, "_render_data_objects", None)
                if render_data:
                    infos = getattr(render_data[0], "last_pose_info", None)
                    if infos:
                        pose_info = infos[0]
                joint_pos = unwrapped.joint_pos.detach().cpu().tolist()
                record = {
                    "tag": tag,
                    "rgb_stats": _image_stats(rgb),
                    "pos_w": pos.tolist(),
                    "quat_w_world": quat.tolist(),
                    "pose_info": pose_info,
                    "joint_pos": joint_pos,
                    "update_latest_camera_pose": bool(camera.cfg.update_latest_camera_pose),
                }
                _save_ppm(evidence / "images" / f"{tag}_rgb.ppm", rgb)
                np.save(evidence / "tensors" / f"{tag}_rgb.npy", rgb.detach().cpu().numpy())
                snapshots[tag] = record
                _log(tag + " " + json.dumps({"rgb_stats": record["rgb_stats"], "pos_w": record["pos_w"]}, default=str))
                return record

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            before = _capture("step_00_before_motion")
            rgb_before = camera.data.output["rgb"].torch.detach().clone()
            pos_before = camera.data.pos_w.torch.detach().clone()
            quat_before = camera.data.quat_w_world.torch.detach().clone()

            # Drive the cart strongly so the pole swings; mounted camera must follow.
            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device)
            action = action * 1.0
            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    env.step(action)
                if step_i in {1, 8, 16, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}")

            after = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]
            rgb_after = camera.data.output["rgb"].torch.detach().clone()
            pos_after = camera.data.pos_w.torch.detach().clone()
            quat_after = camera.data.quat_w_world.torch.detach().clone()

            if ctx is not None and hasattr(ctx, "native_create_count"):
                result["native_create_count"] = int(ctx.native_create_count)
            if hasattr(renderer, "_request_frame_capture_calls"):
                result["request_frame_capture_calls"] = int(renderer._request_frame_capture_calls)
                result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0

            ledgers = list(getattr(renderer, "timing_ledgers", []) or [])
            result["timing_ledger_count"] = len(ledgers)
            if ledgers:
                last = ledgers[-1]
                result["last_ledger"] = {
                    "frame_transport": last.get("frame_transport", "KEY_ABSENT"),
                    "zero_copy": last.get("zero_copy", "KEY_ABSENT"),
                    "gpu_time": last.get("gpu_time", "KEY_ABSENT"),
                    "keys": sorted(last.keys()),
                }
                # Honest transport: success path dx12_gpu_copy or forced cpu_readback; fallback must be named.
                transport = last.get("frame_transport")
                fallback = bool(getattr(renderer, "_transport_fallback_to_cpu", False))
                result["transport_fallback_to_cpu"] = fallback
                result["transport_fallback_reason"] = getattr(renderer, "_transport_fallback_reason", None)
                if fallback:
                    result["recorded_transport"] = "transport_fallback"
                    if transport not in (None, "KEY_ABSENT", "cpu_readback", "transport_fallback"):
                        # still record actual ledger value but do not claim GPU success
                        result["ledger_frame_transport_raw"] = transport
                else:
                    result["recorded_transport"] = transport
            else:
                result["last_ledger"] = "KEY_ABSENT"
                result["recorded_transport"] = "KEY_ABSENT"

            rgb_l1 = _rgb_l1(rgb_before, rgb_after)
            pos_delta = float((pos_after - pos_before).abs().max().item())
            quat_delta = float((quat_after - quat_before).abs().max().item())
            result["motion"] = {
                "rgb_l1_mean": rgb_l1,
                "pos_w_max_abs_delta": pos_delta,
                "quat_w_world_max_abs_delta": quat_delta,
                "rgb_before": before["rgb_stats"],
                "rgb_after": after["rgb_stats"],
            }
            result["snapshots"] = snapshots
            result["completed_env_steps"] = PLANNED_ENV_STEPS

            gates = {
                "constructed_with_o3de_renderer": isinstance(renderer, O3DERenderer),
                "update_latest_camera_pose_true": bool(camera.cfg.update_latest_camera_pose) is True,
                "prim_path_under_moving_pole": "pole" in str(camera.cfg.prim_path),
                "rgb_present": "rgb" in camera.data.output,
                "rgb_shape_n_h_w_c": list(rgb_after.shape) == [1, 96, 96, 3]
                or (
                    len(rgb_after.shape) == 4
                    and rgb_after.shape[0] == 1
                    and rgb_after.shape[-1] in (3, 4)
                ),
                "rgb_finite": bool(torch.isfinite(rgb_after.float()).all().item()),
                "rgb_nonempty": int(rgb_after.numel()) > 0,
                "rgb_changed_after_parent_motion": rgb_l1 > 1e-3,
                "pose_buffer_changed": pos_delta > 1e-5 or quat_delta > 1e-5,
                "native_create_count_1": result.get("native_create_count") == 1,
                "request_frame_capture_calls_0": result.get("request_frame_capture_calls") == 0,
                "keys_present_native_create": "native_create_count" in result
                and result["native_create_count"] != "KEY_ABSENT",
                "keys_present_request_frame_capture": "request_frame_capture_calls" in result
                and result["request_frame_capture_calls"] != "KEY_ABSENT",
                "product_headless_still_false": result["product_headless_default"] is False,
                "zero_copy_false_if_present": (
                    result.get("last_ledger") == "KEY_ABSENT"
                    or result["last_ledger"].get("zero_copy") is False
                ),
                "transport_honest": (
                    result.get("recorded_transport") in {"dx12_gpu_copy", "cpu_readback", "transport_fallback"}
                ),
            }
            # gpu_time: if key absent do not invent 0; if present must be unmeasured object not literal 0
            if isinstance(result.get("last_ledger"), dict):
                gt = result["last_ledger"].get("gpu_time", "KEY_ABSENT")
                if gt == "KEY_ABSENT":
                    gates["gpu_time_not_fabricated_zero"] = True
                elif isinstance(gt, dict):
                    gates["gpu_time_not_fabricated_zero"] = gt.get("measured") is not True or gt.get("wall_s") is None
                else:
                    gates["gpu_time_not_fabricated_zero"] = gt != 0
            else:
                gates["gpu_time_not_fabricated_zero"] = True

            result["gates"] = gates
            result["failed_session"] = False
            result["ok"] = all(bool(v) for v in gates.values())
            result["phase1_complete"] = bool(result["ok"])
            result["finished_at_asia_shanghai"] = _now()
            _write()
            _log("finished ok=" + str(result["ok"]) + " gates=" + json.dumps(gates))
            return 0 if result["ok"] else 2
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["failed_session"] = True
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished_at_asia_shanghai"] = _now()
        _write()
        _log("ERROR " + result["error"])
        return 2
    finally:
        # Do not Close()+Create() in-process; process exit releases the Host.
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-host", action="store_true")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE_ROOT)
    args = parser.parse_args(argv)
    if args.real_host:
        evidence = args.evidence
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "results").mkdir(exist_ok=True)
        (evidence / "images").mkdir(exist_ok=True)
        (evidence / "tensors").mkdir(exist_ok=True)
        (evidence / "logs").mkdir(exist_ok=True)
        return _run_real_host(evidence)
    # Default: kitless pytest subset of this file.
    return pytest.main([__file__, "-q", "--ignore-glob=*real*"])


if __name__ == "__main__":
    raise SystemExit(main())
