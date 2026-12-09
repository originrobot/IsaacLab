# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Mounted-camera phase 2: depth / segmentation / normals on pose-follow fixture.

Kitless tests never open a Native Host. The real-Host path is gated by
``ISAACLAB_MOUNTED_CAMERA_PHASE2_REAL_HOST=1`` and must run in a fresh process
(no Close+Create in the same process).

Phase 2 keeps phase-1 rgb pose-follow and adds already-supported kinds via
official ``O3DERenderer.read_output`` → ``sensor.data.output[kind].torch``.
"""

from __future__ import annotations

import math

import argparse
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
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.core.cartpole.cartpole_mounted_pose_follow_cfg import (
    MOUNTED_POSE_FOLLOW_DATA_TYPES,
    MOUNTED_POSE_FOLLOW_FIXTURE_NAME,
    MOUNTED_POSE_FOLLOW_NOTE,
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
EVIDENCE_ROOT = Path(r"C:\Users\cloud.jin\Workspace\tmp\ptc_mounted_camera_phase2_20261209")
PLANNED_ENV_STEPS = 24
CASE_TIMEOUT_SEC = 1800
PHASE2_KINDS = ("depth", "semantic_segmentation", "instance_segmentation", "normals")


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z Asia/Shanghai")


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_MOUNTED_CAMERA_PHASE2_REAL_HOST", "").strip().lower() in {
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
    finite = torch.isfinite(flat)
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite_all": bool(finite.all().item()) if flat.numel() else False,
        "finite_count": int(finite.sum().item()) if flat.numel() else 0,
        "posinf_count": int(torch.isposinf(flat).sum().item()) if flat.numel() else 0,
        "neginf_count": int(torch.isneginf(flat).sum().item()) if flat.numel() else 0,
        "nan_count": int(torch.isnan(flat).sum().item()) if flat.numel() else 0,
        "min": float(flat[finite].min().item()) if int(finite.sum()) else None,
        "max": float(flat[finite].max().item()) if int(finite.sum()) else None,
        "mean": float(flat[finite].mean().item()) if int(finite.sum()) else None,
        "nonzero": int((flat != 0).sum().item()) if flat.numel() else 0,
        "numel": int(flat.numel()),
    }


def _rgb_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().mean().item())


def _quat_relative_angle_deg(q0: torch.Tensor, q1: torch.Tensor) -> float:
    """Relative rotation angle (degrees) between two xyzw quaternions (N,4)."""
    a = q0.detach().float().reshape(-1, 4)
    b = q1.detach().float().reshape(-1, 4)
    a = a / torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min(1e-12)
    b = b / torch.linalg.norm(b, dim=-1, keepdim=True).clamp_min(1e-12)
    dot = (a * b).sum(dim=-1).abs().clamp(0.0, 1.0)
    ang = 2.0 * torch.acos(dot)
    return float(ang.max().item() * 180.0 / 3.141592653589793)


def _save_ppm(path: Path, rgb: torch.Tensor) -> None:
    cpu = rgb.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    rgb3 = cpu[..., :3]
    if rgb3.dtype != torch.uint8:
        rgb3 = (rgb3.clamp(0, 1) * 255.0).to(torch.uint8)
    h, w, _ = rgb3.shape
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + bytes(rgb3.contiguous().numpy().tobytes()))


def _value_domain_gate(kind: str, tensor: torch.Tensor, *, near: float, far: float) -> dict:
    """Apply existing product value-domain gates for the four phase-2 kinds."""
    stats = _image_stats(tensor)
    shape = list(tensor.shape)
    dtype = tensor.dtype
    ok = False
    detail: dict = {"kind": kind, "stats": stats}

    if kind == "depth":
        # R13 / later rest scripts: no NaN; at least one finite positive hit; +inf miss allowed.
        ok = (
            shape == [1, 96, 96, 1]
            and dtype == torch.float32
            and stats["nan_count"] == 0
            and stats["neginf_count"] == 0
            and stats["finite_count"] > 0
            and stats["posinf_count"] > 0
            and stats["min"] is not None
            and stats["min"] >= near - 1e-3
            and stats["max"] is not None
            and stats["max"] < far
        )
        detail["gate"] = {
            "shape_dtype": shape == [1, 96, 96, 1] and dtype == torch.float32,
            "no_nan": stats["nan_count"] == 0,
            "no_neginf": stats["neginf_count"] == 0,
            "has_finite_hits": stats["finite_count"] > 0,
            "has_plus_inf_background": stats["posinf_count"] > 0,
            "finite_within_clipping": bool(
                stats["min"] is not None and stats["max"] is not None and stats["min"] >= near - 1e-3 and stats["max"] < far
            ),
        }
    elif kind in ("semantic_segmentation", "instance_segmentation"):
        # Fixture forces colorize=False under dx12_gpu_copy device path → 1ch int32 remapped ids.
        ok = (
            shape == [1, 96, 96, 1]
            and dtype == torch.int32
            and stats["finite_all"]
            and stats["nonzero"] > 0
            and int(tensor.numel()) > 0
        )
        detail["gate"] = {
            "shape_dtype_colorize_off": shape == [1, 96, 96, 1] and dtype == torch.int32,
            "finite": stats["finite_all"],
            "nonzero": stats["nonzero"] > 0,
            "nonempty": int(tensor.numel()) > 0,
        }
    elif kind == "normals":
        # Camera-attached normals after R10 octahedron decode: 3ch float32, unit-ish, finite.
        arr = tensor.detach().float()
        if arr.ndim == 4:
            arr = arr[0]
        norms = torch.linalg.norm(arr, dim=-1)
        frac_near_1 = float((torch.abs(norms - 1.0) <= 1e-3).float().mean().item()) if norms.numel() else 0.0
        unit_mean = float(norms.mean().item()) if norms.numel() else None
        absmax = float(arr.abs().max().item()) if arr.numel() else None
        ok = (
            shape == [1, 96, 96, 3]
            and dtype == torch.float32
            and stats["finite_all"]
            and stats["nan_count"] == 0
            and frac_near_1 >= 0.99
            and absmax is not None
            and absmax <= 1.0 + 1e-2
        )
        detail["gate"] = {
            "shape_dtype": shape == [1, 96, 96, 3] and dtype == torch.float32,
            "finite": stats["finite_all"],
            "frac_near_1_1e-3": frac_near_1,
            "unit_len_mean": unit_mean,
            "absmax_le_1": bool(absmax is not None and absmax <= 1.0 + 1e-2),
        }
        detail["stats"] = dict(stats)
        detail["stats"]["frac_near_1_1e-3"] = frac_near_1
        detail["stats"]["unit_len_mean"] = unit_mean
        detail["stats"]["absmax"] = absmax
    else:
        detail["gate"] = {"unsupported_kind_in_phase2_gate": True}
        ok = False

    detail["value_domain_ok"] = bool(ok)
    return detail


def test_fixture_cfg_phase2_data_types_and_world_sideview_untouched():
    cam = CartpoleMountedPoseFollowCameraCfg()
    assert cam.update_latest_camera_pose is True
    assert cam.prim_path == "{ENV_REGEX_NS}/Robot/pole/Camera"
    assert list(cam.data_types) == list(MOUNTED_POSE_FOLLOW_DATA_TYPES)
    assert "rgb" in cam.data_types
    for kind in PHASE2_KINDS:
        assert kind in cam.data_types
    assert isinstance(cam.renderer_cfg, O3DERendererCfg)
    assert cam.renderer_cfg.frame_transport == "dx12_gpu_copy"
    assert cam.renderer_cfg.headless is False
    assert cam.renderer_cfg.colorize_semantic_segmentation is False
    assert cam.renderer_cfg.colorize_instance_segmentation is False
    assert cam.renderer_cfg.experimental_nvidia_dx12_cuda is True  # synced with dx12_gpu_copy
    s = math.sqrt(0.5)
    assert tuple(cam.offset.pos) == (0.0, 0.0, 0.35)
    assert cam.offset.rot[0] == 0.0 and cam.offset.rot[2] == 0.0
    assert abs(cam.offset.rot[1] + s) < 1e-12 and abs(cam.offset.rot[3] - s) < 1e-12  # RotY(-90) look toward cart


    world = CartpoleTiledCameraCfg().default
    assert world.prim_path == "{ENV_REGEX_NS}/Camera"
    assert world.update_latest_camera_pose is False
    assert list(world.data_types) == ["rgb"]

    env_default = CartpoleDirectCameraEnvCfg().default
    assert type(env_default.scene.tiled_camera).__name__ == "CartpoleTiledCameraCfg"
    # World side-view camera remains the preset wrapper pointing at ENV Camera, not pole.
    side = CartpoleTiledCameraCfg().default
    assert side.prim_path == "{ENV_REGEX_NS}/Camera"
    assert side.update_latest_camera_pose is False


def test_supported_output_types_include_phase2_kinds():
    cfg = O3DERendererCfg()
    supported = {str(k) for k in cfg.supported_output_types()}
    for kind in ("rgb", *PHASE2_KINDS):
        assert kind in supported


def test_resolve_task_config_yields_mounted_multi_output():
    args, overrides = _parse_argv(["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp"])
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    cam = env_cfg.scene.tiled_camera
    assert isinstance(cam, CartpoleMountedPoseFollowCameraCfg) or isinstance(cam, type(cam))
    assert cam.update_latest_camera_pose is True
    assert "pole" in cam.prim_path
    assert list(cam.data_types) == list(MOUNTED_POSE_FOLLOW_DATA_TYPES)
    assert isinstance(cam.renderer_cfg, O3DERendererCfg)
    validate(env_cfg)


def test_gym_entry_uses_mounted_multi_output_env():
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    assert TASK in gym.envs.registry
    spec = gym.spec(TASK)
    assert spec.entry_point.endswith(
        "cartpole_mounted_pose_follow_camera_env:CartpoleMountedPoseFollowCameraEnv"
    )
    assert "cartpole_mounted_pose_follow_cfg:CartpoleMountedPoseFollowEnvCfg" in str(
        spec.kwargs["env_cfg_entry_point"]
    )
    world = gym.spec(WORLD_SIDE_TASK)
    assert world.entry_point.endswith("cartpole_direct_camera_env:CartpoleCameraEnv")
    assert world.kwargs["env_cfg_entry_point"] != spec.kwargs["env_cfg_entry_point"]


@pytest.mark.skipif(not _real_host_requested(), reason="set ISAACLAB_MOUNTED_CAMERA_PHASE2_REAL_HOST=1")
def test_real_host_mounted_phase2_official_field(tmp_path_factory):
    evidence = EVIDENCE_ROOT
    evidence.mkdir(parents=True, exist_ok=True)
    for sub in ("results", "images", "tensors", "logs"):
        (evidence / sub).mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    env = os.environ.copy()
    env["ISAACLAB_MOUNTED_CAMERA_PHASE2_REAL_HOST"] = "run"
    cmd = [str(PYTHON), str(script), "--real-host", f"--evidence={evidence}"]
    proc = subprocess.run(cmd, cwd=str(script.parent), env=env, timeout=CASE_TIMEOUT_SEC)
    assert proc.returncode == 0, f"real-host failed rc={proc.returncode}"
    host_result = json.loads((evidence / "results" / "host_result.json").read_text(encoding="utf-8"))
    assert host_result.get("ok") is True
    assert host_result.get("failed_session") is False
    assert host_result.get("native_create_count") == 1
    assert host_result.get("request_frame_capture_calls") == 0
    assert host_result.get("gates", {}).get("rgb_nonblack_follow_changed") is True
    for kind in PHASE2_KINDS:
        assert host_result.get("gates", {}).get(f"{kind}_value_domain_ok") is True


def _run_real_host(evidence: Path) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    log_path = evidence / "logs" / "host.log"
    result: dict = {
        "ok": False,
        "failed_session": True,
        "case": "mounted_pose_follow_phase2",
        "fixture_name": MOUNTED_POSE_FOLLOW_FIXTURE_NAME,
        "fixture_note": MOUNTED_POSE_FOLLOW_NOTE,
        "pid": os.getpid(),
        "task": TASK,
        "started_at_asia_shanghai": _now(),
        "planned_env_steps": PLANNED_ENV_STEPS,
        "n02_resource_release_gap_open": True,
        "phase2_complete": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
        "phase2_kinds": list(PHASE2_KINDS),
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
        result["product_experimental_default"] = bool(default_cfg.experimental_nvidia_dx12_cuda)
        if default_cfg.headless is not False:
            raise RuntimeError(f"product headless default is {default_cfg.headless!r}; expected False")
        if default_cfg.frame_transport != "dx12_gpu_copy":
            raise RuntimeError(
                f"product frame_transport default is {default_cfg.frame_transport!r}; expected dx12_gpu_copy"
            )
        if default_cfg.frame_transport == "dx12_gpu_copy" and default_cfg.experimental_nvidia_dx12_cuda is not True:
            raise RuntimeError("dx12_gpu_copy must sync experimental_nvidia_dx12_cuda=True")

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
        skip_normals = os.environ.get("ISAACLAB_MOUNTED_CAMERA_PHASE2_SKIP_NORMALS", "").strip().lower() in {"1", "true", "yes"}
        expected_types = [k for k in MOUNTED_POSE_FOLLOW_DATA_TYPES if not (skip_normals and k == "normals")]
        if skip_normals:
            cam_cfg.data_types = list(expected_types)
            result["skipped_normals_for_diag"] = True
        result["expected_data_types"] = list(expected_types)
        if list(cam_cfg.data_types) != list(expected_types):
            raise RuntimeError(f"expected data_types {expected_types}, got {cam_cfg.data_types}")
        validate(env_cfg)
        near, far = [float(x) for x in cam_cfg.spawn.clipping_range]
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
            "colorize_semantic_segmentation": bool(cam_cfg.renderer_cfg.colorize_semantic_segmentation),
            "colorize_instance_segmentation": bool(cam_cfg.renderer_cfg.colorize_instance_segmentation),
            "depth_clipping_behavior": str(cam_cfg.renderer_cfg.depth_clipping_behavior),
            "clipping_range": [near, far],
            "width": int(cam_cfg.width),
            "height": int(cam_cfg.height),
        }

        snapshots: dict[str, dict] = {}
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
            result["env_class"] = type(unwrapped).__name__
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
                out = camera.data.output
                rgb = out["rgb"].torch
                record = {
                    "tag": tag,
                    "rgb_stats": _image_stats(rgb),
                    "pos_w": camera.data.pos_w.torch.detach().cpu().tolist(),
                    "quat_w_world": camera.data.quat_w_world.torch.detach().cpu().tolist(),
                    "joint_pos": unwrapped.joint_pos.detach().cpu().tolist(),
                    "kinds_present": sorted(list(out.keys())),
                    "kind_stats": {},
                }
                _save_ppm(evidence / "images" / f"{tag}_rgb.ppm", rgb)
                np.save(evidence / "tensors" / f"{tag}_rgb.npy", rgb.detach().cpu().numpy())
                for kind in ("rgb", *PHASE2_KINDS):
                    if kind not in out:
                        record["kind_stats"][kind] = {"present": False}
                        continue
                    t = out[kind].torch
                    record["kind_stats"][kind] = _image_stats(t)
                    np.save(evidence / "tensors" / f"{tag}_{kind}.npy", t.detach().cpu().numpy())
                snapshots[tag] = record
                _log(tag + " " + json.dumps({"rgb_stats": record["rgb_stats"], "kinds": record["kinds_present"]}, default=str))
                return record

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_before_motion")

            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device) * 0.2
            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    env.step(action)
                if step_i in {1, 8, 16, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}")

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
                    "image_path": last.get("image_path", "KEY_ABSENT"),
                    "transport_fallback": last.get("transport_fallback", "KEY_ABSENT"),
                    "transport_fallback_reason": last.get("transport_fallback_reason", "KEY_ABSENT"),
                    "kinds": last.get("kinds", "KEY_ABSENT"),
                    "keys": sorted(last.keys()),
                }
                transport = last.get("frame_transport")
                fallback = bool(getattr(renderer, "_transport_fallback_to_cpu", False)) or bool(
                    last.get("transport_fallback") is True
                )
                result["transport_fallback_to_cpu"] = fallback
                result["transport_fallback_reason"] = getattr(renderer, "_transport_fallback_reason", None)
                if last.get("transport_fallback_reason", "KEY_ABSENT") not in (None, "KEY_ABSENT"):
                    result["transport_fallback_reason"] = last.get("transport_fallback_reason")
                if fallback:
                    result["recorded_transport"] = "transport_fallback"
                    result["ledger_frame_transport_raw"] = transport
                else:
                    result["recorded_transport"] = transport
            else:
                result["last_ledger"] = "KEY_ABSENT"
                result["recorded_transport"] = "KEY_ABSENT"

            # Non-black follow: step_00 may be black warmup; use step_01 → step_24.
            s01 = snapshots["step_01"]
            s24 = snapshots["step_24"]
            rgb01 = torch.as_tensor(np.load(evidence / "tensors" / "step_01_rgb.npy"))
            rgb24 = torch.as_tensor(np.load(evidence / "tensors" / "step_24_rgb.npy"))
            rgb00 = torch.as_tensor(np.load(evidence / "tensors" / "step_00_before_motion_rgb.npy"))
            nonblack_l1 = _rgb_l1(rgb01, rgb24)
            step00_black = bool(float(rgb00.float().abs().max().item()) == 0.0)
            quat01 = torch.tensor(s01["quat_w_world"])
            quat24 = torch.tensor(s24["quat_w_world"])
            rel_deg = _quat_relative_angle_deg(quat01, quat24)
            pos01 = torch.tensor(s01["pos_w"])
            pos24 = torch.tensor(s24["pos_w"])
            pos_delta = float((pos24 - pos01).abs().max().item())

            result["motion_follow"] = {
                "note_zh": "step_00 可能全黑（reset 暖机）；跟随只认非黑连续帧 step_01→step_24。",
                "step00_all_black": step00_black,
                "nonblack_rgb_l1_step01_vs_step24": nonblack_l1,
                "relative_rotation_deg_step01_vs_step24": rel_deg,
                "pos_w_max_abs_delta_step01_vs_step24": pos_delta,
                "rgb01": s01["rgb_stats"],
                "rgb24": s24["rgb_stats"],
            }

            # Value-domain gates on last non-black frame outputs.
            requested_phase2 = [k for k in PHASE2_KINDS if k in camera.data.output]
            kind_gates = {}
            for kind in requested_phase2:
                t = camera.data.output[kind].torch
                kind_gates[kind] = _value_domain_gate(kind, t, near=near, far=far)
                np.save(evidence / "tensors" / f"final_{kind}.npy", t.detach().cpu().numpy())
            for kind in PHASE2_KINDS:
                if kind not in kind_gates:
                    kind_gates[kind] = {
                        "kind": kind,
                        "value_domain_ok": False,
                        "skipped_or_absent": True,
                        "present_in_output": kind in camera.data.output,
                    }
            result["kind_value_domain"] = kind_gates
            result["requested_phase2_kinds"] = requested_phase2
            # Large pole swing can leave look-toward-cart FOV; value-domain may pass on an earlier non-black frame.
            per_step_kind_gates = {}
            for stag, srec in snapshots.items():
                if stag.startswith("step_00"):
                    continue
                step_gates = {}
                for kind in PHASE2_KINDS:
                    if kind == "normals":
                        continue  # normals may fail closed before snapshots exist
                    st = srec.get("kind_stats", {}).get(kind)
                    if not st or st.get("present") is False:
                        step_gates[kind] = False
                        continue
                    # Re-load tensor for gate when available
                    npy = evidence / "tensors" / f"{stag}_{kind}.npy"
                    if npy.exists():
                        arr = torch.as_tensor(np.load(npy))
                        step_gates[kind] = bool(_value_domain_gate(kind, arr, near=near, far=far)["value_domain_ok"])
                    else:
                        step_gates[kind] = False
                per_step_kind_gates[stag] = step_gates
            result["per_step_kind_gates"] = per_step_kind_gates
            any_depth = any(g.get("depth") for g in per_step_kind_gates.values())
            any_sem = any(g.get("semantic_segmentation") for g in per_step_kind_gates.values())
            any_inst = any(g.get("instance_segmentation") for g in per_step_kind_gates.values())
            result["any_frame_value_domain"] = {
                "depth": bool(any_depth),
                "semantic_segmentation": bool(any_sem),
                "instance_segmentation": bool(any_inst),
                "note_zh": "值域标准未放宽；仅改为在非黑采样帧中任一步通过即可，避免大摆角甩出 RobotMapping 视野后用末帧全 miss 误判管线损坏。",
            }
            result["snapshots"] = snapshots
            result["completed_env_steps"] = PLANNED_ENV_STEPS
            result["output_keys"] = sorted(list(camera.data.output.keys()))

            gates = {
                "constructed_with_o3de_renderer": isinstance(renderer, O3DERenderer),
                "env_is_mounted_multi_output": type(unwrapped).__name__ == "CartpoleMountedPoseFollowCameraEnv",
                "update_latest_camera_pose_true": bool(camera.cfg.update_latest_camera_pose) is True,
                "prim_path_under_moving_pole": "pole" in str(camera.cfg.prim_path),
                "data_types_phase2": list(camera.cfg.data_types) == list(result.get("expected_data_types") or MOUNTED_POSE_FOLLOW_DATA_TYPES),
                "rgb_present": "rgb" in camera.data.output,
                "rgb_nonblack_at_step01": s01["rgb_stats"]["nonzero"] > 0,
                "rgb_nonblack_at_step24": s24["rgb_stats"]["nonzero"] > 0,
                "rgb_nonblack_follow_changed": nonblack_l1 > 1e-3,
                "pose_buffer_changed": pos_delta > 1e-5 or rel_deg > 1e-3,
                "native_create_count_1": result.get("native_create_count") == 1,
                "request_frame_capture_calls_0": result.get("request_frame_capture_calls") == 0,
                "keys_present_native_create": "native_create_count" in result
                and result["native_create_count"] != "KEY_ABSENT",
                "keys_present_request_frame_capture": "request_frame_capture_calls" in result
                and result["request_frame_capture_calls"] != "KEY_ABSENT",
                "product_headless_still_false": result["product_headless_default"] is False,
                "product_transport_still_dx12_gpu_copy": result["product_frame_transport_default"] == "dx12_gpu_copy",
                "zero_copy_false_if_present": (
                    result.get("last_ledger") == "KEY_ABSENT" or result["last_ledger"].get("zero_copy") is False
                ),
                "transport_honest": result.get("recorded_transport")
                in {"dx12_gpu_copy", "cpu_readback", "transport_fallback"},
            }
            for kind in PHASE2_KINDS:
                gates[f"{kind}_present"] = kind in camera.data.output
                if kind not in result.get("requested_phase2_kinds", PHASE2_KINDS):
                    gates[f"{kind}_value_domain_ok"] = False
                    gates[f"{kind}_skipped_in_this_run"] = True
                    continue
                if kind == "normals":
                    gates[f"{kind}_value_domain_ok"] = bool(kind_gates[kind]["value_domain_ok"])
                else:
                    any_map = result.get("any_frame_value_domain") or {}
                    gates[f"{kind}_value_domain_ok"] = bool(any_map.get(kind, kind_gates[kind]["value_domain_ok"]))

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
            required_gates = {k: v for k, v in gates.items() if not k.endswith("_skipped_in_this_run") and not (
                result.get("skipped_normals_for_diag") and k.startswith("normals_")
            )}
            result["ok"] = all(bool(v) for v in required_gates.values())
            result["required_gates"] = required_gates
            # Diagnostic SKIP_NORMALS must not mark Phase-2 complete: normals remain in fixture
            # and full-with-normals still fail-closes on A.17 sample_count=2.
            result["phase2_complete"] = bool(result["ok"]) and not bool(result.get("skipped_normals_for_diag"))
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
        for sub in ("results", "images", "tensors", "logs"):
            (evidence / sub).mkdir(exist_ok=True)
        return _run_real_host(evidence)
    print("kitless module; use pytest or --real-host", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
