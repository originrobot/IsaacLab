# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R11 / PTC-37: Isaac-Cartpole-Camera-Direct 1 env × rgb and appendix A.13 frame_stack.

Kitless tests below never start a Native Host. The real-Host path is gated by
``ISAACLAB_R11_REAL_HOST=1`` and must run in a fresh process (no Close+Create).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from isaaclab.utils.images import CameraFrameStack, normalize_camera_image
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from isaaclab.app import add_launcher_args
from isaaclab.utils import validate

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TASK = "Isaac-Cartpole-Camera-Direct"
RGB_ARGV = [
    "--task",
    TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=rgb",
]
# 12 env.step calls after reset. See PLAN.md: covers frame_stack=2, 0.2 s of
# motion at step_dt=1/60, and orientation snapshots at steps 0/1/2/12.
PLANNED_ENV_STEPS = 12
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
R11_EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r11_cartpole_camera_direct_20261127")
CASE_TIMEOUT_SEC = 1200
KITLESS_TESTS = [
    "test_auto_mapping.py",
    "test_kit_textures.py",
    "test_mesh_mapping.py",
    "test_o3de_cli_alias.py",
    "test_o3de_cli_preset_resolve.py",
    "test_o3de_visualizer.py",
    "test_project_layout.py",
    "test_protocol.py",
    "test_r09_hydra_renderer_preset.py",
    "test_r09_o3de_renderer_cfg.py",
    "test_r11_cartpole_camera_direct.py",
    "test_robot_mapping.py",
    "test_scene_manifest.py",
    "test_state_publisher.py",
    "test_terrain_seed.py",
    "test_transport.py",
]


def _parse_like_simple_agent(argv: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_R11_REAL_HOST", "").strip().lower() in {"1", "true", "yes"}


def test_official_task_id_is_direct_not_manager():
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    assert TASK in gym.envs.registry
    spec = gym.spec(TASK)
    assert spec.entry_point.endswith("cartpole_direct_camera_env:CartpoleCameraEnv")
    assert "Isaac-Cartpole-Camera" in gym.envs.registry
    manager = gym.spec("Isaac-Cartpole-Camera")
    assert "ManagerBasedRLEnv" in str(manager.entry_point)
    assert manager.entry_point != spec.entry_point


def test_official_argv_resolves_o3de_rgb_and_world_offset():
    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    assert args.task == TASK
    assert args.num_envs == 1
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    camera = env_cfg.scene.tiled_camera
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.renderer_cfg.renderer_type == "o3de"
    assert camera.data_types == ["rgb"]
    assert camera.width == 96 and camera.height == 96
    assert tuple(camera.offset.pos) == (-5.0, 0.0, 2.0)
    assert tuple(camera.offset.rot) == (0.0, 0.0, 0.0, 1.0)
    assert camera.offset.convention == "world"
    assert env_cfg.frame_stack == 2
    assert env_cfg.observation_space == [3, 96, 96]
    assert env_cfg.write_image_to_file is False
    validate(env_cfg)


def test_observation_space_expands_by_frame_stack_as_in_env_init():
    """Mirror CartpoleCameraEnv.__init__ without constructing the live env."""
    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    frame_stack = max(1, env_cfg.frame_stack)
    expanded = [
        int(env_cfg.observation_space[0]) * frame_stack,
        int(env_cfg.scene.tiled_camera.height),
        int(env_cfg.scene.tiled_camera.width),
    ]
    assert frame_stack == 2
    assert expanded == [6, 96, 96]


def test_camera_frame_stack_channel_first_oldest_to_newest():
    """Close A.13 against the env's CameraFrameStack contract, not a lone HWC frame."""
    stack = CameraFrameStack(num_envs=1, device="cpu", frame_stack=2, channel_first=True)
    normalize = functools.partial(normalize_camera_image, data_type="rgb")
    # Spatially varying patterns: constant frames would be zeroed by per-channel mean subtraction.
    frame_a = torch.zeros((1, 96, 96, 3), dtype=torch.uint8)
    frame_a[:, 8:28, 16:40, 0] = 200
    frame_b = torch.zeros((1, 96, 96, 3), dtype=torch.uint8)
    frame_b[:, 52:80, 48:84, 1] = 220
    obs_a = stack(frame_a, normalize)
    assert tuple(obs_a.shape) == (1, 6, 96, 96)
    # After construction the history is filled with the current frame.
    assert torch.equal(obs_a[:, 0:3], obs_a[:, 3:6])
    obs_b = stack(frame_b, normalize)
    assert tuple(obs_b.shape) == (1, 6, 96, 96)
    # Oldest to newest along channels: frame_a then frame_b.
    assert not torch.equal(obs_b[:, 0:3], obs_b[:, 3:6])
    lone_a = normalize_camera_image(frame_a, data_type="rgb", channel_dim=-1, output_channel_dim=1)
    lone_b = normalize_camera_image(frame_b, data_type="rgb", channel_dim=-1, output_channel_dim=1)
    assert torch.allclose(obs_b[:, 0:3], lone_a)
    assert torch.allclose(obs_b[:, 3:6], lone_b)


def test_write_image_to_file_stays_false_on_official_rgb_cfg():
    from isaaclab_tasks.utils.hydra import resolve_presets

    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"o3de", "rgb"})
    assert cfg.write_image_to_file is False


def test_default_path_without_renderer_o3de_stays_on_newton():
    args, overrides = _parse_like_simple_agent(
        ["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp", "presets=rgb"]
    )
    assert "renderer=o3de" not in overrides
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    camera = env_cfg.scene.tiled_camera
    assert not isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    validate(env_cfg)


def _import_r10_fakes():
    import importlib.util

    test_dir = Path(__file__).resolve().parent
    module_path = test_dir / "test_r10_o3de_renderer.py"
    spec = importlib.util.spec_from_file_location("test_r10_o3de_renderer", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module.FakeNativeContext, module.FakeSimulation


def test_prepare_stage_without_stage_does_not_bind_or_require_sdp():
    FakeNativeContext, FakeSimulation = _import_r10_fakes()

    sim = FakeSimulation()
    renderer = O3DERenderer(O3DERendererCfg(), sim=sim, context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    assert renderer._scene_binding is None
    renderer.close()


def test_update_transforms_uses_binding_snapshot_when_pending_is_absent():
    FakeNativeContext, FakeSimulation = _import_r10_fakes()

    class _Frame:
        def __init__(self):
            self.ids = np.array([1, 2, 3], dtype=np.int64)
            self.positions = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.5]], dtype=np.float32)
            self.quaternions = np.array([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32)

    class _Binding:
        def __init__(self):
            self.calls = 0
            self.last_frame = _Frame()

        def snapshot(self, paths=None):
            self.calls += 1
            return self.last_frame

    sim = FakeSimulation(physics_step_count=4)
    ctx = FakeNativeContext()
    renderer = O3DERenderer(O3DERendererCfg(), sim=sim, context=ctx)
    renderer.prepare_stage(None, 1)
    binding = _Binding()
    renderer._scene_binding = binding
    renderer.update_transforms()
    assert binding.calls == 1
    assert ctx.transform_calls, "UpdateTransforms was not called"
    receipt = ctx.transform_calls[0]
    assert int(receipt["frame_id"]) == 4
    assert receipt["ids"] == [1, 2, 3]
    assert tuple(receipt["positions_shape"]) == (3, 3)
    assert tuple(receipt["quaternions_shape"]) == (3, 4)
    renderer.close()


# ---------------------------------------------------------------------------
# Real Native Host: official env construct + planned env.step count
# ---------------------------------------------------------------------------


def _r11_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _python() -> str:
    return str(PYTHON if PYTHON.is_file() else sys.executable)


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R11_EVIDENCE", str(R11_EVIDENCE)))


def _detect_device() -> dict:
    info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "requested_official_default": "cuda:0 (SimulationCfg default; not used as a premise)",
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        index = int(torch.cuda.current_device())
        info["device"] = f"cuda:{index}"
        info["name"] = torch.cuda.get_device_name(index)
    else:
        info["device"] = "cpu"
        info["name"] = "cpu"
    return info


def _image_stats(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu()
    flat = cpu.reshape(-1)
    values = torch.unique(flat)
    is_int = cpu.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64)
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "device": str(image.device),
        "min": (int(flat.min().item()) if is_int else float(flat.min().item())) if flat.numel() else None,
        "max": (int(flat.max().item()) if is_int else float(flat.max().item())) if flat.numel() else None,
        "unique": int(values.numel()),
        "mean": float(flat.float().mean().item()) if flat.numel() else None,
        "nonzero": int((flat != 0).sum().item()) if flat.numel() else 0,
        "constant": bool(values.numel() <= 1),
    }


def _save_ppm(path: Path, image: torch.Tensor) -> None:
    """Write an HWC rgb image from memory. This is evidence, not an observation-path write."""
    cpu = image.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    if cpu.shape[0] in (3, 4) and cpu.ndim == 3 and cpu.shape[0] < cpu.shape[-1]:
        cpu = cpu.permute(1, 2, 0)
    rgb = cpu[..., :3]
    if rgb.dtype != torch.uint8:
        rgb = (rgb.clamp(0, 1) * 255.0).to(torch.uint8)
    height, width, _ = rgb.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(rgb.contiguous().numpy().tobytes()))


def _policy_obs(obs) -> torch.Tensor:
    if isinstance(obs, dict):
        if "policy" in obs:
            return obs["policy"]
        if "obs" in obs and isinstance(obs["obs"], dict) and "policy" in obs["obs"]:
            return obs["obs"]["policy"]
    if hasattr(obs, "keys") and "policy" in obs:
        return obs["policy"]
    raise TypeError(f"cannot locate policy observation in {type(obs)}")


def _foreground_orientation(image: torch.Tensor) -> dict:
    """Qualitative side-view checks on 96x96 rgb (not the R02  higher-res pixel oracle)."""
    cpu = image.detach().cpu()
    if cpu.ndim == 4:
        cpu = cpu[0]
    if cpu.dtype != torch.uint8:
        cpu = (cpu.clamp(0, 1) * 255.0).to(torch.uint8)
    rgb = cpu[..., :3].float()
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Sky/background in the R10 cartpole captures is typically very dark or a
    # smooth gradient; treat mid-bright pixels as foreground structure.
    mask = luma > 40.0
    ys, xs = torch.nonzero(mask, as_tuple=True)
    height, width = luma.shape
    if ys.numel() == 0:
        return {"foreground_pixels": 0, "has_structure": False}
    cx = float(xs.float().mean().item())
    cy = float(ys.float().mean().item())
    left = int(mask[:, : width // 2].sum().item())
    right = int(mask[:, width // 2 :].sum().item())
    top = int(mask[: height // 2].sum().item())
    bottom = int(mask[height // 2 :].sum().item())
    return {
        "foreground_pixels": int(mask.sum().item()),
        "has_structure": True,
        "centroid_uv": [cx, cy],
        "left_pixels": left,
        "right_pixels": right,
        "top_pixels": top,
        "bottom_pixels": bottom,
        "centered_horizontally": abs(cx - (width - 1) / 2.0) < width * 0.35,
        "extends_upward": top > 0 and bottom > 0,
    }


def run_real_host_official_env(evidence: Path, log_path: Path) -> dict:
    """Construct the official Direct task and run PLANNED_ENV_STEPS env.step calls."""
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation

    from isaaclab_o3de.native import ensure_curated_deps, load_native

    result = {
        "ok": False,
        "case": "official_env",
        "pid": os.getpid(),
        "task": TASK,
        "argv": RGB_ARGV,
        "planned_env_steps": PLANNED_ENV_STEPS,
        "planned_env_steps_reason": (
            "frame_stack=2 needs >=2 steps after reset; 12 steps = 0.2 s at "
            "step_dt=1/60 with a +100 N cart action to prove non-constant rgb "
            "and record orientation at steps 0/1/2/12"
        ),
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "used_sim_step_during_tick_wait": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
        "delivered_depth": False,
        "used_manager_task": False,
        "used_newton_renderer": False,
        "write_image_to_file": None,
        "observation_path_disk_writes": 0,
    }
    device_info = _detect_device()
    result["device"] = device_info
    _r11_log(log_path, f"detected device={device_info}")

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    args, overrides = _parse_like_simple_agent(RGB_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = 42
    env_cfg.write_image_to_file = False
    # Use the machine's actual device. Do not require the official-test literal cuda:0.
    env_cfg.sim.device = device_info["device"]
    result["write_image_to_file"] = bool(env_cfg.write_image_to_file)
    result["resolved_renderer_type"] = type(env_cfg.scene.tiled_camera.renderer_cfg).__name__
    result["resolved_data_types"] = list(env_cfg.scene.tiled_camera.data_types)
    if not isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg):
        raise RuntimeError(f"renderer did not resolve to O3DERendererCfg: {type(env_cfg.scene.tiled_camera.renderer_cfg)}")
    if env_cfg.scene.tiled_camera.data_types != ["rgb"]:
        raise RuntimeError(f"expected rgb only, got {env_cfg.scene.tiled_camera.data_types}")
    validate(env_cfg)

    evidence_images = evidence / "orientation_from_memory"
    evidence_images.mkdir(parents=True, exist_ok=True)
    cwd_before = set(Path.cwd().glob("cartpole_*.png"))

    snapshots: dict[str, dict] = {}
    env = None
    step_wrapper_installed = False

    def _capture(tag: str, env_obj, obs, renderer) -> dict:
        camera = env_obj.unwrapped.scene["tiled_camera"]
        rgb = camera.data.output["rgb"].torch
        policy = _policy_obs(obs)
        pose_info = None
        render_data = getattr(renderer, "_render_data_objects", None)
        if render_data:
            infos = getattr(render_data[0], "last_pose_info", None)
            if infos:
                pose_info = infos[0]
        offset = camera.cfg.offset
        record = {
            "tag": tag,
            "policy_obs_shape": list(policy.shape),
            "policy_obs_dtype": str(policy.dtype),
            "policy_obs_device": str(policy.device),
            "camera_rgb_stats": _image_stats(rgb),
            "policy_obs_stats": _image_stats(policy),
            "stack_halves_equal": bool(torch.allclose(policy[:, 0:3], policy[:, 3:6], atol=1e-6))
            if policy.ndim == 4 and policy.shape[1] == 6
            else None,
            "camera_offset": {
                "pos": list(offset.pos),
                "rot": list(offset.rot),
                "convention": offset.convention,
            },
            "pose_info": pose_info,
            "orientation": _foreground_orientation(rgb),
            "joint_pos": env_obj.unwrapped.joint_pos.detach().cpu().tolist(),
        }
        _save_ppm(evidence_images / f"{tag}_camera_rgb.ppm", rgb)
        snapshots[tag] = record
        _r11_log(log_path, f"{tag} " + json.dumps(record, default=str))
        return record

    try:
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            spec = getattr(unwrapped, "spec", None) or getattr(env, "spec", None)
            if spec is not None:
                result["gym_id"] = getattr(spec, "id", None)
            result["gym_task_arg"] = args.task
            result["num_envs"] = int(unwrapped.num_envs)
            result["sim_device"] = str(unwrapped.sim.device)
            result["env_device"] = str(unwrapped.device)
            result["step_dt"] = float(unwrapped.step_dt)
            result["frame_stack"] = int(unwrapped.cfg.frame_stack)
            result["observation_space_cfg"] = list(unwrapped.cfg.observation_space)
            result["gym_observation_space"] = str(env.observation_space)

            camera = unwrapped.scene["tiled_camera"]
            renderer = camera._renderer
            if not isinstance(renderer, O3DERenderer):
                raise RuntimeError(f"camera renderer is {type(renderer)}, not O3DERenderer")
            result["used_newton_renderer"] = type(camera.cfg.renderer_cfg).__name__ == "NewtonWarpRendererCfg"
            result["supported_output_types"] = list(renderer.supported_output_types().keys())
            # R13 delivers depth as a supported kind. This rgb-only official case
            # must still not write a depth buffer onto camera.data.
            result["delivered_depth"] = "depth" in camera.data.output or "depth" in (camera.data.info or {})
            if result["delivered_depth"]:
                raise RuntimeError("rgb official path wrote a depth buffer")

            original_step = unwrapped.sim.step
            tick_wait_step_calls = {"count": 0}

            def _guarded_step(*a, **k):
                tick_wait_step_calls["count"] += 1
                return original_step(*a, **k)

            unwrapped.sim.step = _guarded_step  # type: ignore[method-assign]
            step_wrapper_installed = True

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_reset", env, reset_obs, renderer)

            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device)
            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    step_out = env.step(action)
                obs = step_out[0] if isinstance(step_out, tuple) else step_out
                if step_i in {1, 2, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}", env, obs, renderer)

            result["completed_env_steps"] = PLANNED_ENV_STEPS
            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
            result["sim_step_calls_via_wrapper"] = tick_wait_step_calls["count"]
            # Official env.step *does* call sim.step to advance physics. The
            # red line is that Tick-wait for readback must not call sim.step.
            # O3DERenderer.render already fail-closes if it would. We record
            # the wrapper count (physics steps) and the renderer's own flag.
            result["renderer_tick_used_sim_step"] = bool(getattr(renderer, "_used_sim_step", False))
            result["scene_generation"] = (
                int(renderer._context.scene_generation)
                if getattr(renderer, "_context", None) is not None
                and getattr(renderer._context, "scene_generation", None) is not None
                else None
            )
            result["mapped_objects"] = (
                len(renderer._scene_binding.paths) if getattr(renderer, "_scene_binding", None) is not None else 0
            )
            result["scene_load_ticks"] = int(getattr(renderer, "_scene_load_ticks", 0))
            result["native_create_count"] = (
                int(renderer._context.native_create_count)
                if getattr(renderer, "_context", None) is not None
                and hasattr(renderer._context, "native_create_count")
                else None
            )

            cwd_after = set(Path.cwd().glob("cartpole_*.png"))
            result["observation_path_disk_writes"] = len(cwd_after - cwd_before)
            result["snapshots"] = snapshots

            reset_rgb = snapshots["step_00_reset"]["camera_rgb_stats"]
            last_rgb = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]["camera_rgb_stats"]
            reset_policy = snapshots["step_00_reset"]
            step2 = snapshots["step_02"]
            gates = {
                "constructed_official_direct_task": args.task == TASK and unwrapped.num_envs == 1,
                "renderer_is_o3de": isinstance(renderer, O3DERenderer),
                "not_newton_renderer": not result["used_newton_renderer"],
                "not_manager_task": args.task != "Isaac-Cartpole-Camera",
                "obs_shape_is_stacked_chw": snapshots["step_00_reset"]["policy_obs_shape"] == [1, 6, 96, 96],
                "cfg_observation_space_expanded": list(unwrapped.cfg.observation_space) == [6, 96, 96],
                "frame_stack_is_2": int(unwrapped.cfg.frame_stack) == 2,
                "reset_stack_halves_equal": bool(reset_policy["stack_halves_equal"]),
                "step2_stack_halves_differ_or_motion": step2["stack_halves_equal"] is False
                or last_rgb["constant"] is False,
                "camera_rgb_shape_hwc": reset_rgb["shape"] == [1, 96, 96, 3],
                "camera_rgb_not_constant_reset": reset_rgb["constant"] is False,
                "camera_rgb_not_constant_final": last_rgb["constant"] is False,
                "rgb_changed_across_steps": reset_rgb != last_rgb,
                "convention_world": snapshots["step_00_reset"]["camera_offset"]["convention"] == "world",
                "offset_matches_official": snapshots["step_00_reset"]["camera_offset"]["pos"] == [-5.0, 0.0, 2.0]
                and snapshots["step_00_reset"]["camera_offset"]["rot"] == [0.0, 0.0, 0.0, 1.0],
                "pose_info_world_if_present": (
                    pose_is_world(snapshots["step_00_reset"]["pose_info"])
                ),
                "orientation_has_structure": snapshots["step_00_reset"]["orientation"].get("has_structure") is True,
                "write_image_to_file_false": env_cfg.write_image_to_file is False,
                "zero_observation_path_disk_writes": result["observation_path_disk_writes"] == 0,
                "zero_request_frame_capture": result["request_frame_capture_calls"] == 0,
                "no_depth_claimed": result["delivered_depth"] is False,
                "single_create": result["native_create_count"] in (1, None) or result["native_create_count"] == 1,
            }
            result["gates"] = gates
            if not all(gates.values()):
                failed = {k: v for k, v in gates.items() if not v}
                raise RuntimeError(f"R11 official-env gates failed: {failed}")
            result["ok"] = True
            _r11_log(log_path, "official_env ok " + json.dumps({"gates": gates}, default=str))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r11_log(log_path, f"env.close: {type(exc).__name__}: {exc}")
    _write_json(evidence / "official_env_result.json", result)
    return result


def pose_is_world(pose_info: dict | None) -> bool:
    if pose_info is None:
        # Host may omit the dict; offset/convention on the official camera cfg
        # is still recorded. Treat missing pose_info as a soft pass only when
        # the camera cfg convention was already world (checked separately).
        return True
    convention = pose_info.get("input_convention")
    quat_name = pose_info.get("input_quat_name")
    return convention in (None, "world") and quat_name in (None, "quat_w_world")


def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict:
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["ISAACLAB_R11_EVIDENCE"] = str(evidence)
    env.pop("ISAACLAB_R11_REAL_HOST", None)
    cmd = [_python(), str(Path(__file__).resolve()), "--case", case]
    _r11_log(log_path, f"spawn {case} cmd={cmd}")
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=CASE_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "case": case,
            "timeout": True,
            "timeout_message": f"{case} timed out after {CASE_TIMEOUT_SEC}s",
            "stdout_tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        }
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    (evidence / f"{case}_stdout.log").write_text(stdout, encoding="utf-8")
    (evidence / f"{case}_stderr.log").write_text(stderr, encoding="utf-8")
    payload = {
        "ok": completed.returncode == 0,
        "case": case,
        "exit": completed.returncode,
        "timeout": False,
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
    }
    result_path = evidence / "official_env_result.json"
    if result_path.is_file():
        try:
            payload["result"] = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload["result_error"] = "official_env_result.json was not valid JSON"
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("official_env", "all"), default="all")
    args = parser.parse_args(argv)
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r11.log"
    if args.case == "official_env":
        result = run_real_host_official_env(evidence, log_path)
        return 0 if result.get("ok") else 1
    # Orchestrator: kitless first, then one real-host process. Do not rerun on failure.
    summary = {"ok": False, "n02_resource_release_gap_open": True, "phase1_complete": False}
    _r11_log(log_path, "orchestrator start")
    kitless_dir = Path(__file__).resolve().parent
    kitless_args = [
        _python(),
        "-m",
        "pytest",
        *[str(kitless_dir / name) for name in KITLESS_TESTS],
        "-q",
        "--tb=short",
        "-m",
        "kitless",
    ]
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env.pop("ISAACLAB_R11_REAL_HOST", None)
    kitless = subprocess.run(kitless_args, cwd=str(kitless_dir), env=env, capture_output=True, text=True, timeout=600)
    (evidence / "kitless_unit_stdout.log").write_text(kitless.stdout or "", encoding="utf-8")
    (evidence / "kitless_unit_stderr.log").write_text(kitless.stderr or "", encoding="utf-8")
    summary["kitless"] = {
        "exit": kitless.returncode,
        "stdout_tail": (kitless.stdout or "")[-4000:],
        "stderr_tail": (kitless.stderr or "")[-4000:],
    }
    _r11_log(log_path, f"kitless exit={kitless.returncode}")
    if kitless.returncode != 0:
        _write_json(evidence / "r11_result.json", summary)
        raise RuntimeError("R11 kitless unit tests failed; stopping before the real-Host case")
    official = _run_case_subprocess("official_env", evidence, log_path)
    summary["official_env"] = official
    if not official.get("ok"):
        _write_json(evidence / "r11_result.json", summary)
        raise RuntimeError(
            "R11 official-env real-Host case failed; stopping the batch: "
            f"exit={official.get('exit')} {official.get('timeout_message') or official.get('stderr_tail')}"
        )
    summary["ok"] = True
    _write_json(evidence / "r11_result.json", summary)
    _r11_log(log_path, "orchestrator ok")
    return 0


@pytest.mark.skipif(not _real_host_requested(), reason="Real Host only: set ISAACLAB_R11_REAL_HOST=1")
def test_real_host_official_env_stacked_obs_and_orientation():
    evidence = _case_evidence()
    log_path = evidence / "r11.log"
    payload = _run_case_subprocess("official_env", evidence, log_path)
    if not payload.get("ok"):
        pytest.fail(
            "real-Host official env failed; stopping the batch: "
            f"exit={payload.get('exit')} {payload.get('timeout_message') or payload.get('stderr_tail')}"
        )
    result = payload.get("result") or {}
    gates = result.get("gates") or {}
    assert gates.get("obs_shape_is_stacked_chw") is True
    assert gates.get("camera_rgb_not_constant_final") is True
    assert gates.get("convention_world") is True


if __name__ == "__main__":
    raise SystemExit(main())
