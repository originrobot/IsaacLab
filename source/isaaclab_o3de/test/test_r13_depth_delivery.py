# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R13 / PTC-39: deliver depth / distance_to_image_plane and clipping sentinels.

Kitless tests below never start a Native Host. The real-Host official path is
invoked as ``python test_r13_depth_delivery.py --case official_env`` in a fresh
process (no same-process Close then Create; no second Atom Host).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.renderers import RenderBufferKind
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import (
    OFFSCREEN_AOV_DEPTH_LINEAR,
    O3DERendererError,
    apply_depth_clipping_behavior,
    unpack_depth_linear_r32,
)
from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.utils import resolve_presets, resolve_task_config, setup_preset_cli

from isaaclab.app import add_launcher_args
from isaaclab.utils import validate

from test_r10_o3de_renderer import (  # noqa: E402
    FakeCameraData,
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _frame,
    _intrinsics,
    _make_renderer,
    _orientations,
    _outputs,
    _positions,
    _spec,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

TASK = "Isaac-Cartpole-Camera-Direct"
DEPTH_ARGV = [
    "--task",
    TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=depth",
]
# 12 env.step calls after reset. See PLAN.md: covers frame_stack=2, 0.2 s of
# motion at step_dt=1/60, and sentinel / range snapshots at steps 0/1/2/12.
PLANNED_ENV_STEPS = 12
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
R13_EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r13_depth_delivery_20261127")
CASE_TIMEOUT_SEC = 1200
NEAR, FAR = 0.1, 20.0
EPS = 1.0e-3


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
    return os.environ.get("ISAACLAB_R13_REAL_HOST", "").strip().lower() in {"1", "true", "yes"}


def _synthetic_raw(*, height: int = 8, width: int = 8, far: float = FAR, hit: float = 4.9) -> np.ndarray:
    raw = np.full((height, width), far, dtype=np.float32)
    raw[2:6, 2:6] = np.float32(hit)
    return raw


# ---------------------------------------------------------------------------
# Kitless: clipping formula, aliases, fail-closed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("behavior", "miss_value"),
    [
        ("none", np.inf),
        ("zero", 0.0),
        ("max", FAR),
    ],
)
def test_clipping_behavior_on_synthetic_buffer(behavior, miss_value):
    raw = _synthetic_raw()
    converted = apply_depth_clipping_behavior(raw, near=NEAR, far=FAR, behavior=behavior)
    assert converted.dtype == np.float32
    assert converted.shape == raw.shape
    hits = raw < (FAR - EPS)
    misses = ~hits
    np.testing.assert_array_equal(converted[hits], raw[hits])
    if behavior == "none":
        assert np.isposinf(converted[misses]).all()
    else:
        np.testing.assert_allclose(converted[misses], miss_value, atol=0, rtol=0)
    # Hit pixels must not be rewritten to the Newton-style 0.0 default.
    assert not np.allclose(converted[hits], 0.0)


def test_default_behavior_is_none_plus_inf_not_zero():
    cfg = O3DERendererCfg()
    assert cfg.depth_clipping_behavior == "none"
    raw = _synthetic_raw()
    converted = apply_depth_clipping_behavior(
        raw, near=NEAR, far=FAR, behavior=cfg.depth_clipping_behavior
    )
    assert np.isposinf(converted[raw >= (FAR - EPS)]).all()
    assert np.isfinite(converted[raw < (FAR - EPS)]).all()


def test_robust_sentinel_uses_far_minus_eps():
    raw = _synthetic_raw()
    raw[0, 0] = np.float32(FAR - 5.0e-4)  # within 1e-3 of far: miss
    raw[0, 1] = np.float32(FAR - 2.0e-3)  # outside eps: hit
    converted = apply_depth_clipping_behavior(raw, near=NEAR, far=FAR, behavior="none")
    assert np.isposinf(converted[0, 0])
    assert converted[0, 1] == np.float32(FAR - 2.0e-3)


def test_depth_and_distance_to_image_plane_are_the_same_buffer():
    renderer, render_data, _outputs_unused, sim, context, spec = _make_renderer(
        data_types=["depth", "distance_to_image_plane"]
    )
    depth = render_data.output_data["depth"]
    plane = render_data.output_data["distance_to_image_plane"]
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([7]))
    pos = _positions([(-5.0, 0.0, 2.0)])
    quat = _orientations([(0.0, 0.0, 0.0, 1.0)])
    k = _intrinsics(80.0, 80.0, 48.0, 48.0)
    renderer.update_camera(render_data, pos, quat, k)
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)
    depth_np = depth.torch.detach().cpu().numpy()
    plane_np = plane.torch.detach().cpu().numpy()
    assert depth_np.shape == (1, 96, 96, 1)
    assert depth_np.dtype == np.float32
    np.testing.assert_array_equal(depth_np, plane_np)
    assert np.isposinf(depth_np).any()
    finite = np.isfinite(depth_np)
    assert finite.any()
    assert ((depth_np[finite] >= NEAR) & (depth_np[finite] < FAR)).all()
    submits = [call["aov"] for call in context.submit_calls]
    assert submits == [OFFSCREEN_AOV_DEPTH_LINEAR]
    renderer.close()


def test_unpack_r32_respects_row_pitch():
    width, height = 4, 3
    tight = np.arange(width * height, dtype=np.float32).reshape(height, width)
    pitch = 8 * 4  # 8 floats of padding per row
    buf = bytearray(pitch * height)
    for y in range(height):
        buf[y * pitch : y * pitch + width * 4] = tight[y].tobytes()
    unpacked = unpack_depth_linear_r32(bytes(buf), width, height, bytes_per_row=pitch)
    np.testing.assert_array_equal(unpacked, tight)


def test_apply_clipping_fail_closed_on_nan_and_inf_and_illegal_args():
    raw = _synthetic_raw()
    with_nan = raw.copy()
    with_nan[0, 0] = np.nan
    with pytest.raises(O3DERendererError, match="unrecognizable / illegal sentinel"):
        apply_depth_clipping_behavior(with_nan, near=NEAR, far=FAR, behavior="none")
    with_inf = raw.copy()
    with_inf[0, 0] = np.inf
    with pytest.raises(O3DERendererError, match="unrecognizable / illegal sentinel"):
        apply_depth_clipping_behavior(with_inf, near=NEAR, far=FAR, behavior="none")
    with pytest.raises(O3DERendererError, match="invalid depth_clipping_behavior"):
        apply_depth_clipping_behavior(raw, near=NEAR, far=FAR, behavior="newton_zero")
    with pytest.raises(O3DERendererError, match="invalid clipping_range"):
        apply_depth_clipping_behavior(raw, near=0.0, far=FAR, behavior="none")
    with pytest.raises(O3DERendererError, match="invalid clipping_range"):
        apply_depth_clipping_behavior(raw, near=20.0, far=0.1, behavior="none")
    with pytest.raises(O3DERendererError, match="dtype must be float32"):
        apply_depth_clipping_behavior(raw.astype(np.float64), near=NEAR, far=FAR, behavior="none")


def test_unpack_fail_closed_on_short_buffer():
    with pytest.raises(O3DERendererError, match="smaller than declared"):
        unpack_depth_linear_r32(b"\x00\x00", 96, 96)


def test_bad_depth_format_is_fail_closed_and_does_not_fill_zeros():
    renderer, render_data, outputs, sim, context, spec = _make_renderer(data_types=["depth"])
    dest = outputs["depth"].torch.clone()
    assert torch.count_nonzero(dest) == 0

    class _BadFormat(FakeNativeContext):
        def _maybe_complete(self) -> None:  # noqa: D401
            super()._maybe_complete()
            for payload in self._completed.values():
                if int(payload.get("aov") or 0) == OFFSCREEN_AOV_DEPTH_LINEAR:
                    payload["format"] = "R8G8B8A8_UNORM"
                    payload["channels"] = 4

    bad = _BadFormat()
    renderer.close()
    renderer, render_data, outputs, sim, context, spec = _make_renderer(
        data_types=["depth"], context=bad
    )
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([7]))
    renderer.update_camera(
        render_data,
        _positions([(-5.0, 0.0, 2.0)]),
        _orientations([(0.0, 0.0, 0.0, 1.0)]),
        _intrinsics(80.0, 80.0, 48.0, 48.0),
    )
    with pytest.raises(O3DERendererError, match="1ch float32|R32_FLOAT"):
        renderer.render(render_data)
    # Destination was never published (still the Camera-owned zero buffer).
    np.testing.assert_array_equal(outputs["depth"].torch.detach().cpu().numpy(), dest.numpy())
    renderer.close()


def test_size_mismatch_is_fail_closed():
    class _BadSize(FakeNativeContext):
        def _maybe_complete(self) -> None:
            super()._maybe_complete()
            for payload in self._completed.values():
                if int(payload.get("aov") or 0) == OFFSCREEN_AOV_DEPTH_LINEAR:
                    payload["width"] = 32
                    payload["height"] = 32

    renderer, render_data, outputs, sim, context, spec = _make_renderer(
        data_types=["depth"], context=_BadSize()
    )
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([7]))
    renderer.update_camera(
        render_data,
        _positions([(-5.0, 0.0, 2.0)]),
        _orientations([(0.0, 0.0, 0.0, 1.0)]),
        _intrinsics(80.0, 80.0, 48.0, 48.0),
    )
    with pytest.raises(O3DERendererError, match="does not match offscreen view"):
        renderer.render(render_data)
    renderer.close()


@pytest.mark.parametrize("kind", ["albedo", "normals", "instance_id_segmentation_fast"])
def test_undeclared_kinds_remain_fail_closed(kind: str):
    camera = _camera_cfg(data_types=[kind])
    assert list(camera.data_types) == [kind]
    with pytest.raises(ValueError, match="only supports data types"):
        camera.validate_config()
    assert list(camera.data_types) == [kind]
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    with pytest.raises(O3DERendererError, match="unsupported types"):
        renderer.create_render_data(_spec(camera))
    assert kind not in {str(k) for k in renderer.supported_output_types()}
    renderer.close()


def test_supported_output_types_include_depth_aliases_only():
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    assert RenderBufferKind.DEPTH in supported
    assert RenderBufferKind.DISTANCE_TO_IMAGE_PLANE in supported
    assert supported[RenderBufferKind.DEPTH].channels == 1
    assert supported[RenderBufferKind.DEPTH].dtype is wp.float32
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].channels == 1
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].dtype is wp.float32
    assert RenderBufferKind.ALBEDO not in supported


def test_official_argv_resolves_o3de_depth():
    args, overrides = _parse_like_simple_agent(DEPTH_ARGV)
    assert args.task == TASK
    assert args.num_envs == 1
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    camera = env_cfg.scene.tiled_camera
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.data_types == ["depth"]
    assert camera.width == 96 and camera.height == 96
    assert tuple(camera.spawn.clipping_range) == (NEAR, FAR)
    assert camera.renderer_cfg.depth_clipping_behavior == "none"
    assert env_cfg.frame_stack == 2
    assert env_cfg.observation_space == [1, 96, 96]
    assert env_cfg.write_image_to_file is False
    validate(env_cfg)
    expanded = [
        int(env_cfg.observation_space[0]) * max(1, env_cfg.frame_stack),
        int(camera.height),
        int(camera.width),
    ]
    assert expanded == [2, 96, 96]


def test_default_path_without_renderer_o3de_stays_on_newton():
    args, overrides = _parse_like_simple_agent(
        ["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp", "presets=depth"]
    )
    assert "renderer=o3de" not in overrides
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    camera = env_cfg.scene.tiled_camera
    assert not isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    assert camera.data_types == ["depth"]
    validate(env_cfg)


def test_zero_and_max_behaviors_through_renderer():
    for behavior, miss in (("zero", 0.0), ("max", FAR)):
        camera = _camera_cfg(data_types=["depth"], renderer_cfg=O3DERendererCfg(depth_clipping_behavior=behavior))
        renderer, render_data, outputs, sim, context, spec = _make_renderer(
            data_types=["depth"], cfg=camera.renderer_cfg, camera_cfg=camera
        )
        camera_data = FakeCameraData()
        renderer.prepare_capture(render_data, camera_data, _frame([7]))
        renderer.update_camera(
            render_data,
            _positions([(-5.0, 0.0, 2.0)]),
            _orientations([(0.0, 0.0, 0.0, 1.0)]),
            _intrinsics(80.0, 80.0, 48.0, 48.0),
        )
        renderer.render(render_data)
        renderer.read_output(render_data, camera_data)
        array = outputs["depth"].torch.detach().cpu().numpy()
        finite = np.isfinite(array)
        if behavior == "zero":
            assert (array[~np.isclose(array, 4.9)] == 0.0).all() or (array == 0.0).any()
            assert not np.isinf(array).any()
        else:
            assert ((array == np.float32(FAR)) | np.isclose(array, 4.9)).all()
            assert not np.isinf(array).any()
        assert finite.any()
        renderer.close()


# ---------------------------------------------------------------------------
# Real Native Host: official env construct + planned env.step count
# ---------------------------------------------------------------------------
def _r13_log(path: Path, message: str) -> None:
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
    return Path(os.environ.get("ISAACLAB_R13_EVIDENCE", str(R13_EVIDENCE)))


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


def _depth_stats(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu().float()
    flat = cpu.reshape(-1)
    finite = torch.isfinite(flat)
    posinf = torch.isposinf(flat)
    neginf = torch.isneginf(flat)
    nan = torch.isnan(flat)
    finite_vals = flat[finite]
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "device": str(image.device),
        "count": int(flat.numel()),
        "finite_count": int(finite.sum().item()),
        "posinf_count": int(posinf.sum().item()),
        "neginf_count": int(neginf.sum().item()),
        "nan_count": int(nan.sum().item()),
        "finite_min": float(finite_vals.min().item()) if finite_vals.numel() else None,
        "finite_max": float(finite_vals.max().item()) if finite_vals.numel() else None,
        "finite_mean": float(finite_vals.mean().item()) if finite_vals.numel() else None,
        "unique_finite": int(torch.unique(finite_vals).numel()) if finite_vals.numel() else 0,
        "constant_finite": bool(finite_vals.numel() > 0 and torch.unique(finite_vals).numel() <= 1),
    }


def _policy_stats(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu().float()
    flat = cpu.reshape(-1)
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "device": str(image.device),
        "min": float(flat.min().item()) if flat.numel() else None,
        "max": float(flat.max().item()) if flat.numel() else None,
        "mean": float(flat.mean().item()) if flat.numel() else None,
    }


def _save_depth_ppm(path: Path, image: torch.Tensor) -> None:
    """Write a false-color depth image from memory. Evidence only, not an observation-path write."""
    cpu = image.detach().cpu().float()
    if cpu.ndim == 4:
        cpu = cpu[0]
    if cpu.ndim == 3:
        cpu = cpu[..., 0] if cpu.shape[-1] == 1 else cpu[0]
    finite = torch.isfinite(cpu)
    vis = torch.zeros((*cpu.shape, 3), dtype=torch.uint8)
    if finite.any():
        vals = cpu[finite]
        lo = float(vals.min().item())
        hi = float(vals.max().item())
        span = max(hi - lo, 1.0e-6)
        norm = ((cpu - lo) / span).clamp(0.0, 1.0)
        scaled = (norm * 255.0).to(torch.uint8)
        vis[..., 0] = scaled
        vis[..., 1] = scaled
        vis[..., 2] = scaled
        vis[~finite] = torch.tensor([0, 0, 80], dtype=torch.uint8)
    height, width, _ = vis.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(vis.contiguous().numpy().tobytes()))


def _policy_obs(obs) -> torch.Tensor:
    if isinstance(obs, dict):
        if "policy" in obs:
            return obs["policy"]
        if "obs" in obs and isinstance(obs["obs"], dict) and "policy" in obs["obs"]:
            return obs["obs"]["policy"]
    if hasattr(obs, "keys") and "policy" in obs:
        return obs["policy"]
    raise TypeError(f"cannot locate policy observation in {type(obs)}")


def _residual_atom_processes() -> list[dict]:
    try:
        import psutil
    except ImportError:
        return []
    names = {"atom", "editor", "o3de", "nativehost", "isaaclabbridge"}
    found = []
    for proc in psutil.process_iter(["pid", "name", "exe"]):
        label = (proc.info.get("name") or "") + " " + (proc.info.get("exe") or "")
        if any(token in label.lower() for token in names):
            found.append({"pid": proc.info.get("pid"), "name": proc.info.get("name"), "exe": proc.info.get("exe")})
    return found


def run_real_host_official_env(evidence: Path, log_path: Path) -> dict:
    """Construct the official Direct depth task and run PLANNED_ENV_STEPS env.step calls."""
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation

    from isaaclab_o3de.native import ensure_curated_deps, load_native

    result = {
        "ok": False,
        "case": "official_env_depth",
        "pid": os.getpid(),
        "task": TASK,
        "argv": DEPTH_ARGV,
        "planned_env_steps": PLANNED_ENV_STEPS,
        "planned_env_steps_reason": (
            "frame_stack=2 needs >=2 steps after reset; 12 steps = 0.2 s at "
            "step_dt=1/60 with a +100 N cart action to prove non-constant depth, "
            "real +inf background / finite hits, and record snapshots at 0/1/2/12"
        ),
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "phase1b_r14_started": False,
        "claimed_zero_copy": False,
        "claimed_distance_to_camera": True,
        "used_request_frame_capture": False,
        "write_image_to_file": None,
        "observation_path_disk_writes": 0,
        "o3de_repo_changed": False,
        "pyd_rebuilt": False,
    }
    residuals = _residual_atom_processes()
    result["residuals_before"] = residuals
    if residuals:
        raise RuntimeError(f"refusing to start a second Atom Host; residuals={residuals}")

    device_info = _detect_device()
    result["device"] = device_info
    _r13_log(log_path, f"detected device={device_info}")

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    args, overrides = _parse_like_simple_agent(DEPTH_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = 42
    env_cfg.write_image_to_file = False
    env_cfg.sim.device = device_info["device"]
    result["write_image_to_file"] = bool(env_cfg.write_image_to_file)
    result["resolved_renderer_type"] = type(env_cfg.scene.tiled_camera.renderer_cfg).__name__
    result["resolved_data_types"] = list(env_cfg.scene.tiled_camera.data_types)
    result["depth_clipping_behavior"] = env_cfg.scene.tiled_camera.renderer_cfg.depth_clipping_behavior
    result["clipping_range"] = list(env_cfg.scene.tiled_camera.spawn.clipping_range)
    if not isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg):
        raise RuntimeError(f"renderer did not resolve to O3DERendererCfg: {type(env_cfg.scene.tiled_camera.renderer_cfg)}")
    if env_cfg.scene.tiled_camera.data_types != ["depth"]:
        raise RuntimeError(f"expected depth only, got {env_cfg.scene.tiled_camera.data_types}")
    if env_cfg.scene.tiled_camera.renderer_cfg.depth_clipping_behavior != "none":
        raise RuntimeError("official depth path must keep default depth_clipping_behavior='none'")
    validate(env_cfg)

    evidence_images = evidence / "depth_from_memory"
    evidence_images.mkdir(parents=True, exist_ok=True)
    cwd_before = set(Path.cwd().glob("cartpole_*.png"))

    snapshots: dict[str, dict] = {}
    env = None

    def _capture(tag: str, env_obj, obs, renderer) -> dict:
        camera = env_obj.unwrapped.scene["tiled_camera"]
        depth = camera.data.output["depth"].torch
        policy = _policy_obs(obs)
        record = {
            "tag": tag,
            "policy_obs_shape": list(policy.shape),
            "policy_obs_dtype": str(policy.dtype),
            "policy_obs_device": str(policy.device),
            "camera_depth_stats": _depth_stats(depth),
            "policy_obs_stats": _policy_stats(policy),
            "stack_halves_equal": bool(torch.allclose(policy[:, 0:1], policy[:, 1:2], atol=1e-6, equal_nan=True))
            if policy.ndim == 4 and policy.shape[1] == 2
            else None,
            "camera_offset": {
                "pos": list(camera.cfg.offset.pos),
                "rot": list(camera.cfg.offset.rot),
                "convention": camera.cfg.offset.convention,
            },
            "joint_pos": env_obj.unwrapped.joint_pos.detach().cpu().tolist(),
        }
        _save_depth_ppm(evidence_images / f"{tag}_camera_depth.ppm", depth)
        snapshots[tag] = record
        _r13_log(log_path, f"{tag} " + json.dumps(record, default=str))
        return record

    try:
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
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
            result["supported_output_types"] = [str(k) for k in renderer.supported_output_types()]
            if "distance_to_camera" not in result["supported_output_types"]:
                raise RuntimeError("distance_to_camera must remain declared after A.2 formula close")

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_reset", env, reset_obs, renderer)

            action = torch.ones((unwrapped.num_envs, *unwrapped.action_space.shape[1:]), device=unwrapped.device)
            last_depth = camera.data.output["depth"].torch.detach().cpu().clone()
            changed = False
            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    step_out = env.step(action)
                obs = step_out[0] if isinstance(step_out, tuple) else step_out
                current = camera.data.output["depth"].torch.detach().cpu()
                if not torch.equal(current, last_depth):
                    changed = True
                last_depth = current.clone()
                if step_i in {1, 2, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}", env, obs, renderer)

            result["completed_env_steps"] = PLANNED_ENV_STEPS
            result["depth_changed_across_steps"] = bool(changed)
            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
            result["renderer_tick_used_sim_step"] = bool(getattr(renderer, "_used_sim_step", False))
            result["scene_generation"] = (
                int(renderer._context.scene_generation)
                if getattr(renderer, "_context", None) is not None
                and getattr(renderer._context, "scene_generation", None) is not None
                else None
            )
            result["native_create_count"] = (
                int(renderer._context.native_create_count)
                if getattr(renderer, "_context", None) is not None
                and hasattr(renderer._context, "native_create_count")
                else None
            )

            cwd_after = set(Path.cwd().glob("cartpole_*.png"))
            result["observation_path_disk_writes"] = len(cwd_after - cwd_before)
            result["snapshots"] = snapshots

            reset_depth = snapshots["step_00_reset"]["camera_depth_stats"]
            last = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]["camera_depth_stats"]
            reset_policy = snapshots["step_00_reset"]
            step2 = snapshots["step_02"]
            gates = {
                "constructed_official_direct_task": args.task == TASK and unwrapped.num_envs == 1,
                "renderer_is_o3de": isinstance(renderer, O3DERenderer),
                "data_type_is_depth": list(camera.cfg.data_types) == ["depth"],
                "depth_dtype_float32": "float32" in str(reset_depth["dtype"]),
                "camera_depth_shape_hwc": reset_depth["shape"] == [1, 96, 96, 1],
                "obs_shape_is_stacked_chw": snapshots["step_00_reset"]["policy_obs_shape"] == [1, 2, 96, 96],
                "cfg_observation_space_expanded": list(unwrapped.cfg.observation_space) == [2, 96, 96],
                "frame_stack_is_2": int(unwrapped.cfg.frame_stack) == 2,
                "reset_stack_halves_equal": bool(reset_policy["stack_halves_equal"]),
                "step2_stack_halves_differ_or_motion": step2["stack_halves_equal"] is False or changed,
                "has_plus_inf_background": reset_depth["posinf_count"] > 0 and last["posinf_count"] > 0,
                "has_finite_hits": reset_depth["finite_count"] > 0 and last["finite_count"] > 0,
                "no_nan_in_depth": reset_depth["nan_count"] == 0 and last["nan_count"] == 0,
                "no_neginf_in_depth": reset_depth["neginf_count"] == 0 and last["neginf_count"] == 0,
                "hits_within_clipping_range": (
                    reset_depth["finite_min"] is not None
                    and last["finite_min"] is not None
                    and reset_depth["finite_min"] >= NEAR
                    and last["finite_min"] >= NEAR
                    and reset_depth["finite_max"] < FAR
                    and last["finite_max"] < FAR
                ),
                "depth_not_constant": reset_depth["constant_finite"] is False or last["constant_finite"] is False,
                "depth_changed_across_steps": bool(changed),
                "clipping_behavior_none": result["depth_clipping_behavior"] == "none",
                "convention_world": snapshots["step_00_reset"]["camera_offset"]["convention"] == "world",
                "offset_matches_official": snapshots["step_00_reset"]["camera_offset"]["pos"] == [-5.0, 0.0, 2.0]
                and snapshots["step_00_reset"]["camera_offset"]["rot"] == [0.0, 0.0, 0.0, 1.0],
                "write_image_to_file_false": env_cfg.write_image_to_file is False,
                "zero_observation_path_disk_writes": result["observation_path_disk_writes"] == 0,
                "zero_request_frame_capture": result["request_frame_capture_calls"] == 0,
                "single_create": result["native_create_count"] in (1, None),
                "distance_to_camera_declared": "distance_to_camera" in result["supported_output_types"],
            }
            result["gates"] = gates
            if not all(gates.values()):
                failed = {k: v for k, v in gates.items() if not v}
                raise RuntimeError(f"R13 official-env gates failed: {failed}")
            result["ok"] = True
            _r13_log(log_path, "official_env_depth ok " + json.dumps({"gates": gates}, default=str))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r13_log(log_path, f"env.close: {type(exc).__name__}: {exc}")
        result["residuals_after"] = _residual_atom_processes()
        if result["residuals_after"]:
            _r13_log(log_path, f"residuals after close: {result['residuals_after']}")
    _write_json(evidence / "official_env_depth_result.json", result)
    if result["residuals_after"] and result.get("ok"):
        # Record but do not treat exit=0 as proof of no leak (N02 still open).
        _r13_log(log_path, "N02 gap remains open; residuals after close are recorded, not waived")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("official_env",), required=True)
    args = parser.parse_args(argv)
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r13.log"
    if args.case == "official_env":
        result = run_real_host_official_env(evidence, log_path)
        return 0 if result.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
