# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R14 / PTC-40: num_envs=4 serial single View, pairwise-unequal images, A.18 VRAM cap.

Kitless tests below never start a Native Host. The real-Host official path is
invoked as ``python test_r14_num_envs4_serial_view.py --case official_env`` in a
fresh process (no same-process Close then Create; no second Atom Host).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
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
    query_vram_usage_mb,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from isaaclab.app import add_launcher_args
from isaaclab.utils import validate

from test_r10_o3de_renderer import (  # noqa: E402
    FakeCameraData,
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _frame,
    _intrinsics,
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
    "4",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=depth",
]
# 12 env.step calls after reset. See PLAN.md: covers frame_stack=2, 0.2 s of
# motion at step_dt=1/60 with four distinct cart forces, and snapshots at 0/1/2/12.
PLANNED_ENV_STEPS = 12
DIFFERENTIATED_ACTIONS = (-1.0, -0.5, 0.5, 1.0)
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
R14_EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r14_num_envs4_serial_view_20261127")
CASE_TIMEOUT_SEC = 1200
NEAR, FAR = 0.1, 20.0
NUM_ENVS = 4


def _parse_like_simple_agent(argv: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


class PoseVaryingFakeNativeContext(FakeNativeContext):
    """Return a unique DepthLinear / Color buffer for the most recently set pose."""

    def _maybe_complete(self) -> None:
        super()._maybe_complete()
        if not self.pose_calls or not self._completed:
            return
        pos = np.asarray(self.pose_calls[-1]["input_pos_xyz"], dtype=np.float32)
        latest = max(self._completed)
        payload = self._completed[latest]
        width, height = int(payload["width"]), int(payload["height"])
        aov = int(payload.get("aov") or 0)
        if aov == OFFSCREEN_AOV_DEPTH_LINEAR:
            depth = np.frombuffer(payload["data"], dtype=np.float32).copy().reshape(height, width)
            far = 20.0
            if self.proj_calls:
                far = float(self.proj_calls[-1].get("far", far))
            depth[:, :] = np.float32(far)
            y0, y1 = max(0, height // 3), min(height, (2 * height) // 3)
            x0, x1 = max(0, width // 3), min(width, (2 * width) // 3)
            # Unique metric hit in (0.1, 20): 4.5 m plus a term from world x.
            hit = np.float32(4.5 + 0.02 * pos[0])
            if y1 > y0 and x1 > x0:
                depth[y0:y1, x0:x1] = hit
            py = int(abs(pos[2]) * 10) % height
            px = int(abs(pos[0]) * 10) % width
            depth[py, px] = np.float32(3.25 + 0.05 * pos[0])
            payload["data"] = np.ascontiguousarray(depth).tobytes()
        else:
            rgba = np.frombuffer(payload["data"], dtype=np.uint8).copy().reshape(height, width, 4)
            rgba[..., 0] = np.uint8(int(pos[0] + 128) % 256)
            rgba[..., 1] = np.uint8(int(pos[1] + 64) % 256)
            rgba[..., 2] = np.uint8(40 + (int(abs(pos[0])) % 200))
            rgba[..., 3] = 255
            payload["data"] = np.ascontiguousarray(rgba).tobytes()


def _make_multi_env_renderer(
    *,
    num_envs: int = NUM_ENVS,
    data_types=None,
    device: str = "cpu",
    context=None,
    cfg=None,
    camera_cfg=None,
):
    kinds = list(data_types or ["depth"])
    camera_cfg = camera_cfg or _camera_cfg(data_types=kinds)
    cfg = cfg or camera_cfg.renderer_cfg
    sim = FakeSimulation()
    context = context or PoseVaryingFakeNativeContext()
    renderer = O3DERenderer(cfg, sim=sim, context=context)
    renderer.prepare_stage(None, num_envs)
    spec = _spec(camera_cfg, device=device, num_envs=num_envs)
    render_data = renderer.create_render_data(spec)
    outputs = {}
    for kind in kinds:
        outputs.update(_outputs(kind, num_envs, render_data.height, render_data.width, device=device))
    renderer.set_outputs(render_data, outputs)
    return renderer, render_data, outputs, sim, context, spec


def _cartpole_like_poses(num_envs: int = NUM_ENVS, spacing: float = 20.0):
    # Official camera offset (-5, 0, 2) applied to env origins along +X.
    positions = [(-5.0 + spacing * i, 0.0, 2.0) for i in range(num_envs)]
    orientations = [(0.0, 0.0, 0.0, 1.0)] * num_envs
    return positions, orientations


def _pairwise_metrics(batch: np.ndarray) -> list[dict]:
    records = []
    count = batch.shape[0]
    for i, j in itertools.combinations(range(count), 2):
        a = batch[i]
        b = batch[j]
        both_finite = np.isfinite(a) & np.isfinite(b)
        any_diff = np.not_equal(a, b)
        if both_finite.any():
            abs_diff = np.abs(a[both_finite] - b[both_finite])
            max_abs = float(abs_diff.max())
            mean_abs = float(abs_diff.mean())
        else:
            max_abs = None
            mean_abs = None
        records.append(
            {
                "pair": [int(i), int(j)],
                "equal": bool(np.array_equal(a, b)),
                "allclose": bool(np.allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)),
                "differing_pixels": int(any_diff.sum()),
                "finite_count_i": int(np.isfinite(a).sum()),
                "finite_count_j": int(np.isfinite(b).sum()),
                "max_abs_diff_finite": max_abs,
                "mean_abs_diff_finite": mean_abs,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Kitless
# ---------------------------------------------------------------------------
def test_cfg_defaults_serial_single_view_and_vram_cap():
    cfg = O3DERendererCfg()
    assert cfg.multi_env_strategy == "serial_single_view"
    assert cfg.max_vram_mb == 16384
    assert cfg.depth_clipping_behavior == "none"
    supported = cfg.supported_output_types()
    assert RenderBufferKind.DEPTH in supported
    assert RenderBufferKind.DISTANCE_TO_IMAGE_PLANE in supported
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].channels == 1
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].dtype is wp.float32


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_vram_mb": 0}, r"max_vram_mb must be a positive integer"),
        ({"max_vram_mb": -8}, r"max_vram_mb must be a positive integer"),
        ({"multi_env_strategy": "concurrent"}, r"serial_single_view|tiled"),
    ],
)
def test_illegal_vram_or_strategy_is_fail_closed(kwargs, match):
    with pytest.raises(ValueError, match=match):
        O3DERendererCfg(**kwargs)


def test_cfg_accepts_tiled_strategy_without_claiming_rtx_equivalence():
    cfg = O3DERendererCfg(multi_env_strategy="tiled")
    assert cfg.multi_env_strategy == "tiled"
    assert O3DERendererCfg().multi_env_strategy == "serial_single_view"


def test_serial_single_view_depth_shape_and_pairwise_unequal():
    renderer, render_data, outputs, sim, context, spec = _make_multi_env_renderer()
    assert render_data.instance_count == NUM_ENVS
    assert render_data.view_ids == [1] or len(render_data.view_ids) == 1
    assert len(context.views) == 1
    assert render_data.serial_single_view is True
    assert render_data.tiled_render_product is False
    assert render_data.width == 96 and render_data.height == 96

    positions, orientations = _cartpole_like_poses()
    # Eight rigid bodies (two per env) with distinct world poses. Pushed once.
    body_ids = np.arange(1, 9, dtype=np.int64)
    body_pos = np.zeros((8, 3), dtype=np.float32)
    body_quat = np.zeros((8, 4), dtype=np.float32)
    body_quat[:, 3] = 1.0
    for env_idx in range(NUM_ENVS):
        origin = 20.0 * env_idx
        body_pos[2 * env_idx] = (origin, 0.0, 0.0)
        body_pos[2 * env_idx + 1] = (origin, 0.0, 0.5)
    renderer.set_pending_body_transforms(body_ids, body_pos, body_quat)
    camera_data = FakeCameraData()
    # Official Camera order: prepare_capture, then update_transforms, then
    # update_camera, then render (which serially poses the single View).
    # Use Camera._frame equal to FakeSimulation.physics_step_count (3) so the
    # provisional frame_id from a possible earlier transform path is not needed.
    renderer.prepare_capture(render_data, camera_data, _frame([3, 3, 3, 3]))
    renderer.update_transforms()
    assert len(context.transform_calls) == 1
    receipt = context.transform_calls[0]
    assert receipt["count"] == 8
    assert receipt["ids"] == list(map(int, body_ids))
    # All four env carts are present; not a single env0 pose repeated.
    pushed = np.asarray(receipt["positions"], dtype=np.float32)
    assert not np.allclose(pushed[0], pushed[2])
    assert len({tuple(np.round(row, 5)) for row in pushed}) == 8
    assert receipt["frame_id"] == 3

    renderer.update_camera(
        render_data,
        _positions(positions),
        _orientations(orientations),
        _intrinsics(80.0, 80.0, 48.0, 48.0, num_envs=NUM_ENVS),
    )
    # update_transforms must have happened before the serial pose+readback loop.
    assert context.transform_calls, "update_transforms was not called"
    poses_before_render = len(context.pose_calls)
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)

    depth = outputs["depth"].torch.detach().cpu().numpy()
    assert depth.shape == (4, 96, 96, 1)
    assert depth.dtype == np.float32
    assert np.isposinf(depth).any()
    finite = np.isfinite(depth)
    assert finite.any()
    assert ((depth[finite] >= NEAR) & (depth[finite] < FAR)).all()

    pairs = _pairwise_metrics(depth)
    assert len(pairs) == 6
    for record in pairs:
        assert record["equal"] is False
        assert record["differing_pixels"] > 0
        assert record["allclose"] is False

    # Every serial readback used the same single view id.
    view_ids = {int(call["view_id"]) for call in context.submit_calls}
    assert view_ids == {int(render_data.view_ids[0])}
    assert len(context.submit_calls) == NUM_ENVS  # one DepthLinear AOV per env
    # render() re-poses the same view once per env after update_camera.
    render_poses = context.pose_calls[poses_before_render:]
    assert len(render_poses) == NUM_ENVS
    assert {int(call["view_id"]) for call in render_poses} == {int(render_data.view_ids[0])}
    rendered_pos = [tuple(np.round(call["input_pos_xyz"], 5)) for call in render_poses]
    assert rendered_pos == [tuple(np.round(p, 5)) for p in positions]
    renderer.close()


def test_serial_rgb_is_not_env0_copy():
    renderer, render_data, outputs, sim, context, spec = _make_multi_env_renderer(data_types=["rgb"])
    positions, orientations = _cartpole_like_poses()
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([3, 3, 3, 3]))
    renderer.update_camera(
        render_data,
        _positions(positions),
        _orientations(orientations),
        _intrinsics(80.0, 80.0, 48.0, 48.0, num_envs=NUM_ENVS),
    )
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)
    rgb = outputs["rgb"].torch.detach().cpu().numpy()
    assert rgb.shape == (4, 96, 96, 3)
    pairs = _pairwise_metrics(rgb)
    for record in pairs:
        assert record["equal"] is False
    assert len(context.views) == 1
    renderer.close()


def test_vram_over_budget_is_fail_closed_and_does_not_reduce_resolution():
    camera = _camera_cfg(data_types=["depth"], renderer_cfg=O3DERendererCfg(max_vram_mb=64))
    assert camera.width == 96 and camera.height == 96
    assert camera.renderer_cfg.offscreen_width is None
    assert camera.renderer_cfg.offscreen_height is None
    sim = FakeSimulation()
    context = PoseVaryingFakeNativeContext()
    renderer = O3DERenderer(camera.renderer_cfg, sim=sim, context=context)
    renderer.prepare_stage(None, NUM_ENVS)
    renderer.set_vram_probe(lambda: 256.0)
    spec = _spec(camera, num_envs=NUM_ENVS)
    with pytest.raises(O3DERendererError, match="appendix A.18|max_vram_mb"):
        renderer.create_render_data(spec)
    # Resolution was not lowered to sneak under the cap.
    assert camera.width == 96 and camera.height == 96
    assert renderer.cfg.offscreen_width is None
    assert renderer.cfg.offscreen_height is None
    assert renderer.cfg.max_vram_mb == 64
    assert len(context.views) == 0
    renderer.close()


def test_vram_over_budget_during_render_keeps_resolution():
    camera = _camera_cfg(data_types=["depth"], renderer_cfg=O3DERendererCfg(max_vram_mb=1024))
    sim = FakeSimulation()
    context = PoseVaryingFakeNativeContext()
    renderer = O3DERenderer(camera.renderer_cfg, sim=sim, context=context)
    renderer.prepare_stage(None, NUM_ENVS)
    # Allow create_render_data, fail on the serial render loop.
    samples = {"n": 0}

    def _probe():
        samples["n"] += 1
        return 16.0 if samples["n"] <= 1 else 4096.0

    renderer.set_vram_probe(_probe)
    spec = _spec(camera, num_envs=NUM_ENVS)
    render_data = renderer.create_render_data(spec)
    outputs = _outputs("depth", NUM_ENVS, render_data.height, render_data.width)
    renderer.set_outputs(render_data, outputs)
    positions, orientations = _cartpole_like_poses()
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1, 1, 1, 1]))
    renderer.update_camera(
        render_data,
        _positions(positions),
        _orientations(orientations),
        _intrinsics(80.0, 80.0, 48.0, 48.0, num_envs=NUM_ENVS),
    )
    with pytest.raises(O3DERendererError, match="appendix A.18|max_vram_mb"):
        renderer.render(render_data)
    assert render_data.width == 96 and render_data.height == 96
    assert camera.width == 96 and camera.height == 96
    assert renderer.cfg.offscreen_width is None
    renderer.close()


def test_distance_to_camera_is_declared_after_a2():
    camera = _camera_cfg(data_types=["distance_to_camera"])
    assert list(camera.data_types) == ["distance_to_camera"]
    camera.validate_config()
    assert list(camera.data_types) == ["distance_to_camera"]
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    render_data = renderer.create_render_data(_spec(camera))
    assert "distance_to_camera" in render_data.kinds
    assert "distance_to_camera" in {str(k) for k in renderer.supported_output_types()}
    renderer.close()


def test_official_argv_resolves_o3de_depth_num_envs_4():
    args, overrides = _parse_like_simple_agent(DEPTH_ARGV)
    assert args.task == TASK
    assert args.num_envs == 4
    env_cfg, _agent_cfg = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    camera = env_cfg.scene.tiled_camera
    assert isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert camera.renderer_cfg.multi_env_strategy == "serial_single_view"
    assert camera.data_types == ["depth"]
    assert camera.width == 96 and camera.height == 96
    assert tuple(camera.spawn.clipping_range) == (NEAR, FAR)
    assert camera.renderer_cfg.depth_clipping_behavior == "none"
    assert env_cfg.frame_stack == 2
    assert env_cfg.observation_space == [1, 96, 96]
    assert env_cfg.scene.num_envs == 4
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
        ["--task", TASK, "--num_envs", "4", "physics=newton_mjwarp", "presets=depth"]
    )
    assert "renderer=o3de" not in "".join(str(v) for v in overrides) if not isinstance(overrides, dict) else True
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    camera = env_cfg.scene.tiled_camera
    assert not isinstance(camera.renderer_cfg, O3DERendererCfg)
    assert isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    assert camera.data_types == ["depth"]
    validate(env_cfg)


# ---------------------------------------------------------------------------
# Real Native Host
# ---------------------------------------------------------------------------
def _r14_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R14_EVIDENCE", str(R14_EVIDENCE)))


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
    per_env = []
    if cpu.ndim >= 1 and cpu.shape[0] == NUM_ENVS:
        for env_idx in range(NUM_ENVS):
            env = cpu[env_idx].reshape(-1)
            env_fin = env[torch.isfinite(env)]
            per_env.append(
                {
                    "env": env_idx,
                    "finite_count": int(torch.isfinite(env).sum().item()),
                    "posinf_count": int(torch.isposinf(env).sum().item()),
                    "finite_min": float(env_fin.min().item()) if env_fin.numel() else None,
                    "finite_max": float(env_fin.max().item()) if env_fin.numel() else None,
                }
            )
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
        "per_env": per_env,
        "pairwise": _pairwise_metrics(cpu.numpy()),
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
        "pairwise": _pairwise_metrics(cpu.numpy()),
    }


def _save_depth_ppm(path: Path, image: torch.Tensor, env_idx: int | None = None) -> None:
    """Write a false-color depth image from memory. Evidence only, not an observation-path write."""
    cpu = image.detach().cpu().float()
    if cpu.ndim == 4:
        cpu = cpu[0 if env_idx is None else env_idx]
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


def _env_origins(unwrapped) -> list[list[float]]:
    scene = unwrapped.scene
    origins = getattr(scene, "env_origins", None)
    if origins is None:
        return []
    tensor = origins.torch if hasattr(origins, "torch") else origins
    return tensor.detach().cpu().float().tolist()


def run_real_host_official_env(evidence: Path, log_path: Path) -> dict:
    """Construct the official Direct depth task with 4 envs and run planned steps."""
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation

    from isaaclab_o3de.native import ensure_curated_deps, load_native

    result = {
        "ok": False,
        "case": "official_env_depth_num_envs4",
        "pid": os.getpid(),
        "task": TASK,
        "argv": DEPTH_ARGV,
        "planned_env_steps": PLANNED_ENV_STEPS,
        "differentiated_actions": list(DIFFERENTIATED_ACTIONS),
        "planned_env_steps_reason": (
            "frame_stack=2 needs >=2 steps after reset; 12 steps = 0.2 s at "
            "step_dt=1/60 with constant per-env cart forces "
            f"{list(DIFFERENTIATED_ACTIONS)} so the four world poses and depth "
            "maps diverge; snapshots at 0/1/2/12"
        ),
        "n02_resource_release_gap_open": True,
        "phase1b_complete": False,
        "phase2_started": False,
        "claimed_zero_copy": False,
        "claimed_tiled_equivalent": False,
        "claimed_distance_to_camera": True,
        "used_request_frame_capture": False,
        "write_image_to_file": None,
        "observation_path_disk_writes": 0,
        "o3de_repo_changed": False,
        "pyd_rebuilt": False,
        "multi_env_strategy": "serial_single_view",
        "tiled_render_product": False,
    }
    residuals = _residual_atom_processes()
    result["residuals_before"] = residuals
    if residuals:
        raise RuntimeError(f"refusing to start a second Atom Host; residuals={residuals}")

    device_info = _detect_device()
    result["device"] = device_info
    _r14_log(log_path, f"detected device={device_info}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    def _sample_vram(where: str) -> dict:
        sample = query_vram_usage_mb()
        sample["where"] = where
        sample["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return sample

    vram_samples = [_sample_vram("before_construct")]
    result["vram_samples"] = vram_samples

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
    result["max_vram_mb"] = int(env_cfg.scene.tiled_camera.renderer_cfg.max_vram_mb)
    result["cfg_multi_env_strategy"] = env_cfg.scene.tiled_camera.renderer_cfg.multi_env_strategy
    if not isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg):
        raise RuntimeError(f"renderer did not resolve to O3DERendererCfg: {type(env_cfg.scene.tiled_camera.renderer_cfg)}")
    if env_cfg.scene.tiled_camera.data_types != ["depth"]:
        raise RuntimeError(f"expected depth only, got {env_cfg.scene.tiled_camera.data_types}")
    if env_cfg.scene.tiled_camera.renderer_cfg.depth_clipping_behavior != "none":
        raise RuntimeError("official depth path must keep default depth_clipping_behavior='none'")
    if env_cfg.scene.num_envs != 4:
        raise RuntimeError(f"expected num_envs=4, got {env_cfg.scene.num_envs}")
    validate(env_cfg)

    evidence_images = evidence / "depth_from_memory"
    evidence_images.mkdir(parents=True, exist_ok=True)
    cwd_before = set(Path.cwd().glob("cartpole_*.png"))

    snapshots: dict[str, dict] = {}
    env = None

    def _capture(tag: str, env_obj, obs) -> dict:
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
        for env_idx in range(int(depth.shape[0])):
            _save_depth_ppm(evidence_images / f"{tag}_env{env_idx}_camera_depth.ppm", depth, env_idx=env_idx)
        snapshots[tag] = record
        _r14_log(log_path, f"{tag} " + json.dumps(record, default=str))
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
            result["env_origins"] = _env_origins(unwrapped)
            result["env_spacing"] = float(getattr(unwrapped.cfg.scene, "env_spacing", 0.0) or 0.0)

            camera = unwrapped.scene["tiled_camera"]
            renderer = camera._renderer
            if not isinstance(renderer, O3DERenderer):
                raise RuntimeError(f"camera renderer is {type(renderer)}, not O3DERenderer")
            result["supported_output_types"] = [str(k) for k in renderer.supported_output_types()]
            if "distance_to_camera" not in result["supported_output_types"]:
                raise RuntimeError("distance_to_camera must remain declared after A.2 formula close")

            render_datas = list(getattr(renderer, "_render_data_objects", []) or [])
            if render_datas:
                data0 = render_datas[0]
                result["instance_count"] = int(getattr(data0, "instance_count", 0) or 0)
                result["view_ids"] = list(getattr(data0, "view_ids", []))
                result["serial_single_view"] = bool(getattr(data0, "serial_single_view", False))
                result["tiled_render_product"] = bool(getattr(data0, "tiled_render_product", True))
                result["offscreen_width"] = int(data0.width)
                result["offscreen_height"] = int(data0.height)
            vram_samples.append(_sample_vram("after_construct"))

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_reset", env, reset_obs)
            vram_samples.append(_sample_vram("after_reset"))

            action = torch.tensor(list(DIFFERENTIATED_ACTIONS), device=unwrapped.device, dtype=torch.float32)
            # Cartpole action is typically (N, 1).
            if unwrapped.action_space.shape[-1:] == (1,) or len(unwrapped.action_space.shape) == 2:
                action = action.view(unwrapped.num_envs, -1)
            else:
                action = action.view(unwrapped.num_envs, *unwrapped.action_space.shape[1:])
            result["applied_actions"] = action.detach().cpu().tolist()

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
                vram_samples.append(_sample_vram(f"after_step_{step_i:02d}"))
                if step_i in {1, 2, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}", env, obs)

            result["completed_env_steps"] = PLANNED_ENV_STEPS
            result["depth_changed_across_steps"] = bool(changed)
            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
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
            result["renderer_vram_peak_mb"] = getattr(renderer, "vram_peak_mb", None)
            result["renderer_vram_samples"] = list(getattr(renderer, "vram_samples", []) or [])

            cwd_after = set(Path.cwd().glob("cartpole_*.png"))
            result["observation_path_disk_writes"] = len(cwd_after - cwd_before)
            result["snapshots"] = snapshots
            vram_samples.append(_sample_vram("after_last_step"))
            result["vram_samples"] = vram_samples
            numeric_peaks = [
                float(sample[key])
                for sample in vram_samples
                for key in (
                    "used_mb",
                    "peak_mb",
                    "torch_allocated_peak_mb",
                    "torch_reserved_peak_mb",
                    "nvml_used_mb",
                    "nvidia_smi_used_mb",
                )
                if sample.get(key) is not None
            ]
            result["vram_peak_mb"] = max(numeric_peaks) if numeric_peaks else None
            result["vram_peak_breakdown"] = {
                "torch_allocated_peak_mb": max(
                    (s.get("torch_allocated_peak_mb") for s in vram_samples if s.get("torch_allocated_peak_mb") is not None),
                    default=None,
                ),
                "torch_reserved_peak_mb": max(
                    (s.get("torch_reserved_peak_mb") for s in vram_samples if s.get("torch_reserved_peak_mb") is not None),
                    default=None,
                ),
                "nvml_used_peak_mb": max(
                    (s.get("nvml_used_mb") for s in vram_samples if s.get("nvml_used_mb") is not None),
                    default=None,
                ),
                "nvidia_smi_used_peak_mb": max(
                    (s.get("nvidia_smi_used_mb") for s in vram_samples if s.get("nvidia_smi_used_mb") is not None),
                    default=None,
                ),
            }
            result["vram_sampling_method"] = (
                "Per-event query_vram_usage_mb(): PyTorch CUDA allocated/reserved "
                "(reset_peak_memory_stats before construct) plus pynvml or nvidia-smi "
                "memory.used/memory.total. Samples at before_construct, after_construct, "
                "after_reset, after every env.step, and after the last step."
            )

            last_tag = f"step_{PLANNED_ENV_STEPS:02d}"
            reset_depth = snapshots["step_00_reset"]["camera_depth_stats"]
            last = snapshots[last_tag]["camera_depth_stats"]
            reset_policy = snapshots["step_00_reset"]
            step2 = snapshots["step_02"]
            last_policy = snapshots[last_tag]["policy_obs_stats"]
            origins = result["env_origins"]
            origin_pairs_unique = True
            if origins and len(origins) == 4:
                for i, j in itertools.combinations(range(4), 2):
                    if origins[i] == origins[j]:
                        origin_pairs_unique = False
            else:
                origin_pairs_unique = False

            def _all_pairs_unequal(pairwise: list[dict]) -> bool:
                return len(pairwise) == 6 and all(
                    (not rec.get("equal")) and int(rec.get("differing_pixels") or 0) > 0 for rec in pairwise
                )

            gates = {
                "constructed_official_direct_task": args.task == TASK and unwrapped.num_envs == 4,
                "renderer_is_o3de": isinstance(renderer, O3DERenderer),
                "data_type_is_depth": list(camera.cfg.data_types) == ["depth"],
                "depth_dtype_float32": "float32" in str(reset_depth["dtype"]) and "float32" in str(last["dtype"]),
                "camera_depth_shape_hwc": reset_depth["shape"] == [4, 96, 96, 1] and last["shape"] == [4, 96, 96, 1],
                "obs_shape_is_stacked_chw": snapshots["step_00_reset"]["policy_obs_shape"] == [4, 2, 96, 96]
                and snapshots[last_tag]["policy_obs_shape"] == [4, 2, 96, 96],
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
                "depth_not_constant": last["constant_finite"] is False,
                "depth_changed_across_steps": bool(changed),
                "clipping_behavior_none": result["depth_clipping_behavior"] == "none",
                "convention_world": snapshots["step_00_reset"]["camera_offset"]["convention"] == "world",
                "offset_matches_official": snapshots["step_00_reset"]["camera_offset"]["pos"] == [-5.0, 0.0, 2.0]
                and snapshots["step_00_reset"]["camera_offset"]["rot"] == [0.0, 0.0, 0.0, 1.0],
                "env_origins_are_unique": origin_pairs_unique,
                "step12_depth_pairwise_unequal": _all_pairs_unequal(last["pairwise"]),
                "step12_policy_pairwise_unequal": _all_pairs_unequal(last_policy["pairwise"]),
                "serial_single_view": result.get("serial_single_view") is True and len(result.get("view_ids") or []) == 1,
                "not_tiled_render_product": result.get("tiled_render_product") is False,
                "instance_count_is_4": result.get("instance_count") == 4,
                "write_image_to_file_false": env_cfg.write_image_to_file is False,
                "zero_observation_path_disk_writes": result["observation_path_disk_writes"] == 0,
                "zero_request_frame_capture": result["request_frame_capture_calls"] == 0,
                "single_create": result["native_create_count"] in (1, None),
                "scene_generation_is_1": result["scene_generation"] in (1, None),
                "distance_to_camera_declared": "distance_to_camera" in result["supported_output_types"],
                "vram_peak_recorded": result["vram_peak_mb"] is not None,
                "vram_under_cfg_cap": (
                    result["vram_peak_mb"] is not None and result["vram_peak_mb"] <= result["max_vram_mb"]
                ),
                "resolution_not_lowered": result.get("offscreen_width") == 96 and result.get("offscreen_height") == 96,
            }
            result["gates"] = gates
            if not all(gates.values()):
                failed = {k: v for k, v in gates.items() if not v}
                raise RuntimeError(f"R14 official-env gates failed: {failed}")
            result["ok"] = True
            _r14_log(log_path, "official_env_depth_num_envs4 ok " + json.dumps({"gates": gates}, default=str))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r14_log(log_path, f"env.close: {type(exc).__name__}: {exc}")
        result["residuals_after"] = _residual_atom_processes()
        if result["residuals_after"]:
            _r14_log(log_path, f"residuals after close: {result['residuals_after']}")
        try:
            vram_samples.append(_sample_vram("after_close"))
            result["vram_samples"] = vram_samples
        except Exception:  # noqa: BLE001
            pass
    _write_json(evidence / "official_env_num_envs4_result.json", result)
    if result["residuals_after"] and result.get("ok"):
        _r14_log(log_path, "N02 gap remains open; residuals after close are recorded, not waived")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("official_env",), required=True)
    args = parser.parse_args(argv)
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r14.log"
    if args.case == "official_env":
        result = run_real_host_official_env(evidence, log_path)
        return 0 if result.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
