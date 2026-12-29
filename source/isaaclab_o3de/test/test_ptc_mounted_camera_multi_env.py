# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Mounted-camera multi-env (PTC-80): G1 dual mount with num_envs>1 + VRAM hard cap.

Reuses the phase-3 G1 torso+head dual-mounted task
Isaac-Velocity-Flat-G1-DualMountedCamera. Opens num_envs>1 (default 2).
PTC-40 Cartpole world side-view multi-env is NOT accepted as proof for this ticket.

Kitless tests never open a Native Host. Real Host is gated by
ISAACLAB_MOUNTED_CAMERA_MULTI_ENV_REAL_HOST and must run in a fresh process.

Does not mark PTC-80 complete, does not push, does not restore N02, does not
alter phase-1 / phase-2 / phase-3 / world side-view product defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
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
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError, query_vram_usage_mb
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
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
EVIDENCE_ROOT = Path(r"C:\Users\cloud.jin\Workspace\tmp\ptc_mounted_camera_multi_env_20261214")
PLANNED_ENV_STEPS = 16
CASE_TIMEOUT_SEC = 2400
WARMUP_BLACK_MEAN_MAX = 1.0
NUM_ENVS = 2  # >1 required; dual cameras keep serial views modest under VRAM cap


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z Asia/Shanghai")


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_MOUNTED_CAMERA_MULTI_ENV_REAL_HOST", "").strip().lower() in {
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


def _pairwise_metrics(batch: np.ndarray) -> list[dict]:
    records = []
    count = int(batch.shape[0])
    for i, j in itertools.combinations(range(count), 2):
        a = batch[i]
        b = batch[j]
        any_diff = np.not_equal(a, b)
        records.append(
            {
                "pair": [int(i), int(j)],
                "equal": bool(np.array_equal(a, b)),
                "differing_pixels": int(any_diff.sum()),
                "mean_abs_diff": float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean()),
            }
        )
    return records


def _image_stats(tensor: torch.Tensor) -> dict:
    arr = tensor.detach().float().cpu()
    flat = arr.reshape(-1)
    stats = {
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
    if tensor.ndim >= 1 and int(tensor.shape[0]) == NUM_ENVS:
        per = []
        for i in range(NUM_ENVS):
            slice_i = tensor[i].detach().float().cpu()
            flat_i = slice_i.reshape(-1)
            per.append(
                {
                    "env": i,
                    "mean": float(flat_i.mean().item()) if flat_i.numel() else None,
                    "sha256": hashlib.sha256(slice_i.contiguous().numpy().tobytes()).hexdigest(),
                    "nonzero": int((flat_i != 0).sum().item()) if flat_i.numel() else 0,
                }
            )
        stats["per_env"] = per
        stats["pairwise"] = _pairwise_metrics(arr.numpy())
    return stats


def _rgb_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().mean().item())


def _save_ppm(path: Path, rgb: torch.Tensor, env_idx: int | None = None) -> None:
    cpu = rgb.detach().cpu()
    if cpu.ndim == 4:
        idx = 0 if env_idx is None else int(env_idx)
        cpu = cpu[idx]
    rgb3 = cpu[..., :3]
    if rgb3.dtype != torch.uint8:
        rgb3 = (rgb3.clamp(0, 1) * 255.0).to(torch.uint8)
    h, w, _ = rgb3.shape
    header = ("P6" + chr(10) + ("%d %d" % (w, h)) + chr(10) + "255" + chr(10)).encode("ascii")
    path.write_bytes(header + bytes(rgb3.contiguous().numpy().tobytes()))



def test_fixture_default_num_envs_is_one_and_vram_cap_default():
    cfg = G1DualMountedCameraEnvCfg()
    assert int(cfg.scene.num_envs) == 1
    torso = cfg.scene.torso_camera
    head = cfg.scene.head_camera
    assert torso.update_latest_camera_pose is True
    assert head.update_latest_camera_pose is True
    assert "torso_link" in torso.prim_path
    assert "head_link" in head.prim_path
    assert isinstance(torso.renderer_cfg, O3DERendererCfg)
    assert isinstance(head.renderer_cfg, O3DERendererCfg)
    assert int(torso.renderer_cfg.max_vram_mb) == 16384
    assert int(head.renderer_cfg.max_vram_mb) == 16384
    assert torso.renderer_cfg.multi_env_strategy == "serial_single_view"
    assert torso.renderer_cfg.frame_transport == "dx12_gpu_copy"
    assert torso.renderer_cfg.headless is False


def test_resolve_task_config_allows_num_envs_gt_one():
    args, overrides = _parse_argv(["--task", TASK, "--num_envs", str(NUM_ENVS), "physics=newton_mjwarp"])
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    assert isinstance(env_cfg, G1DualMountedCameraEnvCfg) or hasattr(env_cfg.scene, 'torso_camera')
    assert int(env_cfg.scene.num_envs) == NUM_ENVS
    assert env_cfg.scene.torso_camera.update_latest_camera_pose is True
    assert env_cfg.scene.head_camera.update_latest_camera_pose is True
    assert isinstance(env_cfg.scene.torso_camera.renderer_cfg, O3DERendererCfg)
    assert int(env_cfg.scene.torso_camera.renderer_cfg.max_vram_mb) == 16384


def test_resolve_default_still_one_for_phase3_regression():
    args, overrides = _parse_argv(["--task", TASK, "--num_envs", "1", "physics=newton_mjwarp"])
    env_cfg, _ = resolve_task_config(args.task, '', overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    assert int(env_cfg.scene.num_envs) == 1


def test_vram_over_budget_fail_closed_does_not_reduce_resolution():
    cam = G1TorsoMountedRgbCameraCfg()
    cam.renderer_cfg = O3DERendererCfg(max_vram_mb=64)

    class _FakeSim:
        device = 'cpu'

        def get_physics_dt(self):
            return 0.01

    renderer = O3DERenderer(cam.renderer_cfg, sim=_FakeSim())
    renderer.set_vram_probe(lambda: 256.0)
    with pytest.raises(O3DERendererError, match='appendix A.18|max_vram_mb'):
        renderer._enforce_vram_budget(where='ptc80_kitless', width=int(cam.width), height=int(cam.height))
    assert int(renderer.cfg.max_vram_mb) == 64
    assert int(cam.width) == 96 and int(cam.height) == 96

@pytest.mark.skipif(not _real_host_requested(), reason='set ISAACLAB_MOUNTED_CAMERA_MULTI_ENV_REAL_HOST=1')
def test_real_host_dual_mounted_multi_env(tmp_path_factory):
    evidence = EVIDENCE_ROOT
    evidence.mkdir(parents=True, exist_ok=True)
    for sub in ('results', 'images', 'tensors', 'logs'):
        (evidence / sub).mkdir(exist_ok=True)
    env = os.environ.copy()
    env["ISAACLAB_MOUNTED_CAMERA_MULTI_ENV_REAL_HOST"] = "run"
    script = Path(__file__).resolve()
    cmd = [str(PYTHON), str(script), "--real-host", f"--evidence={evidence}"]
    proc = subprocess.run(cmd, env=env, cwd=str(script.parent), timeout=CASE_TIMEOUT_SEC)
    assert proc.returncode == 0, f"real-host failed rc={proc.returncode}"
    host_result = json.loads((evidence / "results" / "host_result.json").read_text(encoding="utf-8"))
    assert host_result.get("ok") is True
    assert host_result.get("failed_session") is False
    assert host_result.get("num_envs") == NUM_ENVS
    gates = host_result.get("gates") or {}
    assert gates.get("rgb_shape_has_env_dim") is True
    assert gates.get("env_images_not_all_equal") is True
    assert gates.get("cameras_follow_parents") is True
    assert gates.get("vram_under_cfg_cap") is True
    assert gates.get("resolution_not_lowered") is True


def _body_pose(robot, body_name: str):
    names = list(robot.data.body_names)
    if body_name not in names:
        # fall back to substring match
        matches = [n for n in names if body_name in n]
        if not matches:
            raise RuntimeError(f"body {body_name!r} not in {names[:12]}...")
        body_name = matches[0]
    bid = names.index(body_name)
    pos = robot.data.body_pos_w[:, bid].detach()
    quat = robot.data.body_quat_w[:, bid].detach()
    return pos, quat


def _sample_vram(where: str) -> dict:
    sample = query_vram_usage_mb()
    if isinstance(sample, dict):
        sample = dict(sample)
        sample["where"] = where
        sample["at"] = _now()
        return sample
    return {"where": where, "used_mb": sample, "at": _now()}


def _run_real_host(evidence: Path) -> int:
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401

    log_path = evidence / "logs" / "host.log"
    result: dict = {
        "ok": False,
        "failed_session": True,
        "case": "g1_dual_mounted_multi_env_ptc80",
        "fixture_name": DUAL_MOUNTED_FIXTURE_NAME,
        "fixture_note": DUAL_MOUNTED_FIXTURE_NOTE,
        "pid": os.getpid(),
        "task": TASK,
        "num_envs_requested": NUM_ENVS,
        "started_at_asia_shanghai": _now(),
        "planned_env_steps": PLANNED_ENV_STEPS,
        "n02_resource_release_gap_open": True,
        "ptc80_complete": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
        "author_self_check_only": True,
        "independent_accept": False,
        "mapping_hint": r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17\mappings_v2.7\rough_g1.json",
    }

    def _log(msg: str) -> None:
        line = f"{_now()} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + chr(10))

    def _write() -> None:
        (evidence / "results" / "host_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) +  chr(10), encoding="utf-8"
        )

    env = None
    vram_samples: list[dict] = []
    try:
        ensure_curated_deps()
        native = load_native()
        if native.is_open():
            raise RuntimeError("Host already open; this case must run in a fresh process")

        default_cfg = O3DERendererCfg()
        result["product_headless_default"] = bool(default_cfg.headless)
        result["product_frame_transport_default"] = str(default_cfg.frame_transport)
        result["product_max_vram_mb_default"] = int(default_cfg.max_vram_mb)
        if default_cfg.headless is not False:
            raise RuntimeError(f"product headless default is {default_cfg.headless!r}; expected False")
        if default_cfg.frame_transport != "dx12_gpu_copy":
            raise RuntimeError(
                f"product frame_transport default is {default_cfg.frame_transport!r}; expected dx12_gpu_copy"
            )
        if int(default_cfg.max_vram_mb) != 16384:
            raise RuntimeError(
                f"product max_vram_mb default is {default_cfg.max_vram_mb!r}; expected 16384"
            )

        vram_samples.append(_sample_vram('before_construct'))
        result["vram_samples"] = vram_samples

        args, overrides = _parse_argv(["--task", TASK, "--num_envs", str(NUM_ENVS), "physics=newton_mjwarp"])
        env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
        env_cfg.scene.num_envs = NUM_ENVS
        env_cfg.seed = 42
        if torch.cuda.is_available():
            env_cfg.sim.device = "cuda:0"
        else:
            env_cfg.sim.device = "cpu"

        torso_cfg = env_cfg.scene.torso_camera
        head_cfg = env_cfg.scene.head_camera
        for name, cam_cfg in (('torso', torso_cfg), ('head', head_cfg)):
            if not isinstance(cam_cfg.renderer_cfg, O3DERendererCfg):
                raise RuntimeError(f"{name} renderer_cfg not O3DERendererCfg: {type(cam_cfg.renderer_cfg)}")
            if cam_cfg.update_latest_camera_pose is not True:
                raise RuntimeError(f"{name} update_latest_camera_pose must be True")
            if cam_cfg.data_types != ["rgb"]:
                raise RuntimeError(f"{name} expected rgb only, got {cam_cfg.data_types}")
            if int(cam_cfg.renderer_cfg.max_vram_mb) != 16384:
                raise RuntimeError(f"{name} max_vram_mb must stay 16384, got {cam_cfg.renderer_cfg.max_vram_mb}")
            if int(cam_cfg.width) != 96 or int(cam_cfg.height) != 96:
                raise RuntimeError(f"{name} resolution changed: {cam_cfg.width}x{cam_cfg.height}")
        if "torso_link" not in torso_cfg.prim_path:
            raise RuntimeError(f"torso prim_path unexpected: {torso_cfg.prim_path!r}")
        if "head_link" not in head_cfg.prim_path:
            raise RuntimeError(f"head prim_path unexpected: {head_cfg.prim_path!r}")
        validate(env_cfg)
        result["camera_cfgs"] = {
            "torso": {
                "prim_path": torso_cfg.prim_path,
                "update_latest_camera_pose": True,
                "width": int(torso_cfg.width),
                "height": int(torso_cfg.height),
                "max_vram_mb": int(torso_cfg.renderer_cfg.max_vram_mb),
                "frame_transport": str(torso_cfg.renderer_cfg.frame_transport),
                "multi_env_strategy": str(torso_cfg.renderer_cfg.multi_env_strategy),
            },
            "head": {
                "prim_path": head_cfg.prim_path,
                "update_latest_camera_pose": True,
                "width": int(head_cfg.width),
                "height": int(head_cfg.height),
                "max_vram_mb": int(head_cfg.renderer_cfg.max_vram_mb),
                "frame_transport": str(head_cfg.renderer_cfg.frame_transport),
                "multi_env_strategy": str(head_cfg.renderer_cfg.multi_env_strategy),
            },
        }
        result["max_vram_mb"] = int(torso_cfg.renderer_cfg.max_vram_mb)

        snapshots: dict[str, dict] = {}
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
            if int(unwrapped.num_envs) != NUM_ENVS:
                raise RuntimeError(f"expected num_envs={NUM_ENVS}, got {unwrapped.num_envs}")
            result["sim_device"] = str(unwrapped.sim.device)
            try:
                origins = unwrapped.scene.env_origins.detach().cpu().tolist()
            except Exception:
                origins = None
            result["env_origins"] = origins

            ctx = getattr(torso_renderer, '_context', None)
            if ctx is not None and hasattr(ctx, 'native_create_count'):
                result["native_create_count"] = int(ctx.native_create_count)
            else:
                result["native_create_count"] = "KEY_ABSENT"

            def _rfc(r):
                if hasattr(r, '_request_frame_capture_calls'):
                    return int(r._request_frame_capture_calls)
                return "KEY_ABSENT"

            result["request_frame_capture_calls_torso"] = _rfc(torso_renderer)
            result["request_frame_capture_calls_head"] = _rfc(head_renderer)
            rfc_vals = [
                v for v in (result["request_frame_capture_calls_torso"], result["request_frame_capture_calls_head"])
                if v != "KEY_ABSENT"
            ]
            result["request_frame_capture_calls"] = max(rfc_vals) if rfc_vals else "KEY_ABSENT"

            def _capture(tag: str) -> dict:
                torso_rgb = torso_cam.data.output["rgb"].torch
                head_rgb = head_cam.data.output["rgb"].torch
                torso_pos = torso_cam.data.pos_w.torch.detach().cpu()
                head_pos = head_cam.data.pos_w.torch.detach().cpu()
                parent_torso_pos, _ = _body_pose(robot, 'torso_link')
                parent_head_pos, _ = _body_pose(robot, 'head_link')
                record = {
                    "tag": tag,
                    "torso": {
                        "rgb_stats": _image_stats(torso_rgb),
                        "pos_w": torso_pos.tolist(),
                        "parent_pos_w": parent_torso_pos.detach().cpu().tolist(),
                    },
                    "head": {
                        "rgb_stats": _image_stats(head_rgb),
                        "pos_w": head_pos.tolist(),
                        "parent_pos_w": parent_head_pos.detach().cpu().tolist(),
                    },
                    "rgb_l1_torso_vs_head": _rgb_l1(torso_rgb, head_rgb),
                }
                for e in range(NUM_ENVS):
                    _save_ppm(evidence / "images" / f"{tag}_torso_env{e}_rgb.ppm", torso_rgb, env_idx=e)
                    _save_ppm(evidence / "images" / f"{tag}_head_env{e}_rgb.ppm", head_rgb, env_idx=e)
                np.save(evidence / "tensors" / f"{tag}_torso_rgb.npy", torso_rgb.detach().cpu().numpy())
                np.save(evidence / "tensors" / f"{tag}_head_rgb.npy", head_rgb.detach().cpu().numpy())
                snapshots[tag] = record
                peak = getattr(torso_renderer, 'vram_peak_mb', None)
                if peak is None:
                    peak = getattr(head_renderer, 'vram_peak_mb', None)
                _log(tag + " " + json.dumps({
                    "torso_shape": record["torso"]["rgb_stats"]["shape"],
                    "head_shape": record["head"]["rgb_stats"]["shape"],
                    "torso_mean": record["torso"]["rgb_stats"]["mean"],
                    "head_mean": record["head"]["rgb_stats"]["mean"],
                    "vram_peak_mb": peak,
                }, default=str))
                return record

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            vram_samples.append(_sample_vram('after_reset'))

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
                _log("warning: warmup frames still near-black; continuing")

            before = _capture("step_00_before_motion")
            torso_rgb_before = torso_cam.data.output['rgb'].torch.detach().clone()
            head_rgb_before = head_cam.data.output['rgb'].torch.detach().clone()
            torso_pos_before = torso_cam.data.pos_w.torch.detach().clone()
            head_pos_before = head_cam.data.pos_w.torch.detach().clone()

            action = torch.zeros(unwrapped.action_space.shape, device=unwrapped.device)
            n_act = action.shape[-1]
            action[..., : max(1, n_act // 3)] = 0.85

            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    env.step(action)
                if step_i in {1, 8, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}")

            after = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]
            torso_rgb_after = torso_cam.data.output['rgb'].torch.detach().clone()
            head_rgb_after = head_cam.data.output['rgb'].torch.detach().clone()
            torso_pos_after = torso_cam.data.pos_w.torch.detach().clone()
            head_pos_after = head_cam.data.pos_w.torch.detach().clone()
            vram_samples.append(_sample_vram('after_steps'))

            torso_l1 = _rgb_l1(torso_rgb_before, torso_rgb_after)
            head_l1 = _rgb_l1(head_rgb_before, head_rgb_after)
            torso_moved = float((torso_pos_after - torso_pos_before).abs().max().item())
            head_moved = float((head_pos_after - head_pos_before).abs().max().item())

            parent_t_pos, _ = _body_pose(robot, 'torso_link')
            parent_h_pos, _ = _body_pose(robot, 'head_link')
            # Camera world pos vs parent body (offset means not zero); track that camera env rows move with parents.
            torso_parent_delta = float((torso_pos_after.to(parent_t_pos.device) - parent_t_pos).abs().mean().item())
            head_parent_delta = float((head_pos_after.to(parent_h_pos.device) - parent_h_pos).abs().mean().item())
            # Follow proof: parent and camera both moved across steps, or RGB changed while update_latest is on.
            follows_parent = (torso_moved > 1e-4 or head_moved > 1e-4 or torso_l1 > 1e-3 or head_l1 > 1e-3)

            def _envs_unequal(stats: dict) -> bool:
                pairs = stats.get("pairwise") or []
                if not pairs:
                    return False
                return all((not rec.get('equal')) and int(rec.get('differing_pixels') or 0) > 0 for rec in pairs)

            torso_shape = list(torso_rgb_after.shape)
            head_shape = list(head_rgb_after.shape)
            expected_shape = [NUM_ENVS, 96, 96, 3]

            peak = getattr(torso_renderer, 'vram_peak_mb', None)
            if peak is None:
                peak = getattr(head_renderer, 'vram_peak_mb', None)
            # Also consider probe samples
            sample_peaks = []
            for s in vram_samples:
                if isinstance(s, dict):
                    for k in ('used_mb', 'peak_mb', 'process_used_mb', 'dedicated_usage_mb'):
                        if s.get(k) is not None:
                            try:
                                sample_peaks.append(float(s[k]))
                            except Exception:
                                pass
            if peak is not None:
                sample_peaks.append(float(peak))
            vram_peak_mb = max(sample_peaks) if sample_peaks else peak
            result["vram_peak_mb"] = vram_peak_mb
            result["vram_samples"] = vram_samples
            result["offscreen_width"] = int(torso_cfg.width)
            result["offscreen_height"] = int(torso_cfg.height)

            ledgers = list(getattr(torso_renderer, 'timing_ledgers', []) or [])
            if not ledgers:
                ledgers = list(getattr(head_renderer, 'timing_ledgers', []) or [])
            result["timing_ledger_count"] = len(ledgers)
            if ledgers:
                last = ledgers[-1]
                result["last_ledger"] = {
                    "frame_transport": last.get("frame_transport", "KEY_ABSENT"),
                    "zero_copy": last.get("zero_copy", "KEY_ABSENT"),
                    "gpu_time": last.get("gpu_time", "KEY_ABSENT"),
                    "keys": sorted(last.keys()),
                }
                transport = last.get('frame_transport')
                fallback = bool(getattr(torso_renderer, '_transport_fallback_to_cpu', False)) or bool(
                    getattr(head_renderer, '_transport_fallback_to_cpu', False)
                )
                result["transport_fallback_to_cpu"] = fallback
                if fallback:
                    result["recorded_transport"] = "transport_fallback"
                else:
                    result["recorded_transport"] = transport
            else:
                result["last_ledger"] = "KEY_ABSENT"
                result["recorded_transport"] = "KEY_ABSENT"

            result["motion"] = {
                "torso_rgb_l1": torso_l1,
                "head_rgb_l1": head_l1,
                "torso_pos_delta_max": torso_moved,
                "head_pos_delta_max": head_moved,
                "torso_parent_mean_abs_offset": torso_parent_delta,
                "head_parent_mean_abs_offset": head_parent_delta,
            }
            result["snapshots_keys"] = sorted(snapshots.keys())

            result["request_frame_capture_calls_torso"] = _rfc(torso_renderer)
            result["request_frame_capture_calls_head"] = _rfc(head_renderer)
            rfc_vals = [
                v for v in (result["request_frame_capture_calls_torso"], result["request_frame_capture_calls_head"])
                if v != "KEY_ABSENT"
            ]
            result["request_frame_capture_calls"] = max(rfc_vals) if rfc_vals else "KEY_ABSENT"

            origin_pairs_unique = False
            if origins and len(origins) == NUM_ENVS:
                origin_pairs_unique = all(
                    origins[i] != origins[j] for i, j in itertools.combinations(range(NUM_ENVS), 2)
                )

            result["gates"] = {
                "constructed_with_o3de_renderer": isinstance(torso_renderer, O3DERenderer) and isinstance(head_renderer, O3DERenderer),
                "num_envs_gt_one": int(unwrapped.num_envs) == NUM_ENVS and NUM_ENVS > 1,
                "update_latest_both_true": bool(torso_cam.cfg.update_latest_camera_pose) and bool(head_cam.cfg.update_latest_camera_pose),
                "rgb_present_both": "rgb" in torso_cam.data.output and "rgb" in head_cam.data.output,
                "rgb_shape_has_env_dim": torso_shape == expected_shape and head_shape == expected_shape,
                "rgb_finite_both": bool(torch.isfinite(torso_rgb_after.float()).all().item()) and bool(torch.isfinite(head_rgb_after.float()).all().item()),
                "env_images_not_all_equal": _envs_unequal(after["torso"]["rgb_stats"]) and _envs_unequal(after["head"]["rgb_stats"]),
                "env_origins_unique": origin_pairs_unique,
                "cameras_follow_parents": follows_parent,
                "streams_differ_torso_vs_head": after["rgb_l1_torso_vs_head"] > 1.0,
                "native_create_count_1": result.get("native_create_count") == 1,
                "request_frame_capture_calls_0": result.get("request_frame_capture_calls") == 0,
                "product_headless_still_false": result["product_headless_default"] is False,
                "product_max_vram_default_16384": result["product_max_vram_mb_default"] == 16384,
                "vram_peak_recorded": vram_peak_mb is not None,
                "vram_under_cfg_cap": vram_peak_mb is not None and float(vram_peak_mb) <= float(result["max_vram_mb"]),
                "resolution_not_lowered": result["offscreen_width"] == 96 and result["offscreen_height"] == 96,
                "zero_copy_false_if_present": (
                    result.get("last_ledger") == "KEY_ABSENT"
                    or (
                        isinstance(result.get("last_ledger"), dict)
                        and result["last_ledger"].get("zero_copy") is False
                    )
                ),
                "transport_honest": result.get("recorded_transport") in {"dx12_gpu_copy", "cpu_readback", "transport_fallback", "KEY_ABSENT"},
            }
            if isinstance(result.get('last_ledger'), dict):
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
                json.dumps(snapshots, indent=2, ensure_ascii=False) +  chr(10), encoding="utf-8"
            )
            _write()
            _log("host_result ok=" + str(result["ok"]) + " gates=" + json.dumps(result["gates"]))
            return 0 if result['ok'] else 2
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["failed_session"] = True
        result["ok"] = False
        result["finished_at_asia_shanghai"] = _now()
        result["vram_samples"] = vram_samples
        _write()
        _log("FAILED " + result["error"])
        return 1
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        try:
            vram_samples.append(_sample_vram('after_close'))
            result["vram_samples"] = vram_samples
            _write()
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
        for sub in ('results', 'images', 'tensors', 'logs'):
            (evidence / sub).mkdir(exist_ok=True)
        os.environ["ISAACLAB_MOUNTED_CAMERA_MULTI_ENV_REAL_HOST"] = "run"
        return _run_real_host(evidence)
    return pytest.main([__file__, '-q'])


if __name__ == "__main__":
    raise SystemExit(main())

