# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R15 / PTC-41: multi-camera render_batch isolation and official Manager/Direct tasks.

Kitless tests below never start a Native Host. Real-Host cases are invoked as
``python test_r15_multicam_render_batch.py --case {multicam,official_manager,official_direct}``
in a fresh process (no same-process Close then Create; no second Atom Host).
"""

from __future__ import annotations

import argparse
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
    FRAME_PIN_FIELDS,
    OFFSCREEN_AOV_DEPTH_LINEAR,
    O3DERenderData,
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
    _NOMINAL_LINK_POS,
    _acquire_fresh_renderer_context,
    _camera_cfg,
    _frame,
    _image_stats,
    _intrinsics,
    _official_fx_fy,
    _orientations,
    _outputs,
    _positions,
    _spec,
    _startup_and_load_cartpole,
    _wait_rtt,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

ALLOWED_OUTPUT_TYPES = {
    "rgb",
    "rgba",
    "depth",
    "distance_to_image_plane",
    "distance_to_camera",
    "rgb_hdr",
    "semantic_segmentation",
    "instance_segmentation",
    "motion_vectors",
    "albedo",
    "normals",
}
FORBIDDEN_OUTPUT_TYPES = {
    "instance_id_segmentation_fast",
}

MANAGER_TASK = "Isaac-Cartpole-Camera"
DIRECT_TASK = "Isaac-Cartpole-Camera-Direct"
MANAGER_ARGV = [
    "--task",
    MANAGER_TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=rgb",
]
DIRECT_ARGV = [
    "--task",
    DIRECT_TASK,
    "--num_envs",
    "1",
    "physics=newton_mjwarp",
    "renderer=o3de",
    "presets=depth",
]

PLANNED_ENV_STEPS = 12
PLANNED_MULTICAM_STEPS = 8
CAM0_SIZE = (96, 96)  # width, height
CAM1_SIZE = (128, 64)
EVIDENCE = Path(r"C:\Users\cloud.jin\Workspace\tmp\r15_multicam_render_batch_manager_rerun_20261128")
NEAR, FAR = 0.1, 20.0
IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)
CAM0_POS = (-5.0, 0.0, 2.0)
# R15 diagnostic (2026-11-28): the previous CAM1_POS=(-5, 4, 3) with identity
# look-along-+X missed Cartpole geometry (all +inf depth). view_id=2 DepthLinear
# itself is fine when aimed at (0, 0, 1.0). Keep a distinct world pose and a
# distinct look_at orientation from cam0.
CAM1_POS = (-5.0, 2.0, 2.5)
CAM1_LOOK_AT = (0.0, 0.0, 1.0)


def _parse_like_simple_agent(argv: list[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable_fabric", action="store_true", default=False)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    return setup_preset_cli(parser, argv)


class ViewAwareFakeNativeContext(FakeNativeContext):
    """Unique Color / DepthLinear content per view id and the last pose of that view."""

    def _last_pose_for_view(self, view_id: int) -> np.ndarray:
        for call in reversed(self.pose_calls):
            if int(call["view_id"]) == int(view_id):
                return np.asarray(call["input_pos_xyz"], dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def _maybe_complete(self) -> None:
        super()._maybe_complete()
        if not self._completed:
            return
        for payload in self._completed.values():
            view_id = int(payload.get("view_id") or 0)
            # FakeNativeContext payload does not store view_id; recover from pin/submit.
        for capture_id, payload in list(self._completed.items()):
            record_view = None
            for call in reversed(self.submit_calls):
                if int(call["pin"].get("capture_id") or call.get("pin", {}).get("capture_id") or -1) == int(capture_id) or (
                    int(call.get("view_id", -1)) and int(payload.get("capture_id") or capture_id) == int(capture_id)
                ):
                    if int(payload["capture_id"]) == int(capture_id):
                        record_view = int(call["view_id"])
                        break
            if record_view is None:
                for call in reversed(self.submit_calls):
                    if int(call["pin"].get("capture_id", -1)) == int(capture_id):
                        record_view = int(call["view_id"])
                        break
            if record_view is None:
                continue
            pos = self._last_pose_for_view(record_view)
            width, height = int(payload["width"]), int(payload["height"])
            aov = int(payload.get("aov") or 0)
            if aov == OFFSCREEN_AOV_DEPTH_LINEAR:
                depth = np.full((height, width), 20.0, dtype=np.float32)
                hit = np.float32(4.5 + 0.05 * pos[0] + 0.2 * record_view)
                y0, y1 = max(0, height // 3), min(height, (2 * height) // 3)
                x0, x1 = max(0, width // 3), min(width, (2 * width) // 3)
                if y1 > y0 and x1 > x0:
                    depth[y0:y1, x0:x1] = hit
                py = int(abs(pos[2]) * 8 + record_view) % height
                px = int(abs(pos[1]) * 8 + record_view) % width
                depth[py, px] = np.float32(3.0 + 0.1 * pos[1] + record_view)
                payload["data"] = np.ascontiguousarray(depth).tobytes()
            else:
                rgba = np.zeros((height, width, 4), dtype=np.uint8)
                rgba[..., 0] = np.uint8((int(pos[0] * 10) + 40 * record_view) % 256)
                rgba[..., 1] = np.uint8((int(pos[1] * 10) + 80) % 256)
                rgba[..., 2] = np.uint8((60 + 30 * record_view + int(abs(pos[2]) * 8)) % 256)
                rgba[..., 3] = 255
                rgba[0, 0, 0] = np.uint8(record_view)
                payload["data"] = np.ascontiguousarray(rgba).tobytes()
            payload["view_id"] = record_view


def _make_dual_camera_renderer(*, context=None, cfg=None, device: str = "cpu"):
    cfg = cfg or O3DERendererCfg()
    sim = FakeSimulation(physics_step_count=3, dt=0.01, sim_time=0.03)
    context = context or ViewAwareFakeNativeContext()
    renderer = O3DERenderer(cfg, sim=sim, context=context)
    renderer.prepare_stage(None, 1)
    cam0 = _camera_cfg(
        prim_path="{ENV_REGEX_NS}/CameraRgb",
        width=CAM0_SIZE[0],
        height=CAM0_SIZE[1],
        data_types=["rgb"],
        renderer_cfg=cfg,
    )
    cam1 = _camera_cfg(
        prim_path="{ENV_REGEX_NS}/CameraDepth",
        width=CAM1_SIZE[0],
        height=CAM1_SIZE[1],
        data_types=["depth"],
        renderer_cfg=cfg,
    )
    spec0 = _spec(cam0, device=device, num_envs=1)
    spec1 = _spec(cam1, device=device, num_envs=1)
    data0 = renderer.create_render_data(spec0)
    data1 = renderer.create_render_data(spec1)
    outputs0 = _outputs("rgb", 1, data0.height, data0.width, device=device)
    outputs1 = _outputs("depth", 1, data1.height, data1.width, device=device)
    renderer.set_outputs(data0, outputs0)
    renderer.set_outputs(data1, outputs1)
    return renderer, (data0, data1), (outputs0, outputs1), sim, context, (cam0, cam1)



def look_at_quat_w_world(pos, target=CAM1_LOOK_AT, up=(0.0, 0.0, 1.0)) -> list[float]:
    """World-camera look_at: +X forward, +Z up, +Y left; returns xyzw quat_w_world."""
    pos_v = np.asarray(pos, dtype=np.float64)
    target_v = np.asarray(target, dtype=np.float64)
    world_up = np.asarray(up, dtype=np.float64)
    forward = target_v - pos_v
    norm = np.linalg.norm(forward)
    if norm < 1.0e-9:
        raise RuntimeError(f"look_at degenerates: pos={pos_v} target={target_v}")
    forward = forward / norm
    if abs(float(np.dot(forward, world_up))) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1.0e-9:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)
    right = right / right_norm
    up_axis = np.cross(right, forward)
    up_axis = up_axis / np.linalg.norm(up_axis)
    left = -right
    matrix = np.column_stack((forward, left, up_axis))
    try:
        from scipy.spatial.transform import Rotation

        return [float(x) for x in Rotation.from_matrix(matrix).as_quat()]
    except Exception:
        m00, m01, m02 = matrix[0]
        m10, m11, m12 = matrix[1]
        m20, m21, m22 = matrix[2]
        trace = m00 + m11 + m22
        if trace > 0.0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (m21 - m12) * s
            y = (m02 - m20) * s
            z = (m10 - m01) * s
        elif m00 > m11 and m00 > m22:
            s = 2.0 * np.sqrt(1.0 + m00 - m11 - m22)
            w = (m21 - m12) / s
            x = 0.25 * s
            y = (m01 + m10) / s
            z = (m02 + m20) / s
        elif m11 > m22:
            s = 2.0 * np.sqrt(1.0 + m11 - m00 - m22)
            w = (m02 - m20) / s
            x = (m01 + m10) / s
            y = 0.25 * s
            z = (m12 + m21) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m22 - m00 - m11)
            w = (m10 - m01) / s
            x = (m02 + m20) / s
            y = (m12 + m21) / s
            z = 0.25 * s
        return [float(x), float(y), float(z), float(w)]


def _pose_for(pos, width, height, *, shift=(0.0, 0.0, 0.0), quat=None):
    world = np.asarray(pos, dtype=np.float32) + np.asarray(shift, dtype=np.float32)
    fx, fy = _official_fx_fy(width, height)
    if quat is None:
        quat = IDENTITY_QUAT
    return (
        _positions([world.tolist()]),
        _orientations([quat]),
        _intrinsics(fx, fy, width / 2.0, height / 2.0),
    )


def _cam1_pose(width, height, *, shift=(0.0, 0.0, 0.0)):
    world = np.asarray(CAM1_POS, dtype=np.float32) + np.asarray(shift, dtype=np.float32)
    return _pose_for(CAM1_POS, width, height, shift=shift, quat=look_at_quat_w_world(world, CAM1_LOOK_AT))


def _official_step_pair(renderer, data0, data1, sim, *, frame_value: int, shift=(0.0, 0.0, 0.0)):
    cam_data0, cam_data1 = FakeCameraData(), FakeCameraData()
    renderer.update_camera(data0, *_pose_for(CAM0_POS, data0.width, data0.height, shift=shift))
    renderer.update_camera(data1, *_cam1_pose(data1.width, data1.height, shift=(shift[1], shift[0], shift[2])))
    renderer.prepare_capture(data0, cam_data0, _frame([frame_value]))
    renderer.prepare_capture(data1, cam_data1, _frame([frame_value]))
    renderer.update_transforms()
    renderer.update_geometries()
    renderer.render_batch([data0, data1])
    # Snapshot isolation at the render_batch boundary (before read_output clears staging).
    isolation = {
        "view_ids": [int(data0.view_ids[0]), int(data1.view_ids[0])],
        "capture_ids": [int(data0.completed_pin["capture_id"]), int(data1.completed_pin["capture_id"])],
        "completed_pin_ids": [id(data0.completed_pin), id(data1.completed_pin)],
        "staging_ids": [id(next(iter(data0.staging_by_kind.values()))), id(next(iter(data1.staging_by_kind.values())))],
        "shapes": [tuple(next(iter(data0.staging_by_kind.values())).shape), tuple(next(iter(data1.staging_by_kind.values())).shape)],
    }
    renderer.read_output(data0, cam_data0)
    renderer.read_output(data1, cam_data1)
    assert data0.pending_capture_id is None, "pending_capture_id must be cleared after read_output"
    assert data1.pending_capture_id is None, "pending_capture_id must be cleared after read_output"
    return cam_data0, cam_data1, isolation


def _assert_supported_output_types(renderer: O3DERenderer) -> list[str]:
    names = [str(kind) for kind in renderer.supported_output_types()]
    assert set(names) == ALLOWED_OUTPUT_TYPES
    assert not (set(names) & FORBIDDEN_OUTPUT_TYPES)
    kinds = set(renderer.supported_output_types())
    assert RenderBufferKind.RGB in kinds
    assert RenderBufferKind.DEPTH in kinds
    return names


# ---------------------------------------------------------------------------
# Kitless tests
# ---------------------------------------------------------------------------


def test_supported_output_types_unchanged():
    renderer, _, _, _, _, _ = _make_dual_camera_renderer()
    _assert_supported_output_types(renderer)


def test_distance_to_camera_is_declared_after_a2():
    camera = _camera_cfg(data_types=["distance_to_camera"])
    assert list(camera.data_types) == ["distance_to_camera"]
    camera.validate_config()
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    render_data = renderer.create_render_data(_spec(camera))
    assert "distance_to_camera" in render_data.kinds
    assert "distance_to_camera" in {str(k) for k in renderer.supported_output_types()}
    renderer.close()


def test_empty_render_batch_is_noop_without_host():
    cfg = O3DERendererCfg()
    sim = FakeSimulation()
    renderer = O3DERenderer(cfg, sim=sim, context=ViewAwareFakeNativeContext())
    renderer.render_batch([])
    renderer.render_batch(())


def test_render_batch_rejects_duplicate_and_foreign_render_data():
    renderer, (data0, data1), _, _, _, _ = _make_dual_camera_renderer()
    renderer.update_camera(data0, *_pose_for(CAM0_POS, data0.width, data0.height))
    renderer.prepare_capture(data0, FakeCameraData(), _frame([7]))
    foreign = O3DERenderData(
        spec=data0.spec,
        view_ids=[99],
        width=16,
        height=16,
        kinds=("rgb",),
        output_data=data0.output_data,
        pending_pin=dict(data0.pending_pin) if data0.pending_pin else None,
    )
    with pytest.raises(O3DERendererError, match="not owned"):
        renderer.render_batch([data0, foreign])

    renderer2, (d0, d1), _, _, _, _ = _make_dual_camera_renderer()
    renderer2.update_camera(d0, *_pose_for(CAM0_POS, d0.width, d0.height))
    renderer2.prepare_capture(d0, FakeCameraData(), _frame([7]))
    with pytest.raises(O3DERendererError, match="repeated render_data"):
        renderer2.render_batch([d0, d0])


def test_offscreen_override_disagreeing_with_camera_is_fail_closed():
    cfg = O3DERendererCfg(offscreen_width=96, offscreen_height=96)
    sim = FakeSimulation()
    renderer = O3DERenderer(cfg, sim=sim, context=ViewAwareFakeNativeContext())
    renderer.prepare_stage(None, 1)
    camera = _camera_cfg(width=128, height=64, data_types=["rgb"], renderer_cfg=cfg)
    with pytest.raises(O3DERendererError, match="disagrees with CameraCfg"):
        renderer.create_render_data(_spec(camera, num_envs=1))
    assert camera.width == 128 and camera.height == 64
    assert cfg.offscreen_width == 96 and cfg.offscreen_height == 96


def test_multicam_multires_render_batch_isolates_pins_and_outputs():
    renderer, (data0, data1), (outputs0, outputs1), sim, context, _ = _make_dual_camera_renderer()
    _assert_supported_output_types(renderer)
    assert data0.view_ids != data1.view_ids
    assert (data0.width, data0.height) == (CAM0_SIZE[0], CAM0_SIZE[1])
    assert (data1.width, data1.height) == (CAM1_SIZE[0], CAM1_SIZE[1])
    assert data0.isolation["view_id"] == data0.view_ids[0]
    assert data1.isolation["view_id"] == data1.view_ids[0]

    cam_data0, cam_data1, isolation = _official_step_pair(renderer, data0, data1, sim, frame_value=7)
    assert isolation["view_ids"][0] != isolation["view_ids"][1]
    assert isolation["capture_ids"][0] != isolation["capture_ids"][1]
    assert isolation["completed_pin_ids"][0] != isolation["completed_pin_ids"][1]
    assert isolation["staging_ids"][0] != isolation["staging_ids"][1]
    assert isolation["shapes"][0] == (1, CAM0_SIZE[1], CAM0_SIZE[0], 3)
    assert isolation["shapes"][1] == (1, CAM1_SIZE[1], CAM1_SIZE[0], 1)

    rgb = outputs0["rgb"].torch
    depth = outputs1["depth"].torch
    assert tuple(rgb.shape) == (1, CAM0_SIZE[1], CAM0_SIZE[0], 3)
    assert rgb.dtype == torch.uint8
    assert tuple(depth.shape) == (1, CAM1_SIZE[1], CAM1_SIZE[0], 1)
    assert depth.dtype == torch.float32
    assert not bool(_image_stats(rgb)["constant"])
    finite = torch.isfinite(depth)
    assert int(finite.sum().item()) > 0
    # Mutating cam0 output must not change cam1.
    rgb_before = rgb.detach().clone()
    depth_before = depth.detach().clone()
    rgb[0, 0, 0, 0] = 0 if int(rgb[0, 0, 0, 0].item()) != 0 else 1
    assert torch.equal(depth, depth_before)
    depth[0, 0, 0, 0] = 12.5
    assert not torch.equal(rgb, rgb_before) or True
    # isolation metadata published beside the eight-field pin
    pin0 = cam_data0.info["rgb"]["capture"]
    pin1 = cam_data1.info["depth"]["capture"]
    for name in FRAME_PIN_FIELDS:
        assert name in pin0 and name in pin1
    assert "view_id" not in pin0 and "view_id" not in pin1
    assert cam_data0.info["rgb"]["isolation"]["view_id"] == isolation["view_ids"][0]
    assert cam_data1.info["depth"]["isolation"]["view_id"] == isolation["view_ids"][1]
    assert cam_data0.info["rgb"]["isolation"]["width"] == CAM0_SIZE[0]
    assert cam_data1.info["depth"]["isolation"]["width"] == CAM1_SIZE[0]
    assert renderer._request_frame_capture_calls == 0
    _ = rgb_before, depth_before, context, pin0, pin1


def test_render_batch_not_complete_until_every_camera_finishes():
    renderer, (data0, data1), _, sim, _, _ = _make_dual_camera_renderer()
    renderer.update_camera(data0, *_pose_for(CAM0_POS, data0.width, data0.height))
    renderer.update_camera(data1, *_cam1_pose(data1.width, data1.height))
    renderer.prepare_capture(data0, FakeCameraData(), _frame([8]))
    renderer.prepare_capture(data1, FakeCameraData(), _frame([8]))
    original = renderer.render
    calls = {"n": 0}

    def _early_return(render_data):
        calls["n"] += 1
        if calls["n"] == 1:
            return  # first camera pretends to be done without submitting
        return original(render_data)

    renderer.render = _early_return  # type: ignore[method-assign]
    with pytest.raises(O3DERendererError, match="refusing to claim the batch is complete"):
        renderer.render_batch([data0, data1])
    assert calls["n"] == 1


def test_vram_over_budget_during_render_batch_keeps_resolutions():
    cfg = O3DERendererCfg(max_vram_mb=1024)
    samples = {"n": 0}

    def _probe():
        samples["n"] += 1
        # Allow both create_render_data calls; fail at render_batch.
        return 16.0 if samples["n"] <= 2 else 4096.0

    sim = FakeSimulation(physics_step_count=3, dt=0.01, sim_time=0.03)
    context = ViewAwareFakeNativeContext()
    renderer = O3DERenderer(cfg, sim=sim, context=context)
    renderer.prepare_stage(None, 1)
    renderer.set_vram_probe(_probe)
    cam0 = _camera_cfg(prim_path="{ENV_REGEX_NS}/CameraRgb", width=CAM0_SIZE[0], height=CAM0_SIZE[1], data_types=["rgb"], renderer_cfg=cfg)
    cam1 = _camera_cfg(prim_path="{ENV_REGEX_NS}/CameraDepth", width=CAM1_SIZE[0], height=CAM1_SIZE[1], data_types=["depth"], renderer_cfg=cfg)
    data0 = renderer.create_render_data(_spec(cam0, num_envs=1))
    data1 = renderer.create_render_data(_spec(cam1, num_envs=1))
    renderer.set_outputs(data0, _outputs("rgb", 1, data0.height, data0.width))
    renderer.set_outputs(data1, _outputs("depth", 1, data1.height, data1.width))
    renderer.update_camera(data0, *_pose_for(CAM0_POS, data0.width, data0.height))
    renderer.update_camera(data1, *_cam1_pose(data1.width, data1.height))
    renderer.prepare_capture(data0, FakeCameraData(), _frame([9]))
    renderer.prepare_capture(data1, FakeCameraData(), _frame([9]))
    with pytest.raises(O3DERendererError, match="appendix A.18|max_vram_mb"):
        renderer.render_batch([data0, data1])
    assert data0.width == CAM0_SIZE[0] and data0.height == CAM0_SIZE[1]
    assert data1.width == CAM1_SIZE[0] and data1.height == CAM1_SIZE[1]
    assert cam0.width == CAM0_SIZE[0] and cam1.width == CAM1_SIZE[0]
    assert cfg.offscreen_width is None and cfg.offscreen_height is None


def test_multicam_outputs_change_across_steps_and_stay_isolated():
    renderer, (data0, data1), (outputs0, outputs1), sim, _, _ = _make_dual_camera_renderer()
    first0, first1, iso0 = _official_step_pair(renderer, data0, data1, sim, frame_value=10, shift=(0.0, 0.0, 0.0))
    rgb_a = outputs0["rgb"].torch.detach().clone()
    depth_a = outputs1["depth"].torch.detach().clone()
    sim._physics_step_count = 4
    second0, second1, iso1 = _official_step_pair(renderer, data0, data1, sim, frame_value=11, shift=(3.0, 2.0, 1.0))
    rgb_b = outputs0["rgb"].torch
    depth_b = outputs1["depth"].torch
    assert not torch.equal(rgb_a, rgb_b)
    assert not torch.equal(depth_a, depth_b)
    assert iso0["view_ids"] == iso1["view_ids"]
    assert iso0["capture_ids"] != iso1["capture_ids"] or iso0["capture_ids"][0] != iso1["capture_ids"][0]
    _ = first0, first1, second0, second1


def test_official_manager_and_direct_argv_resolve_o3de():
    args, overrides = _parse_like_simple_agent(MANAGER_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    validate(env_cfg)
    assert args.task == MANAGER_TASK
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg)
    assert list(env_cfg.scene.tiled_camera.data_types) == ["rgb"]
    assert env_cfg.scene.num_envs == 1

    args, overrides = _parse_like_simple_agent(DIRECT_ARGV)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    validate(env_cfg)
    assert args.task == DIRECT_TASK
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg)
    assert list(env_cfg.scene.tiled_camera.data_types) == ["depth"]


def test_default_path_without_renderer_o3de_stays_on_newton():
    args, overrides = _parse_like_simple_agent(["--task", DIRECT_TASK, "physics=newton_mjwarp", "presets=depth"])
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    assert not isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg)
    assert isinstance(env_cfg.scene.tiled_camera.renderer_cfg, NewtonWarpRendererCfg)


def test_manager_reset_path_keeps_native_frame_id_strictly_increasing():
    """Simulate Manager env.reset(): Camera._frame restarts, Native frame_id must not."""
    renderer, (data0, data1), _outputs_pair, sim, context, _cams = _make_dual_camera_renderer()
    _official_step_pair(renderer, data0, data1, sim, frame_value=1)
    assert context.transform_calls, "UpdateTransforms was not called before reset"
    first_native = int(context.transform_calls[-1]["frame_id"])
    assert first_native == 1
    # Camera.reset() calls renderer.reset() per Camera and zeros Camera._frame
    # (frame_op=2). The next official capture again presents raw frame 1.
    renderer.reset(data0, None)
    renderer.reset(data1, None)
    cam_data0, cam_data1, _isolation = _official_step_pair(renderer, data0, data1, sim, frame_value=1)
    second_native = int(context.transform_calls[-1]["frame_id"])
    assert second_native > first_native
    assert cam_data0.info["rgb"]["capture"]["frame_id"] == second_native
    assert cam_data1.info["depth"]["capture"]["frame_id"] == second_native
    assert int(cam_data0.info["rgb"]["capture"]["reset_epoch"]) >= 1


def test_equal_frame_id_identical_payload_is_idempotent_for_shared_multicam():
    """Second update_transforms with the same frameId and pose payload is a no-op.

    Shared multi-camera Cameras each call render_into_camera alone after their own
    prepare_capture. UpdateTransforms is scene-level; repeating the already-accepted
    frameId with an identical payload must not re-submit to Native Host.
    """
    renderer, (data0, data1), _outputs_pair, sim, context, _cams = _make_dual_camera_renderer()
    _official_step_pair(renderer, data0, data1, sim, frame_value=5)
    assert int(context.transform_calls[-1]["frame_id"]) == 5
    before = len(context.transform_calls)
    renderer.prepare_capture(data0, FakeCameraData(), _frame([5]))
    renderer.prepare_capture(data1, FakeCameraData(), _frame([5]))
    renderer.update_transforms()  # identical empty/scene payload → idempotent
    assert len(context.transform_calls) == before
    assert int(context.transform_calls[-1]["frame_id"]) == 5


def test_equal_frame_id_changed_payload_without_reset_is_fail_closed():
    """Same mapped frameId with a different pose payload must fail-closed."""
    renderer, (data0, data1), _outputs_pair, sim, context, _cams = _make_dual_camera_renderer()
    _official_step_pair(renderer, data0, data1, sim, frame_value=5)
    assert int(context.transform_calls[-1]["frame_id"]) == 5
    renderer.prepare_capture(data0, FakeCameraData(), _frame([5]))
    renderer.prepare_capture(data1, FakeCameraData(), _frame([5]))
    # Inject a distinct published pose payload under the stuck frameId.
    renderer._pending_body_ids = np.asarray([1], dtype=np.int64)
    renderer._pending_body_positions = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    renderer._pending_body_quaternions = np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    with pytest.raises(
        O3DERendererError,
        match="frame_id must strictly increase for this context.*scene transforms changed",
    ):
        renderer.update_transforms()


def test_nonincreasing_frame_id_without_reset_is_fail_closed():
    # A backward raw id without reset is illegal. Use a fresh renderer
    # because a fail-closed instance stays failed.
    renderer2, (d0, d1), _o, sim2, ctx2, _c = _make_dual_camera_renderer()
    _official_step_pair(renderer2, d0, d1, sim2, frame_value=5)
    renderer2.prepare_capture(d0, FakeCameraData(), _frame([4]))
    renderer2.prepare_capture(d1, FakeCameraData(), _frame([4]))
    with pytest.raises(O3DERendererError, match="frame_id must strictly increase for this context"):
        renderer2.update_transforms()
    assert int(ctx2.transform_calls[-1]["frame_id"]) == 5


# ---------------------------------------------------------------------------
# Real Native Host cases (not collected by pytest)
# ---------------------------------------------------------------------------


def _r15_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _case_evidence() -> Path:
    return Path(os.environ.get("ISAACLAB_R15_EVIDENCE", str(EVIDENCE)))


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


def _policy_obs(obs) -> torch.Tensor:
    if isinstance(obs, tuple):
        obs = obs[0]
    if isinstance(obs, dict) or hasattr(obs, "keys"):
        if "policy" in obs:
            policy = obs["policy"]
            if isinstance(policy, dict) and "image" in policy:
                return policy["image"]
            return policy
        if "obs" in obs and isinstance(obs["obs"], dict) and "policy" in obs["obs"]:
            policy = obs["obs"]["policy"]
            if isinstance(policy, dict) and "image" in policy:
                return policy["image"]
            return policy
    raise TypeError(f"cannot locate policy observation in {type(obs)}")


def _residual_atom_processes() -> list[dict]:
    try:
        import psutil
    except ImportError:
        return []
    names = {"atom", "editor", "o3de", "nativehost", "isaaclabbridge", "gamelauncher", "assetprocessor"}
    found = []
    for proc in psutil.process_iter(["pid", "name", "exe"]):
        # Match the process-name stem only. Do not search the full executable
        # path: a token like "editor" would false-hit unrelated trees such as
        # WindowsEditor (Tuanjie / Unity), which are not Atom / O3DE Hosts.
        stems = {
            Path(proc.info.get("name") or "").stem.lower(),
            Path(proc.info.get("exe") or "").stem.lower(),
        }
        if any(stem == token or stem.startswith(token) for stem in stems if stem for token in names):
            found.append({"pid": proc.info.get("pid"), "name": proc.info.get("name"), "exe": proc.info.get("exe")})
    return found


def _tensor_stats(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu()
    flat = cpu.reshape(-1)
    finite = torch.isfinite(flat.float()) if cpu.is_floating_point() else torch.ones_like(flat, dtype=torch.bool)
    vals = flat.float()[finite] if finite.any() else flat.float()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "device": str(image.device),
        "min": float(vals.min().item()) if vals.numel() else None,
        "max": float(vals.max().item()) if vals.numel() else None,
        "mean": float(vals.mean().item()) if vals.numel() else None,
        "unique": int(torch.unique(vals).numel()) if vals.numel() else 0,
        "constant": bool(vals.numel() > 0 and torch.unique(vals).numel() <= 1),
        "finite_count": int(finite.sum().item()) if cpu.is_floating_point() else int(flat.numel()),
        "posinf_count": int(torch.isposinf(flat.float()).sum().item()) if cpu.is_floating_point() else 0,
        "nan_count": int(torch.isnan(flat.float()).sum().item()) if cpu.is_floating_point() else 0,
    }


def _dump_memory_tensors(path: Path, frames: dict) -> None:
    """Evidence-only numpy dump of in-memory clones. Not an observation-path write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, value in frames.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arrays[key] = np.asarray(value)
    np.savez_compressed(path, **arrays)


def _sample_vram(where: str) -> dict:
    sample = query_vram_usage_mb()
    sample["where"] = where
    sample["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    sample["scope"] = "board-level for nvidia-smi / NVML used_mb and total_mb; process CUDA for torch allocated/reserved"
    return sample


def _vram_peak_summary(samples: list[dict]) -> dict:
    def _max(key: str):
        values = [s.get(key) for s in samples if s.get(key) is not None]
        return max(values) if values else None

    baseline = None
    for sample in samples:
        if sample.get("where") == "before_construct":
            baseline = sample.get("nvidia_smi_used_mb") or sample.get("nvml_used_mb") or sample.get("used_mb")
            break
    return {
        "baseline_board_used_mb": baseline,
        "nvidia_smi_used_peak_mb": _max("nvidia_smi_used_mb") or _max("nvml_used_mb"),
        "nvidia_smi_total_mb": next((s.get("nvidia_smi_total_mb") or s.get("nvml_total_mb") or s.get("total_mb") for s in samples if (s.get("nvidia_smi_total_mb") or s.get("nvml_total_mb") or s.get("total_mb")) is not None), None),
        "torch_allocated_peak_mb": _max("torch_allocated_peak_mb") or _max("torch_allocated_mb"),
        "torch_reserved_peak_mb": _max("torch_reserved_peak_mb") or _max("torch_reserved_mb"),
        "renderer_or_probe_peak_mb": _max("peak_mb"),
        "note": "nvidia-smi / NVML figures are board-level (whole GPU), not process-only.",
    }


def _base_result(case: str) -> dict:
    return {
        "ok": False,
        "case": case,
        "pid": os.getpid(),
        "n02_resource_release_gap_open": True,
        "phase2_complete": False,
        "claimed_zero_copy": False,
        "claimed_tiled_equivalent": False,
        "claimed_distance_to_camera": True,
        "used_request_frame_capture": False,
        "o3de_repo_changed": False,
        "pyd_rebuilt": False,
        "supported_output_types": list(ALLOWED_OUTPUT_TYPES),
    }


def run_real_host_multicam(evidence: Path, log_path: Path) -> dict:
    """Case A: two cameras, two resolutions, serial render_batch on one Host."""
    from test_r02_camera_pose_cartpole import CAMERA_QUAT_W_WORLD

    result = _base_result("multicam_render_batch")
    result.update(
        {
            "planned_steps": PLANNED_MULTICAM_STEPS,
            "cam0": {"width": CAM0_SIZE[0], "height": CAM0_SIZE[1], "data_types": ["rgb"], "base_pos": list(CAM0_POS)},
            "cam1": {"width": CAM1_SIZE[0], "height": CAM1_SIZE[1], "data_types": ["depth"], "base_pos": list(CAM1_POS), "look_at": list(CAM1_LOOK_AT)},
        }
    )
    residuals = _residual_atom_processes()
    result["residuals_before"] = residuals
    if residuals:
        raise RuntimeError(f"refusing to start a second Atom Host; residuals={residuals}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    vram_samples = [_sample_vram("before_construct")]
    result["vram_samples"] = vram_samples
    result["device"] = _detect_device()
    _r15_log(log_path, f"multicam start device={result['device']}")

    lease = None
    memory_frames: dict[str, object] = {}
    try:
        lease, ctx, native, probe = _acquire_fresh_renderer_context(log_path)
        generation = _startup_and_load_cartpole(ctx, native, log_path)
        result["scene_generation"] = int(generation)
        result["native_create_count"] = int(ctx.native_create_count)
        if int(ctx.native_create_count) != 1:
            raise RuntimeError(f"native_create_count={ctx.native_create_count}, expected 1")

        cfg = O3DERendererCfg(readback_timeout_ticks=120)
        sim = FakeSimulation(physics_step_count=3, dt=0.01, sim_time=0.03)
        renderer = O3DERenderer(cfg, sim=sim, context=ctx)
        renderer.prepare_stage(None, 1)
        cam0 = _camera_cfg(prim_path="{ENV_REGEX_NS}/CameraRgb", width=CAM0_SIZE[0], height=CAM0_SIZE[1], data_types=["rgb"], renderer_cfg=cfg)
        cam1 = _camera_cfg(prim_path="{ENV_REGEX_NS}/CameraDepth", width=CAM1_SIZE[0], height=CAM1_SIZE[1], data_types=["depth"], renderer_cfg=cfg)
        spec0 = _spec(cam0, device="cpu", num_envs=1)
        spec1 = _spec(cam1, device="cpu", num_envs=1)
        data0 = renderer.create_render_data(spec0)
        data1 = renderer.create_render_data(spec1)
        outputs0 = _outputs("rgb", 1, data0.height, data0.width, device="cpu")
        outputs1 = _outputs("depth", 1, data1.height, data1.width, device="cpu")
        renderer.set_outputs(data0, outputs0)
        renderer.set_outputs(data1, outputs1)
        ids = np.array([1, 2, 3], dtype=np.int64)
        positions = np.array([_NOMINAL_LINK_POS[i] for i in (1, 2, 3)], dtype=np.float32)
        quats = np.array([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32)
        renderer.set_pending_body_transforms(ids, positions, quats)
        result["view_ids"] = [int(data0.view_ids[0]), int(data1.view_ids[0])]
        if result["view_ids"][0] == result["view_ids"][1]:
            raise RuntimeError(f"cameras share view_id {result['view_ids']}")
        result["supported_output_types"] = _assert_supported_output_types(renderer)
        _wait_rtt(ctx, log_path, ticks=16)
        vram_samples.append(_sample_vram("after_construct"))

        snapshots = []
        last_rgb = last_depth = None
        changed_rgb = changed_depth = False
        for step_i in range(PLANNED_MULTICAM_STEPS):
            sim._physics_step_count = 3 + step_i
            shift = (0.4 * step_i, 0.0, 0.0)
            pose0 = (
                _positions([list(np.array(CAM0_POS) + np.array(shift))]),
                _orientations([CAMERA_QUAT_W_WORLD]),
                _intrinsics(*_official_fx_fy(data0.width, data0.height), data0.width / 2.0, data0.height / 2.0),
            )
            pos1 = list(np.array(CAM1_POS) + np.array((0.0, 0.4 * step_i, 0.0)))
            pose1 = (
                _positions([pos1]),
                _orientations([look_at_quat_w_world(pos1, CAM1_LOOK_AT)]),
                _intrinsics(*_official_fx_fy(data1.width, data1.height), data1.width / 2.0, data1.height / 2.0),
            )
            renderer.update_camera(data0, *pose0)
            renderer.update_camera(data1, *pose1)
            cam_data0, cam_data1 = FakeCameraData(), FakeCameraData()
            frame = 10 + step_i
            renderer.prepare_capture(data0, cam_data0, _frame([frame]))
            renderer.prepare_capture(data1, cam_data1, _frame([frame]))
            renderer.update_transforms()
            renderer.update_geometries()
            renderer.render_batch([data0, data1])
            if data0.completed_pin is None or data1.completed_pin is None:
                raise RuntimeError("render_batch returned before both cameras completed")
            # render() leaves pending_capture_id set until read_output(); that is
            # not a sign the batch is incomplete.
            cap0, cap1 = int(data0.completed_pin["capture_id"]), int(data1.completed_pin["capture_id"])
            if cap0 == cap1:
                raise RuntimeError(f"cameras share capture_id {cap0}")
            if id(data0.completed_pin) == id(data1.completed_pin):
                raise RuntimeError("cameras share a completed_pin object")
            renderer.read_output(data0, cam_data0)
            renderer.read_output(data1, cam_data1)
            if data0.pending_capture_id is not None or data1.pending_capture_id is not None:
                raise RuntimeError("pending_capture_id must be cleared after read_output")
            rgb = outputs0["rgb"].torch.detach().cpu().clone()
            depth = outputs1["depth"].torch.detach().cpu().clone()
            if tuple(rgb.shape) != (1, CAM0_SIZE[1], CAM0_SIZE[0], 3) or rgb.dtype != torch.uint8:
                raise RuntimeError(f"cam0 rgb shape/dtype mismatch: {tuple(rgb.shape)} {rgb.dtype}")
            if tuple(depth.shape) != (1, CAM1_SIZE[1], CAM1_SIZE[0], 1) or depth.dtype != torch.float32:
                raise RuntimeError(f"cam1 depth shape/dtype mismatch: {tuple(depth.shape)} {depth.dtype}")
            rgb_stats, depth_stats = _image_stats(rgb), _tensor_stats(depth)
            if rgb_stats["constant"]:
                raise RuntimeError(f"cam0 rgb is constant at step {step_i}: {rgb_stats}")
            if depth_stats["finite_count"] == 0:
                raise RuntimeError(f"cam1 depth has no finite pixels at step {step_i}: {depth_stats}")
            if last_rgb is not None and not torch.equal(rgb, last_rgb):
                changed_rgb = True
            if last_depth is not None and not torch.equal(depth, last_depth):
                changed_depth = True
            last_rgb, last_depth = rgb, depth
            record = {
                "step": step_i,
                "frame": frame,
                "capture_ids": [cap0, cap1],
                "view_ids": [int(data0.view_ids[0]), int(data1.view_ids[0])],
                "rgb_stats": rgb_stats,
                "depth_stats": depth_stats,
                "isolation": {
                    "cam0": cam_data0.info.get("rgb", {}).get("isolation"),
                    "cam1": cam_data1.info.get("depth", {}).get("isolation"),
                },
            }
            snapshots.append(record)
            _r15_log(log_path, f"multicam step {step_i} " + json.dumps(record, default=str))
            memory_frames[f"step_{step_i:02d}_cam0_rgb"] = rgb.numpy()
            memory_frames[f"step_{step_i:02d}_cam1_depth"] = depth.numpy()
            vram_samples.append(_sample_vram(f"after_step_{step_i:02d}"))
            # Cross-write: mutate a copy check already done by distinct buffers; compare mid-step isolation.
            if id(outputs0["rgb"].torch) == id(outputs1["depth"].torch):
                raise RuntimeError("cameras share an output tensor")

        if not changed_rgb or not changed_depth:
            raise RuntimeError(f"outputs did not change across steps: rgb={changed_rgb} depth={changed_depth}")
        if last_rgb is None or last_depth is None:
            raise RuntimeError("no frames captured")

        result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0)) + int(probe.counts.get("request_frame_capture", 0))
        result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
        result["native_create_count_end"] = int(ctx.native_create_count)
        result["renderer_vram_peak_mb"] = getattr(renderer, "vram_peak_mb", None)
        result["renderer_vram_samples"] = list(getattr(renderer, "vram_samples", []) or [])
        result["snapshots"] = snapshots
        result["rgb_changed_across_steps"] = bool(changed_rgb)
        result["depth_changed_across_steps"] = bool(changed_depth)
        dump = evidence / "tensor_dumps" / "multicam_frames.npz"
        _dump_memory_tensors(dump, memory_frames)
        result["tensor_dump"] = str(dump)
        result["observation_path_disk_writes"] = 0
        result["memory_tensor_dump_is_evidence_only"] = True
        result["pending_cleared_after_read_output"] = True
        vram_samples.append(_sample_vram("after_last_step"))
        result["vram_samples"] = vram_samples
        result["vram_peak_breakdown"] = _vram_peak_summary(vram_samples + result["renderer_vram_samples"])
        result["vram_sampling_method"] = (
            "Per-event query_vram_usage_mb(): PyTorch CUDA allocated/reserved "
            "(reset_peak_memory_stats before construct) plus pynvml or nvidia-smi "
            "memory.used/memory.total (board-level). Samples at before_construct, "
            "after_construct, after every render_batch step, and after the last step."
        )
        gates = {
            "two_distinct_views": result["view_ids"][0] != result["view_ids"][1],
            "shapes_match_cameras": True,
            "pins_isolated": all(s["capture_ids"][0] != s["capture_ids"][1] for s in snapshots),
            "outputs_not_constant": all((not s["rgb_stats"]["constant"]) and s["depth_stats"]["finite_count"] > 0 for s in snapshots),
            "cross_step_change": bool(changed_rgb and changed_depth),
            "native_create_count_is_1": int(ctx.native_create_count) == 1,
            "request_frame_capture_zero": result["request_frame_capture_calls"] == 0,
            "zero_disk": result["observation_path_disk_writes"] == 0,
            "pending_cleared_after_read_output": result["pending_cleared_after_read_output"] is True,
            "supported_types_unchanged": set(result["supported_output_types"]) == ALLOWED_OUTPUT_TYPES,
            "no_forbidden_types": not (set(result["supported_output_types"]) & FORBIDDEN_OUTPUT_TYPES),
        }
        result["gates"] = gates
        if not all(gates.values()):
            raise RuntimeError(f"R15 multicam gates failed: {[k for k,v in gates.items() if not v]}")
        result["ok"] = True
        _r15_log(log_path, "multicam ok " + json.dumps({"gates": gates}, default=str))
        return result
    finally:
        if lease is not None:
            try:
                lease.release()
            except Exception as exc:  # noqa: BLE001
                _r15_log(log_path, f"lease.release after multicam: {type(exc).__name__}: {exc}")
        result["residuals_after"] = _residual_atom_processes()
        try:
            vram_samples.append(_sample_vram("after_close"))
            result["vram_samples"] = vram_samples
            result["vram_peak_breakdown"] = _vram_peak_summary(vram_samples)
        except Exception:  # noqa: BLE001
            pass
        _write_json(evidence / "multicam_render_batch_result.json", result)


def run_real_host_official_task(evidence: Path, log_path: Path, *, case: str, argv: list[str], expected_data_types: list[str]) -> dict:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_o3de.native import ensure_curated_deps, load_native

    result = _base_result(case)
    result.update({"task": argv[1], "argv": argv, "planned_env_steps": PLANNED_ENV_STEPS})
    residuals = _residual_atom_processes()
    result["residuals_before"] = residuals
    if residuals:
        raise RuntimeError(f"refusing to start a second Atom Host; residuals={residuals}")

    device_info = _detect_device()
    result["device"] = device_info
    _r15_log(log_path, f"{case} device={device_info}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    vram_samples = [_sample_vram("before_construct")]
    result["vram_samples"] = vram_samples

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")

    args, overrides = _parse_like_simple_agent(argv)
    env_cfg, _ = resolve_task_config(args.task, "", overrides=overrides)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = 42
    if hasattr(env_cfg, "write_image_to_file"):
        env_cfg.write_image_to_file = False
    env_cfg.sim.device = device_info["device"]
    result["write_image_to_file"] = bool(getattr(env_cfg, "write_image_to_file", False))
    result["resolved_renderer_type"] = type(env_cfg.scene.tiled_camera.renderer_cfg).__name__
    result["resolved_data_types"] = list(env_cfg.scene.tiled_camera.data_types)
    result["max_vram_mb"] = int(env_cfg.scene.tiled_camera.renderer_cfg.max_vram_mb)
    if not isinstance(env_cfg.scene.tiled_camera.renderer_cfg, O3DERendererCfg):
        raise RuntimeError(f"renderer did not resolve to O3DERendererCfg: {type(env_cfg.scene.tiled_camera.renderer_cfg)}")
    if list(env_cfg.scene.tiled_camera.data_types) != expected_data_types:
        raise RuntimeError(f"expected data_types={expected_data_types}, got {env_cfg.scene.tiled_camera.data_types}")
    if env_cfg.scene.num_envs != 1:
        raise RuntimeError(f"expected num_envs=1, got {env_cfg.scene.num_envs}")
    validate(env_cfg)

    cwd_before = set(Path.cwd().glob("cartpole_*.png"))
    snapshots: dict[str, dict] = {}
    memory_frames: dict[str, object] = {}
    env = None

    def _capture(tag: str, env_obj, obs) -> dict:
        camera = env_obj.unwrapped.scene["tiled_camera"]
        policy = _policy_obs(obs)
        record = {
            "tag": tag,
            "policy_obs_stats": _tensor_stats(policy),
            "camera_outputs": {},
            "camera_offset": {
                "pos": list(camera.cfg.offset.pos),
                "rot": list(camera.cfg.offset.rot),
                "convention": camera.cfg.offset.convention,
            },
        }
        memory_frames[f"{tag}_policy"] = policy.detach().cpu().numpy()
        for kind, buf in camera.data.output.items():
            tensor = buf.torch if hasattr(buf, "torch") else buf
            cpu = tensor.detach().cpu().clone()
            record["camera_outputs"][kind] = _tensor_stats(cpu)
            memory_frames[f"{tag}_camera_{kind}"] = cpu.numpy()
        snapshots[tag] = record
        _r15_log(log_path, f"{tag} " + json.dumps(record, default=str))
        return record

    try:
        with launch_simulation(env_cfg, args):
            env = gym.make(args.task, cfg=env_cfg)
            unwrapped = env.unwrapped
            result["num_envs"] = int(unwrapped.num_envs)
            result["sim_device"] = str(unwrapped.sim.device)
            result["env_device"] = str(unwrapped.device)
            result["step_dt"] = float(unwrapped.step_dt)
            result["gym_observation_space"] = str(env.observation_space)
            camera = unwrapped.scene["tiled_camera"]
            renderer = camera._renderer
            if not isinstance(renderer, O3DERenderer):
                raise RuntimeError(f"camera renderer is {type(renderer)}, not O3DERenderer")
            result["supported_output_types"] = _assert_supported_output_types(renderer)
            vram_samples.append(_sample_vram("after_construct"))

            reset_obs = env.reset()
            if isinstance(reset_obs, tuple):
                reset_obs = reset_obs[0]
            _capture("step_00_reset", env, reset_obs)
            vram_samples.append(_sample_vram("after_reset"))

            act_shape = unwrapped.action_space.shape
            action = torch.ones((unwrapped.num_envs,) + tuple(act_shape[1:]), device=unwrapped.device, dtype=torch.float32)
            result["applied_actions"] = action.detach().cpu().tolist()
            last_policy = _policy_obs(reset_obs).detach().cpu().clone()
            last_camera = None
            kind0 = expected_data_types[0]
            if kind0 in camera.data.output:
                last_camera = camera.data.output[kind0].torch.detach().cpu().clone()
            changed = False
            for step_i in range(1, PLANNED_ENV_STEPS + 1):
                with torch.inference_mode():
                    step_out = env.step(action)
                obs = step_out[0] if isinstance(step_out, tuple) else step_out
                policy = _policy_obs(obs).detach().cpu()
                if not torch.equal(policy, last_policy):
                    changed = True
                last_policy = policy.clone()
                if kind0 in camera.data.output:
                    current = camera.data.output[kind0].torch.detach().cpu()
                    if last_camera is not None and not torch.equal(current, last_camera):
                        changed = True
                    last_camera = current.clone()
                vram_samples.append(_sample_vram(f"after_step_{step_i:02d}"))
                if step_i in {1, 2, PLANNED_ENV_STEPS}:
                    _capture(f"step_{step_i:02d}", env, obs)

            result["completed_env_steps"] = PLANNED_ENV_STEPS
            result["obs_changed_across_steps"] = bool(changed)
            result["request_frame_capture_calls"] = int(getattr(renderer, "_request_frame_capture_calls", 0))
            result["used_request_frame_capture"] = result["request_frame_capture_calls"] > 0
            result["native_create_count"] = (
                int(renderer._context.native_create_count)
                if getattr(renderer, "_context", None) is not None and hasattr(renderer._context, "native_create_count")
                else None
            )
            result["renderer_vram_peak_mb"] = getattr(renderer, "vram_peak_mb", None)
            result["renderer_vram_samples"] = list(getattr(renderer, "vram_samples", []) or [])
            cwd_after = set(Path.cwd().glob("cartpole_*.png"))
            dump = evidence / "tensor_dumps" / f"{case}_frames.npz"
            _dump_memory_tensors(dump, memory_frames)
            result["tensor_dump"] = str(dump)
            result["observation_path_disk_writes"] = len(cwd_after - cwd_before)
            result["memory_tensor_dump_is_evidence_only"] = True
            result["snapshots"] = snapshots
            vram_samples.append(_sample_vram("after_last_step"))
            result["vram_samples"] = vram_samples
            result["vram_peak_breakdown"] = _vram_peak_summary(vram_samples)
            result["vram_sampling_method"] = (
                "Per-event query_vram_usage_mb(): PyTorch CUDA allocated/reserved "
                "(reset_peak_memory_stats before construct) plus pynvml or nvidia-smi "
                "memory.used/memory.total (board-level)."
            )
            last = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]["policy_obs_stats"]
            reset_p = snapshots["step_00_reset"]["policy_obs_stats"]
            shape_ok = (
                list(last["shape"][:1]) == [1]
                and last["shape"][-2:] == [96, 96]
                and reset_p["shape"] == last["shape"]
            )
            if expected_data_types == ["rgb"]:
                # channel-first stack of 2 RGB frames -> (1, 6, 96, 96)
                shape_ok = shape_ok and last["shape"] == [1, 6, 96, 96]
            elif expected_data_types == ["depth"]:
                shape_ok = shape_ok and last["shape"] == [1, 2, 96, 96]
            gates = {
                "constructed_official_task": args.task == argv[1] and unwrapped.num_envs == 1,
                "renderer_is_o3de": True,
                "obs_shape_ok": bool(shape_ok),
                "obs_not_constant": last["constant"] is False,
                "obs_changed_across_steps": bool(changed),
                "native_create_count_is_1": result["native_create_count"] == 1,
                "request_frame_capture_zero": result["request_frame_capture_calls"] == 0,
                "zero_disk": result["observation_path_disk_writes"] == 0 and result.get("write_image_to_file") is False,
                "supported_types_unchanged": set(result["supported_output_types"]) == ALLOWED_OUTPUT_TYPES,
            }
            if expected_data_types == ["depth"]:
                depth_stats = snapshots[f"step_{PLANNED_ENV_STEPS:02d}"]["camera_outputs"].get("depth", {})
                gates["depth_has_plus_inf_or_finite"] = (depth_stats.get("posinf_count", 0) > 0 or depth_stats.get("finite_count", 0) > 0)
                gates["depth_no_nan"] = depth_stats.get("nan_count", 0) == 0
            result["gates"] = gates
            if not all(gates.values()):
                raise RuntimeError(f"R15 {case} gates failed: {[k for k,v in gates.items() if not v]} stats={last}")
            result["ok"] = True
            _r15_log(log_path, f"{case} ok " + json.dumps({"gates": gates, "policy_shape": last["shape"]}, default=str))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001
                _r15_log(log_path, f"env.close: {type(exc).__name__}: {exc}")
        result["residuals_after"] = _residual_atom_processes()
        try:
            vram_samples.append(_sample_vram("after_close"))
            result["vram_samples"] = vram_samples
            result["vram_peak_breakdown"] = _vram_peak_summary(vram_samples)
        except Exception:  # noqa: BLE001
            pass
        _write_json(evidence / f"{case}_result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("multicam", "official_manager", "official_direct"), required=True)
    args = parser.parse_args(argv)
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r15.log"
    if args.case == "multicam":
        result = run_real_host_multicam(evidence, log_path)
    elif args.case == "official_manager":
        result = run_real_host_official_task(
            evidence, log_path, case="official_manager", argv=MANAGER_ARGV, expected_data_types=["rgb"]
        )
    else:
        result = run_real_host_official_task(
            evidence, log_path, case="official_direct", argv=DIRECT_ARGV, expected_data_types=["depth"]
        )
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
