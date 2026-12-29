# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R10 / PTC-36 pure-Python / fake-Host tests for :class:`O3DERenderer`.

Phase A runs only these fake-Host cases. They must not call
``NativeHost.Create`` or start Atom / O3DE. Real Native Host integration
cases live in :class:`TestRealNativeHostIntegration` and stay skipped
unless ``ISAACLAB_R10_REAL_HOST=1`` (Phase B).
"""

from __future__ import annotations

import abc
import inspect
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.renderers.output_contract import RenderBufferKind
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.warp import ProxyArray

from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import (
    ATOM_BASIS_QUAT_XYZW,
    FRAME_PIN_FIELDS,
    O3DERendererError,
    as_contiguous_transform_buffers,
    atom_basis_quat_xyzw,
    empty_transform_buffers,
    pinhole_frustum_planes,
    rot_z_neg_half_pi_matrix,
    world_quat_to_atom_quat,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_CARTPOLE_SPAWN = PinholeCameraCfg(
    focal_length=24.0,
    focus_distance=400.0,
    horizontal_aperture=20.955,
    clipping_range=(0.1, 20.0),
)


def _real_host_requested() -> bool:
    return os.environ.get("ISAACLAB_R10_REAL_HOST", "").strip().lower() in {"1", "true", "yes"}


def _camera_cfg(**kwargs) -> CameraCfg:
    defaults = dict(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(-5.0, 0.0, 2.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        spawn=_CARTPOLE_SPAWN,
        width=96,
        height=96,
        data_types=["rgb"],
        renderer_cfg=O3DERendererCfg(),
    )
    defaults.update(kwargs)
    return CameraCfg(**defaults)


def _spec(camera_cfg: CameraCfg | None = None, *, device: str = "cpu", num_envs: int = 1) -> CameraRenderSpec:
    cfg = camera_cfg or _camera_cfg()
    return CameraRenderSpec(
        cfg=cfg,
        device=device,
        num_instances=num_envs,
        camera_prim_paths=("/World/envs/env_0/Camera",),
        view_count=num_envs,
    )


def _proxy(array: wp.array) -> ProxyArray:
    return ProxyArray(array)


def _outputs(kind: str, num_envs: int, height: int, width: int, *, device: str = "cpu") -> dict[str, ProxyArray]:
    if kind in {"depth", "distance_to_image_plane"}:
        return {
            kind: _proxy(wp.zeros((num_envs, height, width, 1), dtype=wp.float32, device=device)),
        }
    channels = 4 if kind == "rgba" else 3
    return {
        kind: _proxy(wp.zeros((num_envs, height, width, channels), dtype=wp.uint8, device=device)),
    }


def _intrinsics(fx: float, fy: float, cx: float, cy: float, num_envs: int = 1, *, device: str = "cpu") -> ProxyArray:
    k = np.zeros((num_envs, 3, 3), dtype=np.float32)
    k[:, 0, 0] = fx
    k[:, 1, 1] = fy
    k[:, 0, 2] = cx
    k[:, 1, 2] = cy
    k[:, 2, 2] = 1.0
    return _proxy(wp.from_numpy(k, dtype=wp.mat33f, device=device))


def _positions(values, *, device: str = "cpu") -> ProxyArray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1, 3)
    return _proxy(wp.from_numpy(arr, dtype=wp.vec3f, device=device))


def _orientations(values, *, device: str = "cpu") -> ProxyArray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1, 4)
    return _proxy(wp.from_numpy(arr, dtype=wp.quatf, device=device))


def _frame(values, *, device: str = "cpu") -> ProxyArray:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    return _proxy(wp.from_numpy(arr, dtype=wp.int64, device=device))


class FakeSimulation:
    """Minimal SimulationContext stand-in. ``step`` is counted so tests can forbid it."""

    def __init__(self, *, physics_step_count: int = 3, dt: float = 0.01, sim_time: float | None = None) -> None:
        self._physics_step_count = int(physics_step_count)
        self._dt = float(dt)
        self._sim_time = sim_time
        self.step_calls = 0

    def get_physics_step_count(self) -> int:
        return self._physics_step_count

    def get_physics_dt(self) -> float:
        return self._dt

    def get_sim_time(self) -> float:
        if self._sim_time is not None:
            return float(self._sim_time)
        return float(self._physics_step_count) * self._dt

    def step(self, render: bool = True) -> None:
        self.step_calls += 1


class FakeCameraData:
    def __init__(self) -> None:
        self.info: dict = {}


def _require_native_transform_buffer(
    obj,
    name: str,
    expected_format: str,
    ndim: int,
    *,
    expected_shape: tuple[int, ...] | None = None,
):
    """Mirror ``NativeHostPython.cpp`` ``BufferView::Acquire`` for ``update_transforms``."""
    try:
        view = memoryview(obj)
    except TypeError as exc:
        raise TypeError(f"{name} must be a C-contiguous buffer") from exc
    if not view.c_contiguous:
        raise TypeError(f"{name} must be a C-contiguous buffer")
    if view.ndim != ndim:
        raise ValueError(f"{name} must have ndim {ndim}, got {view.ndim}")
    if expected_shape is not None:
        for axis, expected in enumerate(expected_shape):
            if expected >= 0 and view.shape[axis] != expected:
                raise ValueError(f"{name} has unexpected shape at axis {axis}")
    fmt = view.format or "B"
    typecode = fmt[1:] if fmt[:1] in {"@", "=", "<", ">", "!"} else fmt
    if typecode != expected_format:
        raise ValueError(f"{name} has dtype '{fmt}', expected native-endian '{expected_format}'")
    if expected_format == "q" and view.itemsize != 8:
        raise ValueError(f"{name} has dtype '{fmt}', expected native-endian '{expected_format}'")
    if expected_format == "f" and view.itemsize != 4:
        raise ValueError(f"{name} has dtype '{fmt}', expected native-endian '{expected_format}'")
    return view


class FakeNativeContext:
    """In-process stand-in for ``O3DENativeContext`` + Native Host offscreen APIs."""

    def __init__(self) -> None:
        self.session_id = 11
        self.scene_generation = 2
        self.physics_step_count = 3
        self._tick_count = 0
        self._failed = False
        self.views: dict[int, dict] = {}
        self.pose_calls: list[dict] = []
        self.proj_calls: list[dict] = []
        self.transform_calls: list[dict] = []
        self.submit_calls: list[dict] = []
        self.poll_calls: list[int] = []
        self.copy_calls: list[int] = []
        self.tick_calls = 0
        self.request_frame_capture_calls = 0
        self.destroyed_views: list[int] = []
        self.next_capture_id = 100
        self.complete_after_ticks = 1
        self.never_complete = False
        self.fail_on_tick = False
        self.fail_on_submit = False
        self.fail_on_copy = False
        self.pin_override: dict | None = None
        self.force_square_projection = False
        self.drop_projection_api = False
        self.pattern = np.arange(256, dtype=np.uint8)
        self._pending: dict[int, dict] = {}
        self._completed: dict[int, dict] = {}
        self._module = self

    @property
    def tick_count(self) -> int:
        return self._tick_count

    def is_failed(self) -> bool:
        return self._failed

    def native_module(self):
        return self._module

    def create_offscreen_view(self, view_id: int, width: int, height: int, pipeline_template: str | None = None) -> None:
        self.views[int(view_id)] = {
            "width": int(width),
            "height": int(height),
            "pipeline": pipeline_template,
            "tiled": False,
        }

    def create_offscreen_tiled_view(
        self,
        view_id: int,
        tile_width: int,
        tile_height: int,
        tile_count: int,
        cols: int = 0,
        rows: int = 0,
        pipeline_template: str | None = None,
    ) -> None:
        import math as _math

        n = int(tile_count)
        c = int(cols) if int(cols) > 0 else int(_math.ceil(_math.sqrt(n)))
        r = int(rows) if int(rows) > 0 else int(_math.ceil(n / c))
        self.views[int(view_id)] = {
            "width": int(c) * int(tile_width),
            "height": int(r) * int(tile_height),
            "pipeline": pipeline_template,
            "tiled": True,
            "tile_width": int(tile_width),
            "tile_height": int(tile_height),
            "tile_count": n,
            "cols": c,
            "rows": r,
            "tile_poses": {},
        }

    def destroy_offscreen_view(self, view_id: int) -> None:
        self.views.pop(int(view_id), None)
        self.destroyed_views.append(int(view_id))

    def set_offscreen_camera_pose(self, view_id: int, pos_xyz, quat_xyzw):
        pos = np.asarray(pos_xyz, dtype=np.float32).reshape(3).copy()
        quat = np.asarray(quat_xyzw, dtype=np.float32).reshape(4).copy()
        applied = world_quat_to_atom_quat(quat).astype(np.float32)
        info = {
            "input_convention": "world",
            "input_quat_name": "quat_w_world",
            "change_of_basis": "R_atom = R_world * RotZ(-pi/2); translation unchanged",
            "input_pos_xyz": pos.tolist(),
            "input_quat_xyzw": quat.tolist(),
            "basis_quat_xyzw": list(ATOM_BASIS_QUAT_XYZW),
            "applied_quat_xyzw": applied.tolist(),
        }
        self.pose_calls.append({"view_id": int(view_id), **info})
        return info

    def set_offscreen_tile_camera_pose(self, view_id: int, tile_index: int, pos_xyz, quat_xyzw):
        info = self.set_offscreen_camera_pose(view_id, pos_xyz, quat_xyzw)
        info = dict(info)
        info["tile_index"] = int(tile_index)
        view = self.views.get(int(view_id))
        if isinstance(view, dict):
            view.setdefault("tile_poses", {})[int(tile_index)] = {
                "pos": np.asarray(pos_xyz, dtype=np.float32).reshape(3).copy(),
                "quat": np.asarray(quat_xyzw, dtype=np.float32).reshape(4).copy(),
            }
        self.pose_calls[-1]["tile_index"] = int(tile_index)
        return info

    def set_offscreen_camera_projection(
        self, view_id: int, fx, fy, cx, cy, near, far, width, height
    ):
        if self.drop_projection_api:
            raise AttributeError("set_offscreen_camera_projection disabled for A.8 test")
        fx, fy, cx, cy = float(fx), float(fy), float(cx), float(cy)
        near, far = float(near), float(far)
        width, height = int(width), int(height)
        left, right, bottom, top = pinhole_frustum_planes(fx, fy, cx, cy, near, width, height)
        square = abs(fx - fy) <= 1.0e-4 * (abs(fx) + abs(fy) + 1.0)
        centered = abs(cx - 0.5 * width) <= 0.5 and abs(cy - 0.5 * height) <= 0.5
        used_custom = (not square) or (not centered)
        if self.force_square_projection:
            used_custom = False
            square = True
        info = {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "near": near,
            "far": far,
            "width": width,
            "height": height,
            "reverse_depth": True,
            "square_pixels": square,
            "centered_principal": centered,
            "used_custom_frustum": used_custom,
            "left": left,
            "right": right,
            "bottom": bottom,
            "top": top,
        }
        self.proj_calls.append({"view_id": int(view_id), **info})
        return info

    def set_offscreen_tile_camera_projection(
        self, view_id: int, tile_index: int, fx, fy, cx, cy, near, far, width, height
    ):
        info = self.set_offscreen_camera_projection(
            view_id, fx, fy, cx, cy, near, far, width, height
        )
        info = dict(info)
        info["tile_index"] = int(tile_index)
        self.proj_calls[-1]["tile_index"] = int(tile_index)
        return info

    def update_transforms(self, frame_id, ids, positions, quaternions):
        ids_view = _require_native_transform_buffer(ids, "ids", "q", 1, expected_shape=(-1,))
        count = int(ids_view.shape[0])
        pos_view = _require_native_transform_buffer(
            positions, "positions", "f", 2, expected_shape=(count, 3)
        )
        quat_view = _require_native_transform_buffer(
            quaternions, "quaternions", "f", 2, expected_shape=(count, 4)
        )
        id_list = list(np.frombuffer(ids_view.tobytes(), dtype=np.int64))
        pos_arr = np.frombuffer(pos_view.tobytes(), dtype=np.float32).reshape(count, 3)
        quat_arr = np.frombuffer(quat_view.tobytes(), dtype=np.float32).reshape(count, 4)
        receipt = {
            "frame_id": int(frame_id),
            "count": count,
            "ids": id_list,
            "positions": pos_arr.tolist(),
            "quaternions": quat_arr.tolist(),
            "ids_shape": tuple(ids_view.shape),
            "positions_shape": tuple(pos_view.shape),
            "quaternions_shape": tuple(quat_view.shape),
            "ids_format": ids_view.format,
            "positions_format": pos_view.format,
            "quaternions_format": quat_view.format,
            "ids_c_contiguous": bool(ids_view.c_contiguous),
            "positions_c_contiguous": bool(pos_view.c_contiguous),
            "quaternions_c_contiguous": bool(quat_view.c_contiguous),
        }
        self.transform_calls.append(receipt)
        return receipt

    def submit(self, view_id: int, aov: int, pin: dict | None = None, **kwargs):
        if self.fail_on_submit:
            raise RuntimeError("injected host submit failure")
        capture_id = int(self.next_capture_id)
        self.next_capture_id += 1
        stored = dict(pin or {})
        stored["capture_id"] = capture_id
        record = {
            "view_id": int(view_id),
            "aov": int(aov),
            "pin": stored,
            "ticks_at_submit": self._tick_count,
            "kwargs": dict(kwargs),
        }
        self.submit_calls.append(record)
        self._pending[capture_id] = record
        return capture_id

    submit_offscreen_readback = submit

    def _maybe_complete(self) -> None:
        if self.never_complete:
            return
        ready = []
        for capture_id, record in self._pending.items():
            waited = self._tick_count - int(record["ticks_at_submit"])
            if waited >= int(self.complete_after_ticks):
                ready.append(capture_id)
        for capture_id in ready:
            record = self._pending.pop(capture_id)
            view = self.views.get(int(record["view_id"]), {"width": 96, "height": 96})
            width, height = int(view["width"]), int(view["height"])
            pin = dict(record["pin"])
            if self.pin_override:
                pin.update(self.pin_override)
            aov = int(record["aov"])
            if aov == 2:
                far = 20.0
                if self.proj_calls:
                    far = float(self.proj_calls[-1].get("far", far))
                depth = np.full((height, width), far, dtype=np.float32)
                y0, y1 = max(0, height // 3), min(height, (2 * height) // 3)
                x0, x1 = max(0, width // 3), min(width, (2 * width) // 3)
                if y1 > y0 and x1 > x0:
                    depth[y0:y1, x0:x1] = np.float32(4.9)
                if bool(view.get("tiled")):
                    tile_w = int(view.get("tile_width") or 0)
                    tile_h = int(view.get("tile_height") or 0)
                    cols = int(view.get("cols") or 1)
                    tile_poses = view.get("tile_poses") or {}
                    for tile_idx, pose in tile_poses.items():
                        col = int(tile_idx) % cols
                        row = int(tile_idx) // cols
                        x0t = col * tile_w
                        y0t = row * tile_h
                        pos = np.asarray(pose["pos"], dtype=np.float32).reshape(3)
                        # Encode camera height into a finite hit band so tiled
                        # depth ownership tests can distinguish env cameras.
                        z_hit = np.float32(3.0 + 0.25 * float(pos[2]))
                        depth[y0t : y0t + tile_h, x0t : x0t + tile_w] = far
                        yy0 = y0t + max(0, tile_h // 3)
                        yy1 = y0t + min(tile_h, (2 * tile_h) // 3)
                        xx0 = x0t + max(0, tile_w // 3)
                        xx1 = x0t + min(tile_w, (2 * tile_w) // 3)
                        if yy1 > yy0 and xx1 > xx0:
                            depth[yy0:yy1, xx0:xx1] = z_hit
                payload = {
                    "capture_id": capture_id,
                    "pin": pin,
                    "width": width,
                    "height": height,
                    "channels": 1,
                    "bytes_per_row": width * 4,
                    "byte_count": width * height * 4,
                    "sample_count": 1,
                    "format": "R32_FLOAT",
                    "readback_state": "Success",
                    "aov": aov,
                    "slot_name": "DepthLinear",
                    "data": depth.tobytes(),
                }
            else:
                rgba = np.zeros((height, width, 4), dtype=np.uint8)
                rgba[..., 0] = 10
                rgba[..., 1] = 20
                rgba[..., 2] = 30
                rgba[..., 3] = 255
                rgba[0, 0, :3] = (1, 2, 3)
                if bool(view.get("tiled")):
                    tile_w = int(view.get("tile_width") or 0)
                    tile_h = int(view.get("tile_height") or 0)
                    cols = int(view.get("cols") or 1)
                    tile_poses = view.get("tile_poses") or {}
                    for tile_idx, pose in tile_poses.items():
                        col = int(tile_idx) % cols
                        row = int(tile_idx) // cols
                        x0 = col * tile_w
                        y0 = row * tile_h
                        pos = np.asarray(pose["pos"], dtype=np.float32).reshape(3)
                        rgba[y0 : y0 + tile_h, x0 : x0 + tile_w, 0] = np.uint8(int(pos[0] + 128) % 256)
                        rgba[y0 : y0 + tile_h, x0 : x0 + tile_w, 1] = np.uint8(int(pos[1] + 64) % 256)
                        rgba[y0 : y0 + tile_h, x0 : x0 + tile_w, 2] = np.uint8(40 + (int(abs(pos[0])) % 200))
                        rgba[y0 : y0 + tile_h, x0 : x0 + tile_w, 3] = 255
                payload = {
                    "capture_id": capture_id,
                    "pin": pin,
                    "width": width,
                    "height": height,
                    "channels": 4,
                    "bytes_per_row": width * 4,
                    "format": "R8G8B8A8_UNORM",
                    "readback_state": "Success",
                    "aov": aov,
                    "data": rgba.tobytes(),
                }
            self._completed[capture_id] = payload

    def tick(self) -> None:
        if self.fail_on_tick:
            self._failed = True
            raise RuntimeError("injected host tick failure")
        self._tick_count += 1
        self.tick_calls += 1
        self._maybe_complete()

    def poll(self, capture_id: int):
        self.poll_calls.append(int(capture_id))
        self._maybe_complete()
        if int(capture_id) in self._completed:
            info = dict(self._completed[int(capture_id)])
            info.pop("data", None)
            return info
        return None

    poll_offscreen_readback = poll

    def copy(self, capture_id: int, dst=None):
        if self.fail_on_copy:
            raise RuntimeError("injected host copy failure")
        self.copy_calls.append(int(capture_id))
        if int(capture_id) not in self._completed:
            raise RuntimeError(f"no completed staging for capture_id={capture_id}")
        payload = dict(self._completed[int(capture_id)])
        payload["data"] = bytes(payload["data"])  # independent copy, not a staging alias
        if dst is not None:
            memoryview(dst)[: len(payload["data"])] = payload["data"]
        return payload

    copy_offscreen_readback = copy

    def request_frame_capture(self, *args, **kwargs):
        self.request_frame_capture_calls += 1
        raise AssertionError("request_frame_capture must not be used as an observation path")

    def inject_completed(self, capture_id: int, pin: dict, data: bytes, **meta) -> None:
        self._completed[int(capture_id)] = {
            "capture_id": int(capture_id),
            "pin": dict(pin),
            "width": meta.get("width", 96),
            "height": meta.get("height", 96),
            "channels": meta.get("channels", 4),
            "format": meta.get("format", "R8G8B8A8_UNORM"),
            "readback_state": meta.get("readback_state", "Success"),
            "data": bytes(data),
        }

def _make_renderer(*, device: str = "cpu", data_types=None, sim=None, context=None, cfg=None, camera_cfg=None):
    camera_cfg = camera_cfg or _camera_cfg(data_types=list(data_types or ["rgb"]))
    cfg = cfg or camera_cfg.renderer_cfg
    sim = sim or FakeSimulation()
    context = context or FakeNativeContext()
    renderer = O3DERenderer(cfg, sim=sim, context=context)
    renderer.prepare_stage(None, 1)
    spec = _spec(camera_cfg, device=device, num_envs=1)
    render_data = renderer.create_render_data(spec)
    kinds = list(data_types or ["rgb"])
    outputs = {}
    for kind in kinds:
        outputs.update(_outputs(kind, 1, render_data.height, render_data.width, device=device))
    renderer.set_outputs(render_data, outputs)
    return renderer, render_data, outputs, sim, context, spec


def _default_pose():
    return (
        _positions([(-5.0, 0.0, 2.0)]),
        _orientations([(0.0, 0.0, 0.0, 1.0)]),
        _intrinsics(80.0, 80.0, 48.0, 48.0),
    )


def _official_step(renderer, render_data, *, frame_value=7, camera_data=None, pose=None):
    """Official Camera order: prepare_capture, then transforms / geometries / camera, render, read."""
    camera_data = camera_data or FakeCameraData()
    pos, quat, k = pose or _default_pose()
    renderer.prepare_capture(render_data, camera_data, _frame([frame_value]))
    renderer.update_transforms()
    renderer.update_geometries()
    renderer.update_camera(render_data, pos, quat, k)
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)
    return camera_data


# ---------------------------------------------------------------------------
# C1 instantiation and output contract
# ---------------------------------------------------------------------------
def test_c1_all_abstract_methods_implemented_and_instantiable():
    abstract = getattr(O3DERenderer, "__abstractmethods__", frozenset())
    assert not abstract
    assert not inspect.isabstract(O3DERenderer)
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    assert isinstance(renderer, O3DERenderer)
    supported = renderer.supported_output_types()
    assert set(supported) == {
        RenderBufferKind.RGB,
        RenderBufferKind.RGBA,
        RenderBufferKind.DEPTH,
        RenderBufferKind.DISTANCE_TO_IMAGE_PLANE,
        RenderBufferKind.DISTANCE_TO_CAMERA,
        RenderBufferKind.RGB_HDR,
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
        RenderBufferKind.MOTION_VECTORS,
        RenderBufferKind.ALBEDO,
        RenderBufferKind.NORMALS,
    }
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert RenderBufferKind.SEMANTIC_SEGMENTATION in supported
    assert RenderBufferKind.INSTANCE_SEGMENTATION in supported
    assert RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST not in supported
    assert RenderBufferKind.ALBEDO in supported
    assert RenderBufferKind.NORMALS in supported
    assert RenderBufferKind.MOTION_VECTORS in supported
    assert supported[RenderBufferKind.MOTION_VECTORS].channels == 2
    # HEAD BaseRenderer deleted prepare_cameras; this renderer must not revive it.
    assert "prepare_cameras" not in type(renderer).__dict__
    assert "prepare_cameras" not in type(renderer).__mro__[1].__dict__
    renderer.close()
    renderer.close()  # idempotent


def test_exported_from_renderers_package():
    import isaaclab_o3de.renderers as pkg

    assert pkg.O3DERenderer is O3DERenderer
    assert "O3DERenderer" in pkg.__all__


def test_distance_to_camera_is_supported_after_a2_formula_close():
    camera = _camera_cfg(data_types=["distance_to_camera"])
    camera.validate_config()
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    render_data = renderer.create_render_data(_spec(camera))
    assert "distance_to_camera" in render_data.kinds
    assert RenderBufferKind.DISTANCE_TO_CAMERA in renderer.supported_output_types()
    renderer.close()


def test_set_outputs_rejects_undeclared_kind_and_does_not_claim_id_to_labels():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    bad = _proxy(wp.zeros((1, 96, 96, 1), dtype=wp.int32, device="cpu"))
    with pytest.raises(O3DERendererError, match="does not deliver"):
        renderer.set_outputs(render_data, {"rgb": outputs["rgb"], "instance_id_segmentation_fast": bad})
    # A fresh renderer on the happy path must not fabricate segmentation metadata.
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    camera_data = _official_step(renderer, render_data)
    assert "idToLabels" not in camera_data.info.get("rgb", {})
    assert "idToLabels" not in camera_data.info
    renderer.close()


# ---------------------------------------------------------------------------
# C2 quat_w_world -> Atom
# ---------------------------------------------------------------------------
def test_c2_world_quat_to_atom_matches_r02_basis():
    q_basis = atom_basis_quat_xyzw()
    np.testing.assert_allclose(q_basis, ATOM_BASIS_QUAT_XYZW, atol=1e-7)
    # Identity quat_w_world: applied rotation is exactly RotZ(-pi/2).
    q_atom = world_quat_to_atom_quat(np.array([0.0, 0.0, 0.0, 1.0]))
    np.testing.assert_allclose(q_atom, ATOM_BASIS_QUAT_XYZW, atol=1e-6)
    c = rot_z_neg_half_pi_matrix()
    np.testing.assert_allclose(c, np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float64))
    # A 90-degree world yaw still composes as q_world * q_basis, not the OpenGL path.
    yaw = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)], dtype=np.float64)
    q_atom = world_quat_to_atom_quat(yaw)
    expected_z = np.sin(-np.pi / 8)  # not required numerically beyond composition
    # Recompute expected via the same Hamilton product the C++ uses.
    from isaaclab_o3de.renderers.o3de_renderer import multiply_quat_xyzw, normalize_quat_xyzw

    expected = normalize_quat_xyzw(multiply_quat_xyzw(normalize_quat_xyzw(yaw), q_basis))
    np.testing.assert_allclose(q_atom, expected, atol=1e-12)
    del expected_z


def test_update_camera_sends_raw_quat_w_world_not_preconverted(caplog):
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    pos, quat, k = _default_pose()
    with caplog.at_level(logging.INFO, logger="isaaclab_o3de.renderers.o3de_renderer"):
        renderer.update_camera(render_data, pos, quat, k)
    assert context.pose_calls, "host pose API was not called"
    sent = np.array(context.pose_calls[0]["input_quat_xyzw"], dtype=np.float32)
    np.testing.assert_allclose(sent, [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    applied = np.array(context.pose_calls[0]["applied_quat_xyzw"], dtype=np.float32)
    np.testing.assert_allclose(applied, ATOM_BASIS_QUAT_XYZW, atol=1e-5)
    text = caplog.text
    assert "convention=world" in text
    assert "quat_w_world" in text
    assert "RotZ(-pi/2)" in text
    assert "not treated as OpenGL" in text


def test_update_camera_rejects_nonzero_skew():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    k = np.array([[[80.0, 1.0, 48.0], [0.0, 80.0, 48.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
    with pytest.raises(O3DERendererError, match="skew"):
        renderer.update_camera(
            render_data,
            _positions([(-5.0, 0.0, 2.0)]),
            _orientations([(0.0, 0.0, 0.0, 1.0)]),
            _proxy(wp.from_numpy(k, dtype=wp.mat33f, device="cpu")),
        )

# ---------------------------------------------------------------------------
# Frame-id mapping, official vs design-doc order, 8-field pin
# ---------------------------------------------------------------------------
def test_frame_id_mapping_official_order_camera_frame_not_equal_physics_step():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    assert sim.get_physics_step_count() == 3
    camera_data = _official_step(renderer, render_data, frame_value=7)
    assert context.transform_calls, "UpdateTransforms was not called"
    assert context.transform_calls[0]["frame_id"] == 7
    pin = camera_data.info["rgb"]["capture"]
    assert pin["frame_id"] == 7
    assert pin["physics_step_count"] == 3
    assert set(pin) >= set(FRAME_PIN_FIELDS)
    assert pin["session"] == context.session_id
    assert pin["scene_generation"] == context.scene_generation
    assert pin["reset_epoch"] == 0
    assert pin["camera_config_version"] == 1
    assert pin["capture_id"] == context.submit_calls[0]["pin"]["capture_id"]
    assert pin["sim_time"] == pytest.approx(sim.get_sim_time())


def test_frame_id_mapping_design_order_provisional_then_matching_prepare():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    renderer.update_transforms()
    assert context.transform_calls[0]["frame_id"] == sim.get_physics_step_count()
    camera_data = FakeCameraData()
    # Camera._frame must agree with the already submitted UpdateTransforms frameId.
    renderer.prepare_capture(render_data, camera_data, _frame([sim.get_physics_step_count()]))
    renderer.update_geometries()
    renderer.update_camera(render_data, *_default_pose())
    renderer.render(render_data)
    renderer.read_output(render_data, camera_data)
    assert camera_data.info["rgb"]["capture"]["frame_id"] == sim.get_physics_step_count()


def test_frame_id_mapping_design_order_mismatch_is_fail_closed():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    renderer.update_transforms()
    with pytest.raises(O3DERendererError, match="frame_id mapping mismatch"):
        renderer.prepare_capture(render_data, FakeCameraData(), _frame([7]))


def test_prepare_capture_rejects_disagreement_across_envs():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    with pytest.raises(O3DERendererError, match="every env of Camera._frame"):
        renderer.prepare_capture(render_data, FakeCameraData(), _frame([1, 2]))


def test_eight_field_pin_mismatch_is_fail_closed_and_does_not_fill_zeros():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    outputs["rgb"].torch.fill_(9)
    context.pin_override = {"frame_id": 999}
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([7]))
    renderer.update_transforms()
    renderer.update_geometries()
    renderer.update_camera(render_data, *_default_pose())
    with pytest.raises(O3DERendererError, match="frame pin mismatch"):
        renderer.render(render_data)
    # Output buffer must stay untouched (no zeros, no stale overwrite from a bad pin).
    assert int(outputs["rgb"].torch.sum().item()) == 9 * outputs["rgb"].torch.numel()
    with pytest.raises(O3DERendererError, match="fail-closed"):
        renderer.read_output(render_data, camera_data)


def test_timeout_is_fail_closed_and_does_not_return_old_or_zero_frame():
    cfg = O3DERendererCfg(readback_timeout_ticks=3)
    camera = _camera_cfg()
    camera.renderer_cfg = cfg
    renderer, render_data, outputs, sim, context, spec = _make_renderer(cfg=cfg, camera_cfg=camera)
    context.never_complete = True
    outputs["rgb"].torch.fill_(7)
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([4]))
    renderer.update_transforms()
    renderer.update_geometries()
    renderer.update_camera(render_data, *_default_pose())
    with pytest.raises(O3DERendererError, match="timed out"):
        renderer.render(render_data)
    assert int(outputs["rgb"].torch.sum().item()) == 7 * outputs["rgb"].torch.numel()
    with pytest.raises(O3DERendererError, match="fail-closed"):
        renderer.read_output(render_data, camera_data)
    assert context.tick_calls == 3
    assert sim.step_calls == 0


def test_tick_wait_never_calls_sim_step():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.complete_after_ticks = 2
    _official_step(renderer, render_data, frame_value=5)
    assert context.tick_calls >= 2
    assert sim.step_calls == 0


def test_host_tick_failure_is_fail_closed():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.fail_on_tick = True
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1]))
    renderer.update_transforms()
    renderer.update_camera(render_data, *_default_pose())
    with pytest.raises(O3DERendererError, match="Tick failed"):
        renderer.render(render_data)
    assert int(outputs["rgb"].torch.sum().item()) == 0  # never written; still the allocation zero, but...
    # Allocation starts at zero, so also assert subsequent read cannot be used as a success path.
    with pytest.raises(O3DERendererError, match="fail-closed"):
        renderer.read_output(render_data, camera_data)


def test_submit_failure_does_not_publish_a_frame():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    outputs["rgb"].torch.fill_(4)
    context.fail_on_submit = True
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1]))
    renderer.update_transforms()
    renderer.update_camera(render_data, *_default_pose())
    with pytest.raises(O3DERendererError, match="submit"):
        renderer.render(render_data)
    assert int(outputs["rgb"].torch.sum().item()) == 4 * outputs["rgb"].torch.numel()


def test_single_pending_capture_is_rejected():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.complete_after_ticks = 50
    cfg_timeout = renderer.cfg
    # Leave the capture pending by not completing, but don't hit timeout: submit only.
    renderer.cfg.readback_timeout_ticks = 1
    context.never_complete = True
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1]))
    with pytest.raises(O3DERendererError, match="already pending"):
        renderer.prepare_capture(render_data, FakeCameraData(), _frame([2]))
    # Restore a renderer that can finish so we also cover double render().
    renderer2, render_data2, outputs2, sim2, context2, spec2 = _make_renderer()
    renderer2.prepare_capture(render_data2, FakeCameraData(), _frame([3]))
    renderer2.update_transforms()
    renderer2.update_camera(render_data2, *_default_pose())
    renderer2.render(render_data2)
    with pytest.raises(O3DERendererError, match="already submitted"):
        renderer2.render(render_data2)


def test_reset_discards_stale_callback_and_requires_a_new_capture():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.never_complete = True
    renderer.cfg.readback_timeout_ticks = 1
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1]))
    renderer.update_transforms()
    renderer.update_camera(render_data, *_default_pose())
    with pytest.raises(O3DERendererError, match="timed out"):
        renderer.render(render_data)
    pending_id = render_data.pending_capture_id
    # After timeout the renderer is fail-closed. reset drops the pending callback
    # but must not let a late completion of the old capture be published.
    # Build a fresh renderer for the "reset then late callback" path without a sticky timeout.
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.never_complete = True
    # Manually submit by using a large timeout after flipping never_complete mid-wait is messy.
    # Instead: complete one frame, then start a second, reset, inject the old pin, and
    # confirm read_output does not write the stale pixels.
    context.never_complete = False
    first = _official_step(renderer, render_data, frame_value=8)
    first_pixels = outputs["rgb"].torch.clone()
    assert int(first_pixels[0, 0, 0, 0].item()) == 1
    outputs["rgb"].torch.fill_(0)
    context.never_complete = True
    # Clear fail-closed is not possible on the timed-out renderer; use a new pending
    # capture then reset before render completes.
    renderer2, render_data2, outputs2, sim2, context2, spec2 = _make_renderer()
    context2.never_complete = True
    # Don't call render (which would timeout). Snapshot a pin, then reset, then inject.
    camera_data = FakeCameraData()
    renderer2.prepare_capture(render_data2, camera_data, _frame([9]))
    old_pin = dict(render_data2.pending_pin)
    old_pin["capture_id"] = 50
    renderer2.reset(render_data2)
    stale = np.full((96, 96, 4), 77, dtype=np.uint8).tobytes()
    context2.inject_completed(50, old_pin, stale)
    with pytest.raises(O3DERendererError, match="no completed synchronous capture"):
        renderer2.read_output(render_data2, camera_data)
    assert int(outputs2["rgb"].torch.sum().item()) == 0
    # A new capture after reset must carry the bumped epoch and succeed.
    context2.never_complete = False
    camera_data = _official_step(renderer2, render_data2, frame_value=10)
    assert camera_data.info["rgb"]["capture"]["reset_epoch"] == 1
    assert camera_data.info["rgb"]["capture"]["frame_id"] == 10
    assert int(outputs2["rgb"].torch[0, 0, 0, 0].item()) == 1
    assert int(outputs2["rgb"].torch[0, 0, 0, 0].item()) != 77

# ---------------------------------------------------------------------------
# A.8 non-square pixels, A.15 deforming geometry, CPU copy, zero disk
# ---------------------------------------------------------------------------
def test_a8_nonsquare_pixels_use_r02_frustum_and_keep_fy():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    fx, fy = 80.0, 48.0  # fy = 0.6 * fx, the R02 probe ratio
    cx, cy = 48.0, 48.0
    renderer.update_camera(
        render_data,
        _positions([(-5.0, 0.0, 2.0)]),
        _orientations([(0.0, 0.0, 0.0, 1.0)]),
        _intrinsics(fx, fy, cx, cy),
    )
    assert context.proj_calls, "projection API was not called"
    call = context.proj_calls[0]
    assert call["fx"] == pytest.approx(fx)
    assert call["fy"] == pytest.approx(fy)
    assert call["fy"] != pytest.approx(call["fx"])
    assert call["used_custom_frustum"] is True
    assert call["square_pixels"] is False
    expected = pinhole_frustum_planes(fx, fy, cx, cy, 0.1, 96, 96)
    assert call["left"] == pytest.approx(expected[0])
    assert call["right"] == pytest.approx(expected[1])
    assert call["bottom"] == pytest.approx(expected[2])
    assert call["top"] == pytest.approx(expected[3])
    # Stretching would have used fy=fx; the vertical plane would then be wrong.
    stretched = pinhole_frustum_planes(fx, fx, cx, cy, 0.1, 96, 96)
    assert call["bottom"] != pytest.approx(stretched[2])


def test_a8_nonsquare_pixels_fail_closed_when_custom_frustum_not_applied():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.force_square_projection = True
    with pytest.raises(O3DERendererError, match="A.8"):
        renderer.update_camera(
            render_data,
            _positions([(-5.0, 0.0, 2.0)]),
            _orientations([(0.0, 0.0, 0.0, 1.0)]),
            _intrinsics(80.0, 48.0, 48.0, 48.0),
        )


def test_a8_nonsquare_pixels_fail_closed_when_projection_api_missing():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    context.drop_projection_api = True

    def _raise(*args, **kwargs):
        raise AttributeError("set_offscreen_camera_projection disabled for A.8 test")

    context.set_offscreen_camera_projection = _raise
    with pytest.raises(O3DERendererError, match="A.8"):
        renderer.update_camera(
            render_data,
            _positions([(-5.0, 0.0, 2.0)]),
            _orientations([(0.0, 0.0, 0.0, 1.0)]),
            _intrinsics(80.0, 48.0, 48.0, 48.0),
        )


def test_a15_deforming_geometry_is_fail_closed():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    renderer.update_geometries()  # rigid scene: success no-op
    renderer.notify_deforming_geometry([{"mesh_id": 1, "kind": "deformable"}])
    with pytest.raises(O3DERendererError, match="A.15"):
        renderer.update_geometries()


def test_cpu_staging_is_copied_onto_spec_device_and_is_not_zero_copy():
    renderer, render_data, outputs, sim, context, spec = _make_renderer(device="cpu")
    camera_data = _official_step(renderer, render_data, frame_value=2)
    image = outputs["rgb"].torch
    assert tuple(image.shape) == (1, 96, 96, 3)
    assert image.dtype == torch.uint8
    assert image.device.type == "cpu"
    assert int(image[0, 0, 0, 0].item()) == 1
    assert int(image[0, 0, 0, 1].item()) == 2
    assert int(image[0, 0, 0, 2].item()) == 3
    # The Camera buffer must not alias the host staging bytes: mutating the
    # completed host buffer later must not change camera_data.
    last_id = context.copy_calls[-1]
    context._completed[last_id]["data"] = bytes([255] * (96 * 96 * 4))
    assert int(image[0, 0, 0, 0].item()) == 1
    assert "idToLabels" not in camera_data.info["rgb"]


def test_native_context_copy_bytes_payload_is_accepted():
    """O3DENativeContext.copy() returns bytes, not a descriptor dict."""
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    original = context.copy

    def _bytes_only(capture_id: int, dst=None):
        payload = original(capture_id, dst=None)
        raw = payload["data"] if isinstance(payload, dict) else bytes(payload)
        if dst is not None:
            memoryview(dst)[: len(raw)] = raw
            return raw
        return raw

    context.copy = _bytes_only  # type: ignore[method-assign]
    _official_step(renderer, render_data, frame_value=2)
    image = outputs["rgb"].torch
    assert int(image[0, 0, 0, 0].item()) == 1
    assert int(image[0, 1, 1, 0].item()) == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda device not available for bounce-copy test")
def test_cpu_bounce_copy_even_when_spec_device_is_cuda():
    renderer, render_data, outputs, sim, context, spec = _make_renderer(device="cuda:0")
    assert str(spec.device) == "cuda:0"
    _official_step(renderer, render_data, frame_value=2)
    image = outputs["rgb"].torch
    assert image.device.type == "cuda"
    assert int(image[0, 0, 0, 0].item()) == 1
    # Staging originated on CPU (Fake has no shared-export APIs; product falls back).
    # Config default is dx12_gpu_copy; ledger must still report cpu_readback and not zero-copy.
    assert renderer.cfg.frame_transport == "dx12_gpu_copy"
    assert renderer.last_frame_ledger["frame_transport"] == "cpu_readback"
    assert renderer.last_frame_ledger["zero_copy"] is False


def test_observation_path_never_calls_request_frame_capture():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    _official_step(renderer, render_data, frame_value=2)
    assert context.request_frame_capture_calls == 0
    assert renderer._request_frame_capture_calls == 0
    with pytest.raises(O3DERendererError, match="request_frame_capture"):
        renderer.request_frame_capture("out.ppm")
    assert renderer._request_frame_capture_calls == 1


def test_runtime_intrinsics_change_is_fail_closed():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    renderer.update_camera(render_data, *_default_pose())
    new_k = _intrinsics(90.0, 90.0, 48.0, 48.0)
    with pytest.raises(O3DERendererError, match="runtime intrinsic"):
        renderer.update_camera(
            render_data,
            _positions([(-5.0, 0.0, 2.0)]),
            _orientations([(0.0, 0.0, 0.0, 1.0)]),
            new_k,
        )
    renderer2, render_data2, outputs2, sim2, context2, spec2 = _make_renderer()
    renderer2.update_camera(render_data2, *_default_pose())
    params = wp.zeros((5, 1), dtype=wp.float32, device="cpu")
    with pytest.raises(O3DERendererError, match="runtime camera calibration"):
        renderer2.update_camera_intrinsics(render_data2, new_k, params)


def test_as_contiguous_transform_buffers_match_native_update_transforms_contract():
    ids, positions, quaternions = as_contiguous_transform_buffers(
        np.array([10, 11], dtype=np.int64),
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
    )
    assert ids.shape == (2,) and ids.dtype == np.int64 and ids.flags.c_contiguous
    assert positions.shape == (2, 3) and positions.dtype == np.float32 and positions.flags.c_contiguous
    assert quaternions.shape == (2, 4) and quaternions.dtype == np.float32 and quaternions.flags.c_contiguous
    assert memoryview(ids).format == "q" and memoryview(ids).ndim == 1
    assert memoryview(positions).format == "f" and memoryview(positions).ndim == 2
    assert memoryview(quaternions).format == "f" and memoryview(quaternions).ndim == 2
    # A packed 1-D input is reshaped to the native 2-D contract, not forwarded as ndim=1.
    _, packed_pos, packed_quat = as_contiguous_transform_buffers(
        np.array([1, 2], dtype=np.int64),
        np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    assert packed_pos.shape == (2, 3)
    assert packed_quat.shape == (2, 4)
    np.testing.assert_allclose(packed_pos[1], [1.0, 2.0, 3.0])
    empty_ids, empty_pos, empty_quat = empty_transform_buffers()
    assert empty_ids.shape == (0,) and empty_ids.dtype == np.int64
    assert empty_pos.shape == (0, 3) and empty_pos.dtype == np.float32
    assert empty_quat.shape == (0, 4) and empty_quat.dtype == np.float32
    assert memoryview(empty_pos).ndim == 2 and memoryview(empty_quat).ndim == 2


def test_fake_native_context_rejects_1d_positions_like_native_binding():
    context = FakeNativeContext()
    ids = np.ascontiguousarray(np.array([1, 2], dtype=np.int64))
    positions_1d = np.ascontiguousarray(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    quaternions = np.ascontiguousarray(np.zeros((2, 4), dtype=np.float32))
    assert positions_1d.ndim == 1
    with pytest.raises(ValueError, match=r"positions must have ndim 2, got 1"):
        context.update_transforms(1, ids, positions_1d, quaternions)


def test_body_transforms_match_native_update_transforms_contract_and_pinned_frame_id():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    renderer.set_pending_body_transforms(
        ids=np.array([10, 11], dtype=np.int64),
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        quaternions=np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
    )
    _official_step(renderer, render_data, frame_value=12)
    call = context.transform_calls[0]
    assert call["frame_id"] == 12
    assert call["ids"] == [10, 11]
    assert call["count"] == 2
    assert call["ids_shape"] == (2,)
    assert call["positions_shape"] == (2, 3)
    assert call["quaternions_shape"] == (2, 4)
    assert call["ids_format"] == "q"
    assert call["positions_format"] == "f"
    assert call["quaternions_format"] == "f"
    assert call["ids_c_contiguous"] and call["positions_c_contiguous"] and call["quaternions_c_contiguous"]
    assert call["positions"] == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


def test_read_output_requires_main_thread():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    camera_data = FakeCameraData()
    renderer.prepare_capture(render_data, camera_data, _frame([1]))
    renderer.update_transforms()
    renderer.update_camera(render_data, *_default_pose())
    renderer.render(render_data)
    errors: list[BaseException] = []

    def _from_other_thread():
        try:
            renderer.read_output(render_data, camera_data)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_from_other_thread)
    thread.start()
    thread.join()
    assert errors and isinstance(errors[0], O3DERendererError)
    assert "main / Tick thread" in str(errors[0])
    # The main thread can still publish the completed capture.
    renderer.read_output(render_data, camera_data)
    assert int(outputs["rgb"].torch[0, 0, 0, 0].item()) == 1


# ---------------------------------------------------------------------------
# Real Native Host integration (Phase B)
# ---------------------------------------------------------------------------

# Real Native Host integration (Phase B)
#
# Isolation rules:
# * Every Host session runs in its own subprocess. Same-process Close() then
#   Create()/acquire() is forbidden (known 0xC0000005).
# * The sticky-FAILED timeout case never shares a process with a later case.
# * Sessions run serially; a second Atom Host is forbidden.
# * The pytest parent process never calls NativeHost.Create.

R10_EVIDENCE = Path(
    os.environ.get(
        "ISAACLAB_R10_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\tmp\r10_o3de_renderer_sync_cpu_20261127",
    )
)
PYTHON = Path(r"C:\Users\cloud.jin\Workspace\IsaacLab\.venv\Scripts\python.exe")
CASE_TIMEOUT_SEC = 900
STARTUP_TICKS = 60
SCENE_TICK_BUDGET = 90
RTT_TICK_BUDGET = 90
ACCESS_VIOLATION = -1073741819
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
    "test_robot_mapping.py",
    "test_scene_manifest.py",
    "test_state_publisher.py",
    "test_terrain_seed.py",
    "test_transport.py",
]
# Nominal Cartpole link translations (identity orientation) from R02.
_NOMINAL_LINK_POS = {
    1: (0.0, 0.0, 0.0),
    2: (0.0, 0.0, 0.0),
    3: (0.0, 0.0, 0.0),
}


def _r10_log(path: Path, message: str) -> None:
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
    return Path(os.environ.get("ISAACLAB_R10_EVIDENCE", str(R10_EVIDENCE)))


def _official_fx_fy(width: int, height: int) -> tuple[float, float]:
    fx = float(width) * 24.0 / 20.955
    fy = float(height) * 24.0 / 20.955
    return fx, fy


def _image_stats(image: torch.Tensor) -> dict:
    cpu = image.detach().cpu()
    flat = cpu.reshape(-1)
    values = torch.unique(flat)
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "device": str(image.device),
        "min": int(flat.min().item()) if flat.numel() else None,
        "max": int(flat.max().item()) if flat.numel() else None,
        "unique": int(values.numel()),
        "mean": float(flat.float().mean().item()) if flat.numel() else None,
        "nonzero": int((flat != 0).sum().item()) if flat.numel() else 0,
        "constant": bool(values.numel() <= 1),
    }


class _NativeProbe:
    """Count selected NativeHost entry points without changing behavior."""

    WATCHED = ("create", "close", "request_frame_capture", "submit_offscreen_readback")

    def __init__(self, native) -> None:
        self.counts = {name: 0 for name in self.WATCHED}
        self.events: list[str] = []
        for name in self.WATCHED:
            if not hasattr(native, name):
                continue
            original = getattr(native, name)

            def _wrapper(*args, _name: str = name, _original=original, **kwargs):
                self.counts[_name] += 1
                self.events.append(_name)
                return _original(*args, **kwargs)

            setattr(native, name, _wrapper)


def _host_kwargs(log_path: Path) -> dict:
    test_dir = str(Path(__file__).resolve().parent)
    if test_dir not in sys.path:
        sys.path.insert(0, test_dir)
    from test_r01_offscreen_readback import ENGINE, PROJECT
    from isaaclab_o3de.native import PROFILE_BIN

    return {
        "engine_path": str(ENGINE),
        "project_path": str(PROJECT),
        "profile_bin_path": str(PROFILE_BIN),
        "log_path": str(log_path.parent / "o3de_logs"),
    }


def _acquire_fresh_renderer_context(log_path: Path):
    """Create one Host in a fresh process via O3DENativeContext. Refuse if already open."""
    from isaaclab_o3de.native import ensure_curated_deps, load_native
    from isaaclab_o3de.native_context import ContextHolderKind, O3DENativeContext

    ensure_curated_deps()
    native = load_native()
    if native.is_open():
        raise RuntimeError("Host already open; this case must run in a fresh process")
    probe = _NativeProbe(native)
    lease = O3DENativeContext.acquire_lease(
        holder=ContextHolderKind.RENDERER,
        allow_create_host=True,
        **_host_kwargs(log_path),
    )
    ctx = lease.context
    if not native.is_open():
        raise RuntimeError("acquire_lease did not open the Native Host")
    if int(native.pid()) != os.getpid():
        raise RuntimeError(f"host pid {native.pid()} != python pid {os.getpid()}")
    if int(ctx.native_create_count) != 1 or probe.counts["create"] != 1:
        raise RuntimeError(
            f"expected a single Create, create_count={ctx.native_create_count} probe={probe.counts['create']}"
        )
    _r10_log(
        log_path,
        f"acquired context session={ctx.session_id} create_count={ctx.native_create_count} "
        f"pid={os.getpid()} state={ctx.state.value}",
    )
    return lease, ctx, native, probe


def _startup_and_load_cartpole(ctx, native, log_path: Path) -> int:
    from test_r02_camera_pose_cartpole import _cartpole_descriptor

    for _ in range(STARTUP_TICKS):
        ctx.tick()
    _r10_log(
        log_path,
        f"startup tick_count={native.tick_count()} scene_ready={native.scene_ready()} "
        f"window={int(native.window_handle() or 0):#x}",
    )
    if int(native.tick_count()) < 1:
        raise RuntimeError("Tick did not advance")
    descriptor = _cartpole_descriptor()
    generation = ctx.load_mapped_scene(descriptor)
    _r10_log(log_path, f"load_mapped_scene generation={generation}")
    for _ in range(SCENE_TICK_BUDGET):
        ctx.tick()
    if not native.scene_ready():
        raise RuntimeError("mapped Cartpole scene was not ready after startup ticks")
    return int(generation)


def _make_real_renderer(ctx, *, width: int, height: int, timeout_ticks: int, device: str = "cpu"):
    from test_r02_camera_pose_cartpole import CAMERA_POS, CAMERA_QUAT_W_WORLD

    camera_cfg = _camera_cfg(
        width=width,
        height=height,
        data_types=["rgb"],
        renderer_cfg=O3DERendererCfg(readback_timeout_ticks=int(timeout_ticks)),
    )
    sim = FakeSimulation(physics_step_count=3, dt=0.01, sim_time=0.03)
    renderer = O3DERenderer(camera_cfg.renderer_cfg, sim=sim, context=ctx)
    renderer.prepare_stage(None, 1)
    spec = _spec(camera_cfg, device=device, num_envs=1)
    render_data = renderer.create_render_data(spec)
    outputs = _outputs("rgb", 1, height, width, device=device)
    renderer.set_outputs(render_data, outputs)
    ids = np.array([1, 2, 3], dtype=np.int64)
    positions = np.array([_NOMINAL_LINK_POS[i] for i in (1, 2, 3)], dtype=np.float32)
    quats = np.array([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32)
    renderer.set_pending_body_transforms(ids, positions, quats)
    fx, fy = _official_fx_fy(width, height)
    pose = (
        _positions([CAMERA_POS]),
        _orientations([CAMERA_QUAT_W_WORLD]),
        _intrinsics(fx, fy, width / 2.0, height / 2.0),
    )
    return renderer, render_data, outputs, sim, pose, (fx, fy)


def _wait_rtt(ctx, log_path: Path, ticks: int = RTT_TICK_BUDGET) -> None:
    for _ in range(ticks):
        ctx.tick()
    _r10_log(log_path, f"post-view ticks done tick_count={ctx.native_module().tick_count()}")


def run_real_host_happy_path(evidence: Path, log_path: Path) -> dict:
    """One Host session covering gates 1, 2, 3, 5, 6. Never times out this session."""
    from test_r02_camera_pose_cartpole import CAMERA_POS, CAMERA_QUAT_W_WORLD

    result = {
        "ok": False,
        "case": "happy_path",
        "pid": os.getpid(),
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "used_sim_step": False,
        "used_env_step": False,
        "used_request_frame_capture": False,
        "claimed_zero_copy": False,
        "delivered_depth": False,
    }
    lease = None
    try:
        lease, ctx, native, probe = _acquire_fresh_renderer_context(log_path)
        generation = _startup_and_load_cartpole(ctx, native, log_path)
        width, height = 96, 96
        renderer, render_data, outputs, sim, pose, (fx, fy) = _make_real_renderer(
            ctx, width=width, height=height, timeout_ticks=120
        )
        _wait_rtt(ctx, log_path)
        # update_camera may run before prepare_capture; apply pose/projection and
        # give the compiled view a few ticks before the official capture step.
        renderer.update_camera(render_data, *pose)
        _wait_rtt(ctx, log_path, ticks=16)
        camera_data = FakeCameraData()
        renderer.prepare_capture(render_data, camera_data, _frame([7]))
        renderer.update_transforms()
        renderer.update_geometries()
        renderer.render(render_data)
        renderer.read_output(render_data, camera_data)
        pin = camera_data.info["rgb"]["capture"]
        stats = _image_stats(outputs["rgb"].torch)
        pose_info = render_data.last_pose_info[0] or {}
        result["pin"] = dict(pin)
        result["image_stats"] = stats
        result["pose_info"] = {
            "input_convention": pose_info.get("input_convention"),
            "input_quat_name": pose_info.get("input_quat_name"),
            "change_of_basis": pose_info.get("change_of_basis"),
            "input_pos_xyz": pose_info.get("input_pos_xyz"),
            "input_quat_xyzw": pose_info.get("input_quat_xyzw"),
            "basis_quat_xyzw": pose_info.get("basis_quat_xyzw"),
            "applied_quat_xyzw": pose_info.get("applied_quat_xyzw"),
        }
        result["session"] = int(ctx.session_id)
        result["scene_generation"] = int(ctx.scene_generation)
        result["native_create_count"] = int(ctx.native_create_count)
        result["used_sim_step"] = sim.step_calls > 0
        result["used_request_frame_capture"] = probe.counts.get("request_frame_capture", 0) > 0
        result["request_frame_capture_calls"] = int(probe.counts.get("request_frame_capture", 0))
        result["supported_output_types"] = [str(k) for k in renderer.supported_output_types()]
        result["delivered_depth"] = "depth" in (render_data.output_data or {}) or "depth" in camera_data.info
        missing_pin = [name for name in FRAME_PIN_FIELDS if name not in pin]
        if missing_pin:
            raise RuntimeError(f"frame pin missing fields {missing_pin}: {pin}")
        if int(pin["frame_id"]) != 7:
            raise RuntimeError(f"frame_id mapping failed: pin={pin} expected Camera._frame=7")
        if int(pin["physics_step_count"]) != int(sim.get_physics_step_count()):
            raise RuntimeError(f"physics_step_count mismatch: pin={pin} sim={sim.get_physics_step_count()}")
        if int(pin["session"]) != int(ctx.session_id):
            raise RuntimeError(f"session mismatch: pin={pin} ctx={ctx.session_id}")
        if int(pin["scene_generation"]) != int(generation) and int(pin["scene_generation"]) != int(ctx.scene_generation):
            raise RuntimeError(f"scene_generation mismatch: pin={pin} gen={generation} ctx={ctx.scene_generation}")
        if stats["constant"] or stats["unique"] <= 1:
            raise RuntimeError(f"rgb image is constant, stats={stats}")
        if pose_info.get("input_convention") != "world" or pose_info.get("input_quat_name") != "quat_w_world":
            raise RuntimeError(f"pose API did not record convention=world / quat_w_world: {pose_info}")
        applied = np.array(pose_info.get("applied_quat_xyzw") or [], dtype=np.float32)
        if applied.shape != (4,) or not np.allclose(applied, ATOM_BASIS_QUAT_XYZW, atol=1e-4):
            raise RuntimeError(f"applied Atom quaternion is not RotZ(-pi/2) for identity quat_w_world: {applied}")
        if sim.step_calls != 0:
            raise RuntimeError(f"sim.step was called {sim.step_calls} times while waiting for readback")
        if probe.counts.get("request_frame_capture", 0) != 0 or renderer._request_frame_capture_calls != 0:
            raise RuntimeError("observation path called request_frame_capture")
        if result["delivered_depth"]:
            raise RuntimeError("renderer delivered depth, which Phase 1 must not claim")

        # A.8 wiring: a second render_data on the SAME renderer / Host session
        # (new view id). Do not construct a second renderer that would reuse view 1,
        # and never Close() then Create() in this process.
        ns_fx, ns_fy_square = _official_fx_fy(width, height)
        ns_fy = 0.6 * ns_fx
        camera_cfg_ns = _camera_cfg(
            width=width,
            height=height,
            data_types=["rgb"],
            renderer_cfg=O3DERendererCfg(readback_timeout_ticks=120),
        )
        spec_ns = _spec(camera_cfg_ns, device="cpu", num_envs=1)
        render_data_ns = renderer.create_render_data(spec_ns)
        outputs_ns = _outputs("rgb", 1, height, width, device="cpu")
        renderer.set_outputs(render_data_ns, outputs_ns)
        _wait_rtt(ctx, log_path, ticks=16)
        renderer.update_camera(
            render_data_ns,
            _positions([CAMERA_POS]),
            _orientations([CAMERA_QUAT_W_WORLD]),
            _intrinsics(ns_fx, ns_fy, width / 2.0, height / 2.0),
        )
        proj = render_data_ns.last_proj_info[0] or {}
        result["nonsquare_projection"] = {
            "fx": proj.get("fx"),
            "fy": proj.get("fy"),
            "used_custom_frustum": proj.get("used_custom_frustum"),
            "square_pixels": proj.get("square_pixels"),
            "left": proj.get("left"),
            "right": proj.get("right"),
            "bottom": proj.get("bottom"),
            "top": proj.get("top"),
        }
        if proj.get("used_custom_frustum") is not True or proj.get("square_pixels") is True:
            raise RuntimeError(f"non-square projection was not applied as a custom frustum: {proj}")
        if abs(float(proj["fy"]) - ns_fy) > 1e-4 or abs(float(proj["fx"]) - float(proj["fy"])) < 1.0:
            raise RuntimeError(f"non-square fy was stretched or not forwarded: {proj}")
        expected_planes = pinhole_frustum_planes(ns_fx, ns_fy, width / 2.0, height / 2.0, 0.1, width, height)
        stretched = pinhole_frustum_planes(ns_fx, ns_fx, width / 2.0, height / 2.0, 0.1, width, height)
        if abs(float(proj["bottom"]) - expected_planes[2]) > 1e-4:
            raise RuntimeError(f"frustum bottom does not match R02 formula: {proj} expected={expected_planes}")
        if abs(float(proj["bottom"]) - stretched[2]) < 1e-4:
            raise RuntimeError("frustum matches the stretched square-pixel planes; A.8 wiring failed")
        if sim.step_calls != 0:
            raise RuntimeError("sim.step was called during the non-square projection path")
        _ = outputs_ns, ns_fy_square

        result["gates"] = {
            "rgb_frame_pin_nonzero": True,
            "quat_w_world": True,
            "nonsquare_projection": True,
            "tick_wait_no_sim_step": True,
            "zero_disk_no_depth": True,
        }
        result["ok"] = all(result["gates"].values())
        try:
            rgb = outputs["rgb"].torch.detach().cpu().numpy()[0]
            ppm = evidence / "happy_path_rgb.ppm"
            header = f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii")
            ppm.write_bytes(header + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
            result["rgb_ppm"] = str(ppm)
        except Exception as exc:  # noqa: BLE001
            _r10_log(log_path, f"could not write rgb ppm: {type(exc).__name__}: {exc}")
        _r10_log(log_path, "happy_path ok " + json.dumps({"gates": result["gates"], "stats": stats}, default=str))
        return result
    finally:
        if lease is not None:
            try:
                lease.release()
            except Exception as exc:  # noqa: BLE001
                _r10_log(log_path, f"lease.release after happy_path: {type(exc).__name__}: {exc}")
        _write_json(evidence / "happy_path_result.json", result)


def run_real_host_timeout(evidence: Path, log_path: Path) -> dict:
    """Isolated session: short readback timeout must fail-closed, not return a frame."""
    from test_r02_camera_pose_cartpole import CAMERA_POS, CAMERA_QUAT_W_WORLD

    result = {
        "ok": False,
        "case": "timeout_fail_closed",
        "pid": os.getpid(),
        "n02_resource_release_gap_open": True,
        "used_sim_step": False,
        "used_request_frame_capture": False,
        "timed_out": False,
        "buffer_unchanged": False,
        "no_old_frame": False,
    }
    lease = None
    try:
        lease, ctx, native, probe = _acquire_fresh_renderer_context(log_path)
        _startup_and_load_cartpole(ctx, native, log_path)
        width, height = 96, 96
        renderer, render_data, outputs, sim, pose, _fxfy = _make_real_renderer(
            ctx, width=width, height=height, timeout_ticks=1
        )
        _wait_rtt(ctx, log_path)
        sentinel = 9
        outputs["rgb"].torch.fill_(sentinel)
        before = int(outputs["rgb"].torch.sum().item())
        camera_data = FakeCameraData()
        renderer.prepare_capture(render_data, camera_data, _frame([4]))
        renderer.update_transforms()
        renderer.update_geometries()
        renderer.update_camera(render_data, *pose)
        timed_out = False
        try:
            renderer.render(render_data)
        except O3DERendererError as exc:
            if "timed out" not in str(exc):
                raise RuntimeError(f"render failed, but not with a timeout: {exc}") from exc
            timed_out = True
            result["timeout_message"] = str(exc)
        if not timed_out:
            raise RuntimeError("short readback_timeout_ticks=1 did not fail-closed; a frame was produced")
        after = int(outputs["rgb"].torch.sum().item())
        if after != before or after != sentinel * outputs["rgb"].torch.numel():
            raise RuntimeError(f"timeout path mutated the camera buffer (before={before} after={after})")
        try:
            renderer.read_output(render_data, camera_data)
            raise RuntimeError("read_output succeeded after a timeout; would return an old or zero frame")
        except O3DERendererError:
            result["no_old_frame"] = True
        result["timed_out"] = True
        result["buffer_unchanged"] = True
        result["used_sim_step"] = sim.step_calls > 0
        result["used_request_frame_capture"] = probe.counts.get("request_frame_capture", 0) > 0
        result["request_frame_capture_calls"] = int(probe.counts.get("request_frame_capture", 0))
        if sim.step_calls != 0:
            raise RuntimeError(f"sim.step was called {sim.step_calls} times during the timeout wait")
        if probe.counts.get("request_frame_capture", 0) != 0:
            raise RuntimeError("timeout path called request_frame_capture")
        result["ok"] = True
        _r10_log(log_path, "timeout_fail_closed ok")
        return result
    finally:
        if lease is not None:
            try:
                lease.release()
            except Exception as exc:  # noqa: BLE001
                _r10_log(log_path, f"lease.release after timeout case: {type(exc).__name__}: {exc}")
        _write_json(evidence / "timeout_fail_closed_result.json", result)


def run_fake_unit_tests(evidence: Path, log_path: Path) -> dict:
    """Re-run the pure Python / fake-Host suite in a child pytest (no real Host)."""
    test_path = str(Path(__file__).resolve())
    cmd = [_python(), "-m", "pytest", test_path, "-q", "--tb=short", "-k", "not TestRealNativeHostIntegration"]
    _r10_log(log_path, f"fake-host unit cmd={cmd}")
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("ISAACLAB_R10_REAL_HOST", None)
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False, timeout=CASE_TIMEOUT_SEC)
    (evidence / "fake_unit_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (evidence / "fake_unit_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    payload = {
        "ok": completed.returncode == 0,
        "exit": completed.returncode,
        "cmd": cmd,
        "stdout_tail": (completed.stdout or "")[-4000:],
        "stderr_tail": (completed.stderr or "")[-2000:],
    }
    _write_json(evidence / "fake_unit_result.json", payload)
    _r10_log(log_path, f"fake-host unit exit={completed.returncode} ok={payload['ok']}")
    if completed.returncode != 0:
        raise RuntimeError(f"fake-host unit tests failed, exit={completed.returncode}")
    return payload


def run_kitless_unit_regression(evidence: Path, log_path: Path) -> dict:
    test_dir = Path(__file__).resolve().parent
    files = [str(test_dir / name) for name in KITLESS_TESTS if (test_dir / name).is_file()]
    missing = [name for name in KITLESS_TESTS if not (test_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"kitless test files missing: {missing}")
    cmd = [_python(), "-m", "pytest", "-q", "-m", "kitless and unit", "--tb=short", *files]
    _r10_log(log_path, f"kitless unit pytest cmd={cmd}")
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("ISAACLAB_R10_REAL_HOST", None)
    completed = subprocess.run(
        cmd, capture_output=True, text=True, env=env, check=False, timeout=CASE_TIMEOUT_SEC, cwd=str(test_dir)
    )
    (evidence / "kitless_unit_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (evidence / "kitless_unit_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    payload = {
        "ok": completed.returncode == 0,
        "exit": completed.returncode,
        "cmd": cmd,
        "files": files,
        "stdout_tail": (completed.stdout or "")[-4000:],
        "stderr_tail": (completed.stderr or "")[-2000:],
        "n02_resource_release_gap_open": True,
    }
    _write_json(evidence / "kitless_unit_result.json", payload)
    _r10_log(log_path, f"kitless unit exit={completed.returncode} ok={payload['ok']}")
    if completed.returncode != 0:
        raise RuntimeError(f"kitless unit tests failed, exit={completed.returncode}; see kitless_unit_stdout.log")
    return payload


def _run_case_subprocess(case: str, evidence: Path, log_path: Path) -> dict:
    env = os.environ.copy()
    env["TEMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["TMP"] = r"C:\Users\cloud.jin\Workspace\tmp"
    env["ISAACLAB_R10_EVIDENCE"] = str(evidence)
    env["PYTHONUNBUFFERED"] = "1"
    # Child cases that Create a Host must not inherit a parent flag in a way
    # that would let pytest auto-start more sessions; workers are script cases.
    env.pop("ISAACLAB_R10_REAL_HOST", None)
    cmd = [_python(), str(Path(__file__).resolve()), "--case", case]
    _r10_log(log_path, f"subprocess start case={case} cmd={cmd}")
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False, timeout=CASE_TIMEOUT_SEC)
    (evidence / f"{case}_stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (evidence / f"{case}_stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    payload_path = evidence / f"{case}_result.json"
    payload: dict = {
        "ok": False,
        "exit": completed.returncode,
        "stdout_tail": (completed.stdout or "")[-2000:],
        "stderr_tail": (completed.stderr or "")[-2000:],
    }
    if payload_path.is_file():
        try:
            payload.update(json.loads(payload_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            payload["json_error"] = str(exc)
    payload["exit"] = completed.returncode
    payload["ok"] = bool(payload.get("ok")) and completed.returncode == 0
    _r10_log(log_path, f"subprocess end case={case} exit={completed.returncode} ok={payload.get('ok')}")
    if completed.returncode != 0:
        _r10_log(log_path, f"subprocess stderr tail: {(completed.stderr or '')[-1500:]}")
    if completed.returncode == ACCESS_VIOLATION:
        payload["crashed"] = True
        payload["crash"] = "0xC0000005"
        payload["ok"] = False
        _r10_log(log_path, f"subprocess case={case} crashed with ACCESS_VIOLATION")
    return payload


def run_r10_phase_b(evidence: Path | None = None) -> dict:
    evidence = Path(evidence or _case_evidence())
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "r10.log"
    if log_path.exists():
        log_path.unlink()
    _r10_log(log_path, "R10 O3DERenderer Phase B start")
    _r10_log(log_path, f"python={_python()} version={sys.version.replace(chr(10), ' ')}")
    _r10_log(log_path, "N02 historical resource-release assertion gap remains OPEN")
    _r10_log(log_path, "same-process Close() then Create() remains forbidden")
    _r10_log(log_path, "Phase 1 is not claimed complete; zero-copy is not claimed")
    result = {
        "ok": False,
        "pid": os.getpid(),
        "n02_resource_release_gap_open": True,
        "phase1_complete": False,
        "phase0_unconditional": False,
        "claimed_zero_copy": False,
    }
    # Non-host first. Then serial Host sessions, never in parallel. Stop on first failure.
    result["fake_unit"] = run_fake_unit_tests(evidence, log_path)
    result["kitless_unit"] = run_kitless_unit_regression(evidence, log_path)
    result["happy_path"] = _run_case_subprocess("happy_path", evidence, log_path)
    if not result["happy_path"].get("ok"):
        result["ok"] = False
        _write_json(evidence / "r10_result.json", result)
        raise RuntimeError("R10 happy_path real-Host case failed; stopping the batch")
    result["timeout_fail_closed"] = _run_case_subprocess("timeout_fail_closed", evidence, log_path)
    if not result["timeout_fail_closed"].get("ok"):
        result["ok"] = False
        _write_json(evidence / "r10_result.json", result)
        raise RuntimeError("R10 timeout_fail_closed real-Host case failed; stopping the batch")
    happy_gates = result["happy_path"].get("gates") or {}
    result["gates"] = {
        "fake_unit": bool(result["fake_unit"].get("ok")),
        "kitless_unit": bool(result["kitless_unit"].get("ok")),
        "rgb_frame_pin_nonzero": bool(happy_gates.get("rgb_frame_pin_nonzero")),
        "quat_w_world": bool(happy_gates.get("quat_w_world")),
        "nonsquare_projection": bool(happy_gates.get("nonsquare_projection")),
        "timeout_fail_closed": bool(result["timeout_fail_closed"].get("ok")),
        "tick_wait_no_sim_step": bool(happy_gates.get("tick_wait_no_sim_step")),
        "zero_disk_no_depth": bool(happy_gates.get("zero_disk_no_depth")),
    }
    result["ok"] = all(result["gates"].values())
    _write_json(evidence / "r10_result.json", result)
    _r10_log(log_path, "R10 Phase B summary " + json.dumps({"ok": result["ok"], "gates": result["gates"]}, default=str))
    if not result["ok"]:
        raise RuntimeError("R10 Phase B self-test did not pass")
    return result


@pytest.fixture(scope="module")
def _real_host_batch(tmp_path_factory):
    """Run the two isolated real-Host sessions once for the pytest class."""
    if not _real_host_requested():
        pytest.skip("Phase B only: set ISAACLAB_R10_REAL_HOST=1")
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "pytest_real_host.log"
    happy = _run_case_subprocess("happy_path", evidence, log_path)
    if not happy.get("ok"):
        pytest.fail(f"real-Host happy_path failed; stopping the batch: exit={happy.get('exit')} {happy.get('timeout_message') or happy.get('stderr_tail')}")
    timeout = _run_case_subprocess("timeout_fail_closed", evidence, log_path)
    if not timeout.get("ok"):
        pytest.fail(f"real-Host timeout_fail_closed failed; stopping the batch: exit={timeout.get('exit')}")
    return {"happy_path": happy, "timeout_fail_closed": timeout}


@pytest.mark.skipif(not _real_host_requested(), reason="Phase B only: set ISAACLAB_R10_REAL_HOST=1")
class TestRealNativeHostIntegration:
    """Real Atom Native Host cases. The pytest process does not Create a Host.

    Happy-path gates share one child session. The sticky-FAILED timeout case
    always runs in a different child process, and never in parallel with another
    Atom Host. Same-process Close() then Create() is forbidden.
    """

    def test_real_host_rgb_frame_pin_and_nonzero_image(self, _real_host_batch):
        happy = _real_host_batch["happy_path"]
        assert happy.get("ok")
        assert (happy.get("gates") or {}).get("rgb_frame_pin_nonzero")
        stats = happy.get("image_stats") or {}
        assert not stats.get("constant")
        pin = happy.get("pin") or {}
        assert set(FRAME_PIN_FIELDS) <= set(pin)

    def test_real_host_quat_w_world_convention(self, _real_host_batch):
        happy = _real_host_batch["happy_path"]
        pose = happy.get("pose_info") or {}
        assert pose.get("input_convention") == "world"
        assert pose.get("input_quat_name") == "quat_w_world"

    def test_real_host_nonsquare_projection(self, _real_host_batch):
        happy = _real_host_batch["happy_path"]
        assert (happy.get("gates") or {}).get("nonsquare_projection")
        proj = happy.get("nonsquare_projection") or {}
        assert proj.get("used_custom_frustum") is True
        assert proj.get("square_pixels") is False

    def test_real_host_timeout_fail_closed(self, _real_host_batch):
        timeout = _real_host_batch["timeout_fail_closed"]
        assert timeout.get("ok")
        assert timeout.get("timed_out")
        assert timeout.get("buffer_unchanged")
        assert timeout.get("no_old_frame")
        assert not timeout.get("used_sim_step")

    def test_real_host_tick_wait_does_not_call_sim_step(self, _real_host_batch):
        happy = _real_host_batch["happy_path"]
        assert (happy.get("gates") or {}).get("tick_wait_no_sim_step")
        assert not happy.get("used_sim_step")

    def test_real_host_zero_disk_and_no_depth_claim(self, _real_host_batch):
        happy = _real_host_batch["happy_path"]
        assert (happy.get("gates") or {}).get("zero_disk_no_depth")
        assert not happy.get("used_request_frame_capture")
        assert not happy.get("delivered_depth")


def _main() -> None:
    # Make this test directory importable when launched as a script.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    case = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--case":
        case = sys.argv[2]
    evidence = _case_evidence()
    evidence.mkdir(parents=True, exist_ok=True)
    if case == "all":
        payload = run_r10_phase_b(evidence)
        if not payload.get("ok"):
            raise SystemExit("R10 Phase B self-test did not pass")
    elif case == "fake_unit":
        payload = run_fake_unit_tests(evidence, evidence / "fake_unit.log")
        if not payload.get("ok"):
            raise SystemExit("fake_unit case failed")
    elif case == "kitless_unit":
        payload = run_kitless_unit_regression(evidence, evidence / "kitless_unit.log")
        if not payload.get("ok"):
            raise SystemExit("kitless_unit case failed")
    elif case == "happy_path":
        log_path = evidence / "happy_path.log"
        payload = run_real_host_happy_path(evidence, log_path)
        _write_json(evidence / "happy_path_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("happy_path case failed")
    elif case == "timeout_fail_closed":
        log_path = evidence / "timeout_fail_closed.log"
        payload = run_real_host_timeout(evidence, log_path)
        _write_json(evidence / "timeout_fail_closed_result.json", payload)
        if not payload.get("ok"):
            raise SystemExit("timeout_fail_closed case failed")
    else:
        raise SystemExit(f"unknown case {case}")


if __name__ == "__main__":
    _main()
