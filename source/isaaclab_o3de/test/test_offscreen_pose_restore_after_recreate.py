# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: size-mismatch recreate must rewrite camera pose onto the new view.

Regression for the silent-skip path: after destroy/create of the same view_id,
`_last_host_pose_by_view` still holding the pre-recreate pose made
`_apply_stored_env_pose` treat the writeback as a no-op, leaving Atom's default
view. Fix: clear the cache in `_recreate_offscreen_view_keep_id` and fail-closed
if writeback does not record a new host pose.
"""

from __future__ import annotations

import numpy as np
import pytest

from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError

from test_r10_o3de_renderer import (  # noqa: E402
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _intrinsics,
    _orientations,
    _positions,
    _spec,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_POS = [[0.12, -0.34, 0.56]]
_QUAT = [[0.0, 0.0, 0.0, 1.0]]


def _ready_renderer():
    ctx = FakeNativeContext()
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=ctx)
    renderer.prepare_stage(None, 1)
    camera = _camera_cfg(data_types=["rgb"])
    camera.validate_config()
    data = renderer.create_render_data(_spec(camera))
    renderer.update_camera(
        data,
        _positions(_POS),
        _orientations(_QUAT),
        _intrinsics(80.0, 80.0, 48.0, 48.0),
    )
    assert int(data.view_ids[0]) in renderer._last_host_pose_by_view
    assert len(ctx.pose_calls) >= 1
    return renderer, ctx, data


def test_recreate_clears_pose_cache_so_equal_pose_is_not_skipped():
    renderer, ctx, data = _ready_renderer()
    view_id = int(data.view_ids[0])
    pos = np.ascontiguousarray(data.env_positions[0], dtype=np.float32)
    quat = np.ascontiguousarray(data.env_orientations[0], dtype=np.float32)

    assert renderer._host_pose_already_applied(view_id, pos, quat) is True

    n_before = len(ctx.pose_calls)
    renderer._recreate_offscreen_view_keep_id(view_id, int(data.width), int(data.height))

    assert view_id not in renderer._last_host_pose_by_view
    assert renderer._host_pose_already_applied(view_id, pos, quat) is False

    renderer._apply_stored_env_pose(data, 0)
    assert len(ctx.pose_calls) == n_before + 1
    assert ctx.pose_calls[-1]["view_id"] == view_id
    assert view_id in renderer._last_host_pose_by_view
    renderer.close()


def test_recreate_without_clear_would_skip_writeback_contract():
    """Document the bug: if cache were kept, apply would skip. Fix clears it."""
    renderer, ctx, data = _ready_renderer()
    view_id = int(data.view_ids[0])
    pos = np.ascontiguousarray(data.env_positions[0], dtype=np.float32)
    quat = np.ascontiguousarray(data.env_orientations[0], dtype=np.float32)

    ctx.destroy_offscreen_view(view_id)
    ctx.create_offscreen_view(view_id, int(data.width), int(data.height), "IsaacLabOffscreenRT")
    # deliberately keep cache — pre-fix contract
    assert renderer._host_pose_already_applied(view_id, pos, quat) is True
    n_before = len(ctx.pose_calls)
    renderer._apply_stored_env_pose(data, 0)
    assert len(ctx.pose_calls) == n_before  # skipped — the bug
    renderer.close()


def test_pose_writeback_failure_after_recreate_is_fail_closed():
    renderer, ctx, data = _ready_renderer()
    view_id = int(data.view_ids[0])

    def _boom(*args, **kwargs):
        raise RuntimeError("injected set_offscreen_camera_pose failure")

    renderer._recreate_offscreen_view_keep_id(view_id, int(data.width), int(data.height))
    ctx.set_offscreen_camera_pose = _boom  # type: ignore[method-assign]
    with pytest.raises(O3DERendererError, match="set_offscreen_camera_pose failed"):
        renderer._apply_stored_env_pose(data, 0)
    try:
        renderer.close()
    except Exception:
        pass


def test_size_recovery_orders_pose_projection_before_warmup_then_submit():
    """Regression: warmup-before-pose made DX12 immediate-copy return external frame."""
    renderer, ctx, data = _ready_renderer()
    view_id = int(data.view_ids[0])
    events: list[str] = []

    orig_pose = ctx.set_offscreen_camera_pose
    orig_proj = ctx.set_offscreen_camera_projection
    orig_tick = ctx.tick
    orig_submit = ctx.submit

    def pose_wrap(*args, **kwargs):
        events.append("pose")
        return orig_pose(*args, **kwargs)

    def proj_wrap(*args, **kwargs):
        events.append("proj")
        return orig_proj(*args, **kwargs)

    def tick_wrap():
        events.append("tick")
        return orig_tick()

    mismatch_left = {"n": 1}

    def submit_wrap(*args, **kwargs):
        if mismatch_left["n"] > 0:
            mismatch_left["n"] -= 1
            events.append("submit_fail_size")
            raise RuntimeError(
                "offscreen color attachment size 512x512 does not match declared 96x96; "
                "pipeline may not have rebuilt yet"
            )
        events.append("submit_ok")
        return orig_submit(*args, **kwargs)

    ctx.set_offscreen_camera_pose = pose_wrap  # type: ignore[method-assign]
    ctx.set_offscreen_camera_projection = proj_wrap  # type: ignore[method-assign]
    ctx.tick = tick_wrap  # type: ignore[method-assign]
    ctx.submit = submit_wrap  # type: ignore[method-assign]
    ctx.submit_offscreen_readback = submit_wrap  # type: ignore[method-assign]

    n_pose_before = len(ctx.pose_calls)
    n_proj_before = len(ctx.proj_calls)
    # Drive recovery through _submit_aov (cpu submit path on FakeNativeContext).
    pin = {"frame_id": 1, "scene_generation": 2, "physics_step_count": 3}
    data.pending_pin = pin
    data.staging_env_idx = 0
    capture_id = renderer._submit_aov(
        view_id,
        pin,
        1,
        declared_width=int(data.width),
        declared_height=int(data.height),
    )
    assert int(capture_id) > 0
    assert mismatch_left["n"] == 0
    assert "submit_fail_size" in events and "submit_ok" in events
    # After recreate: pose then proj, then warmup ticks, then successful submit.
    fail_i = events.index("submit_fail_size")
    ok_i = events.index("submit_ok")
    window = events[fail_i + 1 : ok_i]
    assert "pose" in window, window
    assert "proj" in window, window
    pose_i = window.index("pose")
    proj_i = window.index("proj")
    ticks_after_cam = [e for e in window[max(pose_i, proj_i) + 1 :] if e == "tick"]
    assert len(ticks_after_cam) >= 16, window
    assert pose_i < window.index("tick") or proj_i < window.index("tick")
    # No tick between recreate and first camera restore in the recovery window:
    # first event after size-fail should be pose (or destroy/create side effects only via pose/proj).
    assert window[0] == "pose", window
    assert proj_i == pose_i + 1, window
    assert len(ctx.pose_calls) == n_pose_before + 1
    assert len(ctx.proj_calls) >= n_proj_before + 1
    renderer.close()
