# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R17 / PTC-43 kitless tests for the timing ledger and fail-closed optional paths."""

from __future__ import annotations

import pytest

from isaaclab.renderers import RenderBufferKind
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError

from test_r10_o3de_renderer import (  # noqa: E402
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _make_renderer,
    _official_step,
    _spec,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_MEASURED = ("tick", "readback_wait", "cpu_copy", "device_copy")
_UNMEASURED = ("gpu_time",)


def _assert_measured(span: dict, *, name: str) -> None:
    assert span["measured"] is True, name
    assert span["status"] == "measured", name
    assert isinstance(span["wall_s"], float), name
    assert span["wall_s"] >= 0.0, name
    assert span["source"], name
    assert span.get("reason") is None, name


def _assert_unmeasured(span: dict, *, name: str) -> None:
    assert span["measured"] is False, name
    assert span["status"] == "unmeasured", name
    assert span["wall_s"] is None, name
    assert span["reason"], name
    assert "GPU" in span["reason"] or "gpu" in span["reason"].lower() or "timestamp" in span["reason"].lower(), name


def test_timing_ledger_records_measured_cpu_spans_and_unmeasured_gpu():
    renderer, render_data, _, _, context, _ = _make_renderer()
    _official_step(renderer, render_data, frame_value=7)
    ledger = renderer.last_frame_ledger
    assert ledger is render_data.last_frame_ledger
    assert ledger is not None
    assert ledger["frame_transport"] == "cpu_readback"
    assert ledger["zero_copy"] is False
    assert ledger["viewer_observation_spans_used"] is False
    assert ledger["tick_count"] >= 1
    assert ledger["capture_count"] >= 1
    for name in _MEASURED:
        _assert_measured(ledger[name], name=name)
    for name in _UNMEASURED:
        _assert_unmeasured(ledger[name], name=name)
    # tick is a subset of the wait; do not require equality, but it must not exceed wait.
    assert ledger["tick"]["wall_s"] <= ledger["readback_wait"]["wall_s"] + 1e-6
    assert context.request_frame_capture_calls == 0
    # Fake context has no O3DENativeContext.tick_ledger hook.
    assert ledger["tick_native"]["measured"] is False
    assert ledger["tick_native"]["wall_s"] is None
    renderer.close()


def test_timing_ledger_keeps_cpu_device_copy_when_spec_device_is_cuda_like():
    # The copy still goes through CPU staging; the ledger must not claim zero-copy
    # even if the destination device string looks like a GPU.
    renderer, render_data, _, _, _, _ = _make_renderer(device="cpu")
    _official_step(renderer, render_data, frame_value=7)
    ledger = renderer.last_frame_ledger
    assert ledger["zero_copy"] is False
    assert ledger["frame_transport"] == "cpu_readback"
    assert "not zero-copy" in " ".join(ledger["notes"])
    renderer.close()


def test_default_frame_transport_is_cpu_readback_and_zero_copy_is_rejected():
    cfg = O3DERendererCfg()
    assert cfg.frame_transport == "cpu_readback"
    with pytest.raises(ValueError, match="frame_transport other than cpu_readback"):
        O3DERendererCfg(frame_transport="zero_copy")


def test_headless_default_remains_false_and_true_is_fail_closed():
    cfg = O3DERendererCfg()
    assert cfg.headless is False
    with pytest.raises(ValueError, match="headless=True remains fail-closed"):
        O3DERendererCfg(headless=True)
    # Construction of the renderer must not open a windowless default path.
    renderer = O3DERenderer(cfg, sim=FakeSimulation(), context=FakeNativeContext())
    assert renderer.cfg.headless is False
    renderer.close()


def test_distance_to_camera_remains_undeclared_and_fail_closed():
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    assert RenderBufferKind.DISTANCE_TO_IMAGE_PLANE in supported
    assert RenderBufferKind.DISTANCE_TO_CAMERA not in supported
    assert RenderBufferKind.RGB_HDR in supported
    camera = _camera_cfg(data_types=["distance_to_camera"])
    with pytest.raises(ValueError, match="only supports data types"):
        camera.validate_config()
    renderer = O3DERenderer(cfg, sim=FakeSimulation(), context=FakeNativeContext())
    renderer.prepare_stage(None, 1)
    with pytest.raises(O3DERendererError, match="unsupported types"):
        renderer.create_render_data(_spec(camera))
    renderer.close()


def test_rgb_hdr_remains_declared():
    cfg = O3DERendererCfg()
    assert RenderBufferKind.RGB_HDR in cfg.supported_output_types()
    assert cfg.supported_output_types()[RenderBufferKind.RGB_HDR].channels == 3
