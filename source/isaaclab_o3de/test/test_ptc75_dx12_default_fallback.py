# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless checks: DX12 GPU copy product default + CPU fallback accounting.

Must not Create or Tick a Native Host. Does not claim zero-copy.
"""

from __future__ import annotations

import pytest

from isaaclab_o3de.renderers import O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERenderer
from test_r10_o3de_renderer import (
    FakeNativeContext,
    FakeSimulation,
    _make_renderer,
    _official_step,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_product_default_prefers_dx12_and_fake_falls_back_to_cpu():
    renderer, render_data, outputs, sim, context, spec = _make_renderer()
    assert renderer.cfg.frame_transport == "dx12_gpu_copy"
    assert renderer.cfg.experimental_nvidia_dx12_cuda is True
    assert renderer.cfg.headless is False
    _official_step(renderer, render_data, frame_value=3)
    ledger = renderer.last_frame_ledger
    assert ledger is not None
    assert ledger["frame_transport"] == "cpu_readback"
    assert ledger["zero_copy"] is False
    assert "image_path" not in ledger
    assert ledger.get("transport_fallback") is True
    assert ledger.get("transport_fallback_reason")
    assert "submit_offscreen_shared_export" in str(ledger.get("transport_fallback_reason"))
    assert context.request_frame_capture_calls == 0
    renderer.close()


def test_force_cpu_readback_has_no_fallback_flag():
    cfg = O3DERendererCfg(frame_transport="cpu_readback")
    assert cfg.experimental_nvidia_dx12_cuda is False
    renderer, render_data, outputs, sim, context, spec = _make_renderer(cfg=cfg)
    _official_step(renderer, render_data, frame_value=4)
    ledger = renderer.last_frame_ledger
    assert ledger["frame_transport"] == "cpu_readback"
    assert ledger["zero_copy"] is False
    assert "image_path" not in ledger
    assert ledger.get("transport_fallback") is not True
    renderer.close()


def test_injected_shared_import_failure_falls_back_and_records_cpu():
    """Prove import-failure fallback without claiming GPU success."""

    class SharedExportFake(FakeNativeContext):
        def submit_offscreen_shared_export(self, view_id, aov, pin, **extra):
            return self.submit(view_id, aov, pin, **extra)

        def poll_offscreen_shared_export(self, capture_id):
            return self.poll(capture_id)

        def release_offscreen_shared_export(self, capture_id):
            return None

    cfg = O3DERendererCfg()
    sim = FakeSimulation()
    ctx = SharedExportFake()
    renderer = O3DERenderer(cfg, sim=sim, context=ctx)
    renderer._inject_force_gpu_import_failure = True
    from test_r10_o3de_renderer import _camera_cfg, _spec, _outputs, _frame, FakeCameraData
    import numpy as np

    camera = _camera_cfg(data_types=["rgb"], renderer_cfg=cfg)
    renderer.prepare_stage(None, 1)
    rd = renderer.create_render_data(_spec(camera, num_envs=1))
    outputs = _outputs("rgb", 1, rd.height, rd.width)
    renderer.set_outputs(rd, outputs)
    camera_data = FakeCameraData()
    renderer.prepare_capture(rd, camera_data, _frame([1]))
    pos = np.zeros((1, 3), np.float32)
    ori = np.zeros((1, 4), np.float32)
    ori[:, 0] = 1.0
    K = np.array([[80.0, 0, 48.0], [0, 80.0, 48.0], [0, 0, 1]], np.float32)[None, ...]
    renderer.update_camera(rd, pos, ori, K)
    renderer.render(rd)
    renderer.read_output(rd, camera_data)
    ledger = renderer.last_frame_ledger
    assert ledger["frame_transport"] == "cpu_readback"
    assert ledger["zero_copy"] is False
    assert "image_path" not in ledger or ledger.get("image_path") != "dx12_cuda_shared_import"
    assert ledger.get("transport_fallback") is True
    assert "injected shared-import failure" in str(ledger.get("transport_fallback_reason"))
    renderer.close()
