# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless checks: optional Vulkan GPU copy transport, product default unchanged.

Must not Create or Tick a Native Host. Does not claim zero-copy.
Does not make vulkan_gpu_copy the product default.
"""

from __future__ import annotations

import numpy as np
import pytest

from isaaclab_o3de.renderers import O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERenderer
from test_r10_o3de_renderer import (
    FakeCameraData,
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _frame,
    _make_renderer,
    _official_step,
    _outputs,
    _spec,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_product_default_remains_dx12_not_vulkan():
    cfg = O3DERendererCfg()
    assert cfg.frame_transport == "dx12_gpu_copy"
    assert cfg.experimental_nvidia_dx12_cuda is True
    assert cfg.headless is False
    vulkan = O3DERendererCfg(frame_transport="vulkan_gpu_copy")
    assert vulkan.frame_transport == "vulkan_gpu_copy"
    assert vulkan.experimental_nvidia_dx12_cuda is False
    assert vulkan.headless is False


def test_zero_copy_still_rejected():
    with pytest.raises(ValueError, match="frame_transport must be 'dx12_gpu_copy'"):
        O3DERendererCfg(frame_transport="zero_copy")


def test_explicit_vulkan_on_fake_host_falls_back_to_cpu():
    cfg = O3DERendererCfg(frame_transport="vulkan_gpu_copy")
    renderer, render_data, outputs, sim, context, spec = _make_renderer(cfg=cfg)
    assert renderer.cfg.frame_transport == "vulkan_gpu_copy"
    _official_step(renderer, render_data, frame_value=3)
    ledger = renderer.last_frame_ledger
    assert ledger is not None
    assert ledger["frame_transport"] == "cpu_readback"
    assert ledger["zero_copy"] is False
    assert "image_path" not in ledger
    assert ledger.get("transport_fallback") is True
    assert ledger.get("transport_fallback_reason")
    assert "submit_offscreen_shared_export" in str(ledger.get("transport_fallback_reason"))
    assert ledger["cfg_frame_transport"] == "vulkan_gpu_copy"
    assert context.request_frame_capture_calls == 0
    renderer.close()


def test_force_cpu_still_works_when_vulkan_is_available_as_option():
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


def test_injected_vulkan_import_failure_falls_back_and_is_not_gpu_success():
    class SharedExportFake(FakeNativeContext):
        def submit_offscreen_shared_export(self, view_id, aov, pin, **extra):
            return self.submit(view_id, aov, pin, **extra)

        def poll_offscreen_shared_export(self, capture_id):
            info = self.poll(capture_id)
            info = dict(info)
            info["api_name"] = "vulkan"
            info["memory_handle_type"] = "opaque_win32"
            info["semaphore_handle_type"] = "timeline_opaque_win32"
            return info

        def release_offscreen_shared_export(self, capture_id):
            return None

    cfg = O3DERendererCfg(frame_transport="vulkan_gpu_copy")
    sim = FakeSimulation()
    ctx = SharedExportFake()
    renderer = O3DERenderer(cfg, sim=sim, context=ctx)
    renderer._inject_force_gpu_import_failure = True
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
    assert "image_path" not in ledger or ledger.get("image_path") != "vulkan_cuda_shared_import"
    assert ledger.get("transport_fallback") is True
    assert "injected shared-import failure" in str(ledger.get("transport_fallback_reason"))
    renderer.close()
