# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R16 / PTC-42 kitless tests for the verified ``rgb_hdr`` AOV.

Live Case 0 (rerun2, narrowed whitelist) verified ``DisplayMapperPass.Input``
as a pre-tonemap ``R16G16B16A16_FLOAT`` buffer and compared it against LDR
``Pipeline.PipelineOutput``. ``albedo`` / ``normals`` stay fail-closed under
A.17. ``motion_vectors`` stay fail-closed because a world +Y 0.25 m camera
displacement only produced float16-epsilon residuals, not a closed unit or
magnitude. Real Native Host cases are launched as independent subprocesses
and are not collected by pytest.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import warp as wp

from isaaclab.renderers import RenderBufferKind
from isaaclab.utils import validate
from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError

from test_r10_o3de_renderer import (  # noqa: E402
    FakeCameraData,
    FakeNativeContext,
    FakeSimulation,
    _camera_cfg,
    _frame,
    _intrinsics,
    _official_step,
    _orientations,
    _positions,
    _proxy,
    _spec,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_FORBIDDEN_KINDS = (
            "simple_shading",
    "simple_shading_col",
    "simple_shading_dep",
)

_HDR_HIERARCHY = [
    "Root",
    "IsaacLabOffscreen_1",
    "Pipeline",
    "PostProcessPass",
    "LightAdaptation",
    "DisplayMapperPass",
]


def _hdr_outputs(num_envs: int, height: int, width: int, *, device: str = "cpu"):
    return {
        "rgb_hdr": _proxy(wp.zeros((num_envs, height, width, 3), dtype=wp.float32, device=device)),
    }


def _fake_hdr_tree(*, include_display_mapper: bool = True, sample_count: int = 1) -> str:
    display = {
        "name": "DisplayMapperPass",
        "pass_hierarchy": list(_HDR_HIERARCHY),
        "path": ".".join(_HDR_HIERARCHY),
        "is_render_to_texture": True,
        "bindings": [
            {
                "slot": "Input",
                "attachment": {
                    "image_descriptor": {
                        "format": "R16G16B16A16_FLOAT",
                        "width": 96,
                        "height": 96,
                        "sample_count": int(sample_count),
                    }
                },
            }
        ],
        "children": [],
    }
    light = {
        "name": "LightAdaptation",
        "pass_hierarchy": _HDR_HIERARCHY[:-1],
        "path": ".".join(_HDR_HIERARCHY[:-1]),
        "is_render_to_texture": True,
        "bindings": [],
        "children": [display] if include_display_mapper else [],
    }
    post = {
        "name": "PostProcessPass",
        "pass_hierarchy": _HDR_HIERARCHY[:-2],
        "path": ".".join(_HDR_HIERARCHY[:-2]),
        "is_render_to_texture": True,
        "bindings": [],
        "children": [light],
    }
    pipeline = {
        "name": "Pipeline",
        "pass_hierarchy": _HDR_HIERARCHY[:3],
        "path": ".".join(_HDR_HIERARCHY[:3]),
        "is_render_to_texture": True,
        "bindings": [
            {
                "slot": "PipelineOutput",
                "attachment": {
                    "image_descriptor": {
                        "format": "R8G8B8A8_UNORM",
                        "width": 96,
                        "height": 96,
                        "sample_count": 1,
                    }
                },
            }
        ],
        "children": [post],
    }
    offscreen = {
        "name": "IsaacLabOffscreen_1",
        "pass_hierarchy": _HDR_HIERARCHY[:2],
        "path": ".".join(_HDR_HIERARCHY[:2]),
        "is_render_to_texture": True,
        "bindings": [],
        "children": [pipeline],
    }
    root = {
        "name": "Root",
        "pass_hierarchy": ["Root"],
        "path": "Root",
        "is_render_to_texture": True,
        "bindings": [],
        "children": [offscreen],
    }
    return json.dumps(
        {
            "pipelines": [
                {
                    "id": "IsaacLabOffscreen_1",
                    "root_pass_template": "MainPipelineRenderToTexture",
                    "tree": root,
                }
            ]
        }
    )


class FakeHdrNativeContext(FakeNativeContext):
    """Fake host that can emit a pre-tonemap DisplayMapper Input buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.include_display_mapper = True
        self.force_uint8_for_hdr = False
        self.hdr_sample_count = 1
        self.hdr_pattern_scale = 1.25

    def dump_live_pass_tree(self) -> str:
        return _fake_hdr_tree(
            include_display_mapper=self.include_display_mapper,
            sample_count=self.hdr_sample_count,
        )

    def _maybe_complete(self) -> None:
        pending_before = dict(self._pending)
        super()._maybe_complete()
        for capture_id, payload in list(self._completed.items()):
            record = pending_before.get(capture_id)
            if record is None:
                continue
            kwargs = record.get("kwargs") or {}
            hierarchy = list(kwargs.get("pass_hierarchy") or [])
            is_hdr = kwargs.get("slot_name") == "Input" or (
                hierarchy and hierarchy[-1] == "DisplayMapperPass"
            )
            if not is_hdr:
                continue
            width = int(payload.get("width") or 96)
            height = int(payload.get("height") or 96)
            if self.force_uint8_for_hdr:
                rgba = np.zeros((height, width, 4), dtype=np.uint8)
                rgba[..., 0] = 10
                rgba[..., 1] = 20
                rgba[..., 2] = 30
                rgba[..., 3] = 255
                payload.update(
                    {
                        "channels": 4,
                        "bytes_per_row": width * 4,
                        "byte_count": width * height * 4,
                        "sample_count": int(self.hdr_sample_count),
                        "format": "R8G8B8A8_UNORM",
                        "slot_name": "Input",
                        "data": rgba.tobytes(),
                    }
                )
                continue
            rgba = np.zeros((height, width, 4), dtype=np.float16)
            yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
            rgba[..., 0] = np.float16((xx / max(width - 1, 1)) * self.hdr_pattern_scale)
            rgba[..., 1] = np.float16((yy / max(height - 1, 1)) * 0.5)
            rgba[..., 2] = np.float16(0.25)
            rgba[..., 3] = np.float16(1.0)
            rgba[0, 0, 0] = np.float16(1.5)
            payload.update(
                {
                    "channels": 4,
                    "bytes_per_row": width * 8,
                    "byte_count": width * height * 8,
                    "sample_count": int(self.hdr_sample_count),
                    "format": "R16G16B16A16_FLOAT",
                    "slot_name": "Input",
                    "data": rgba.tobytes(),
                }
            )


def _make_hdr_renderer(*, context=None, data_types=None, cfg=None, device: str = "cpu"):
    data_types = list(data_types or ["rgb_hdr"])
    camera_cfg = _camera_cfg(data_types=data_types, renderer_cfg=cfg or O3DERendererCfg())
    context = context or FakeHdrNativeContext()
    sim = FakeSimulation()
    renderer = O3DERenderer(camera_cfg.renderer_cfg, sim=sim, context=context)
    renderer.prepare_stage(None, 1)
    spec = _spec(camera_cfg, device=device, num_envs=1)
    render_data = renderer.create_render_data(spec)
    outputs = {}
    for kind in data_types:
        if kind == "rgb_hdr":
            outputs.update(_hdr_outputs(1, render_data.height, render_data.width, device=device))
        elif kind in {"depth", "distance_to_image_plane"}:
            outputs[kind] = _proxy(
                wp.zeros((1, render_data.height, render_data.width, 1), dtype=wp.float32, device=device)
            )
        else:
            channels = 4 if kind == "rgba" else 3
            outputs[kind] = _proxy(
                wp.zeros((1, render_data.height, render_data.width, channels), dtype=wp.uint8, device=device)
            )
    renderer.set_outputs(render_data, outputs)
    return renderer, render_data, outputs, sim, context, spec


def _default_pose():
    return (
        _positions([[-5.0, 0.0, 2.0]]),
        _orientations([[0.0, 0.0, 0.0, 1.0]]),
        _intrinsics(80.0, 80.0, 48.0, 48.0),
    )


def test_supported_output_types_include_verified_rgb_hdr_only():
    renderer, _, _, _, _, _ = _make_hdr_renderer()
    supported = renderer.supported_output_types()
    assert RenderBufferKind.RGB_HDR in supported
    assert supported[RenderBufferKind.RGB_HDR].channels == 3
    assert supported[RenderBufferKind.RGB_HDR].dtype is wp.float32
    names = {str(kind) for kind in supported}
    for kind in _FORBIDDEN_KINDS:
        assert kind not in names
    renderer.close()


def test_camera_cfg_accepts_rgb_hdr_and_rejects_unverified_kinds():
    camera = _camera_cfg(data_types=["rgb_hdr"])
    camera.validate_config()
    validate(camera)
    for kind in ("instance_id_segmentation_fast", "simple_shading_full_mdl"):
        denied = _camera_cfg(data_types=[kind])
        with pytest.raises(ValueError, match="only supports data types|simple_shading|not supported"):
            denied.validate_config()


def test_rgb_hdr_fixture_is_float32_nonblank_and_can_exceed_one():
    renderer, render_data, outputs, _, context, _ = _make_hdr_renderer()
    camera_data = _official_step(renderer, render_data, frame_value=7, pose=_default_pose())
    image = outputs["rgb_hdr"].torch
    assert tuple(image.shape) == (1, 96, 96, 3)
    assert image.dtype == torch.float32
    cpu = image[0].cpu().numpy()
    assert np.isfinite(cpu).all()
    assert not np.allclose(cpu, cpu.flat[0])
    assert float(cpu.max()) > 1.0
    assert int((cpu > 1.0).sum()) >= 1
    submits = context.submit_calls
    assert submits, "rgb_hdr must submit a readback"
    kwargs = submits[0]["kwargs"]
    assert kwargs.get("slot_name") == "Input"
    assert list(kwargs.get("pass_hierarchy") or [])[-1] == "DisplayMapperPass"
    assert context.request_frame_capture_calls == 0
    assert render_data.pending_capture_id is None
    renderer.close()


def test_rgb_and_rgb_hdr_are_separate_submits_without_ldr_fallback():
    renderer, render_data, outputs, _, context, _ = _make_hdr_renderer(data_types=["rgb", "rgb_hdr"])
    _official_step(renderer, render_data, frame_value=7, pose=_default_pose())
    kinds = []
    for call in context.submit_calls:
        kwargs = call.get("kwargs") or {}
        if kwargs.get("slot_name") == "Input":
            kinds.append("hdr")
        else:
            kinds.append("color")
    assert kinds == ["color", "hdr"]
    rgb = outputs["rgb"].torch[0].cpu().numpy()
    hdr = outputs["rgb_hdr"].torch[0].cpu().numpy()
    assert rgb.dtype == np.uint8
    assert hdr.dtype == np.float32
    assert not np.allclose(hdr, rgb.astype(np.float32) / 255.0, atol=1e-5)
    assert float(hdr.max()) > 1.0
    assert context.request_frame_capture_calls == 0
    renderer.close()


@pytest.mark.parametrize("kind", ["instance_id_segmentation_fast", "simple_shading_full_mdl"])
def test_unverified_kinds_remain_fail_closed(kind: str):
    camera = _camera_cfg(data_types=[kind])
    # simple_shading_* fails in O3DERendererCfg.validate_camera_cfg (ValueError);
    # other undeclared kinds fail at create_render_data (O3DERendererError).
    if kind.startswith("simple_shading"):
        renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeHdrNativeContext())
        renderer.prepare_stage(None, 1)
        with pytest.raises(ValueError, match="simple_shading|not supported|refusing"):
            renderer.create_render_data(_spec(camera))
        assert kind not in {str(k) for k in renderer.supported_output_types()}
        renderer.close()
        return
    renderer = O3DERenderer(O3DERendererCfg(), sim=FakeSimulation(), context=FakeHdrNativeContext())
    renderer.prepare_stage(None, 1)
    with pytest.raises(O3DERendererError, match="unsupported types"):
        renderer.create_render_data(_spec(camera))
    assert kind not in {str(k) for k in renderer.supported_output_types()}
    renderer.close()


def test_rgb_hdr_wrong_format_does_not_fall_back_to_rgb():
    context = FakeHdrNativeContext()
    context.force_uint8_for_hdr = True
    renderer, render_data, outputs, _, _, _ = _make_hdr_renderer(context=context)
    outputs["rgb_hdr"].torch.fill_(7.0)
    with pytest.raises(O3DERendererError, match="refusing to fall back to LDR rgb"):
        _official_step(renderer, render_data, frame_value=7, pose=_default_pose())
    assert torch.equal(outputs["rgb_hdr"].torch, torch.full_like(outputs["rgb_hdr"].torch, 7.0))
    renderer.close()


def test_rgb_hdr_msaa_sample_count_is_fail_closed():
    context = FakeHdrNativeContext()
    context.hdr_sample_count = 2
    renderer, render_data, _, _, _, _ = _make_hdr_renderer(context=context)
    with pytest.raises(O3DERendererError, match="sample_count must be 1"):
        _official_step(renderer, render_data, frame_value=7, pose=_default_pose())
    renderer.close()


def test_missing_display_mapper_input_is_fail_closed():
    context = FakeHdrNativeContext()
    context.include_display_mapper = False
    context.complete_after_ticks = 0
    cfg = O3DERendererCfg(readback_timeout_ticks=3)
    renderer, render_data, _, _, _, _ = _make_hdr_renderer(context=context, cfg=cfg)
    with pytest.raises(O3DERendererError, match="DisplayMapperPass.Input"):
        _official_step(renderer, render_data, frame_value=7, pose=_default_pose())
    renderer.close()


def test_rgb_hdr_max_vram_fail_closed_without_lowering_resolution():
    cfg = O3DERendererCfg(max_vram_mb=8)
    camera = _camera_cfg(width=96, height=96, data_types=["rgb_hdr"], renderer_cfg=cfg)
    renderer = O3DERenderer(cfg, sim=FakeSimulation(), context=FakeHdrNativeContext())
    renderer.prepare_stage(None, 1)
    renderer.set_vram_probe(lambda: 64.0)
    with pytest.raises(O3DERendererError, match="appendix A.18|max_vram_mb"):
        renderer.create_render_data(_spec(camera))
    assert camera.width == 96 and camera.height == 96
    assert cfg.offscreen_width is None and cfg.offscreen_height is None
    renderer.close()
