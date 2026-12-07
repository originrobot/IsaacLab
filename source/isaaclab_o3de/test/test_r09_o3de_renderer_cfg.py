# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R09 construction and CameraCfg.validate_config tests for O3DERendererCfg.

These tests stay on the configuration / validate path. They must not Create or Tick
a NativeHost, and must not start Atom, Game, Kit, or Isaac Sim.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import warp as wp

from isaaclab.renderers import RenderBufferKind
from isaaclab.sensors import CameraCfg
from isaaclab.sim import FisheyeCameraCfg, PinholeCameraCfg
from isaaclab.sim.spawners.sensors.sensors_cfg import OpenCvPinholeDistortionCfg
from isaaclab.utils import validate

from isaaclab_o3de.renderers import O3DERendererCfg, assert_resolved_o3de_renderer_cfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_CARTPOLE_SPAWN = PinholeCameraCfg(
    focal_length=24.0,
    focus_distance=400.0,
    horizontal_aperture=20.955,
    clipping_range=(0.1, 20.0),
)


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


def test_default_cfg_fields_and_supported_output_types():
    cfg = O3DERendererCfg()
    assert cfg.renderer_type == "o3de"
    assert O3DERendererCfg.launcher_type is None
    assert cfg.launcher_type is None
    assert cfg.frame_transport == "dx12_gpu_copy"
    assert cfg.experimental_nvidia_dx12_cuda is True
    assert cfg.headless is False
    assert cfg.async_rendering is False
    assert cfg.fail_closed is True
    assert cfg.cloning_contexts == ()
    assert "o3de_renderer:O3DERenderer" in str(cfg.class_type)
    supported = cfg.supported_output_types()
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
    assert supported[RenderBufferKind.RGB] == (3, wp.uint8) or (
        supported[RenderBufferKind.RGB].channels == 3 and supported[RenderBufferKind.RGB].dtype is wp.uint8
    )
    assert supported[RenderBufferKind.RGBA].channels == 4
    assert supported[RenderBufferKind.RGBA].dtype is wp.uint8
    assert supported[RenderBufferKind.DEPTH].channels == 1
    assert supported[RenderBufferKind.DEPTH].dtype is wp.float32
    assert supported[RenderBufferKind.DISTANCE_TO_IMAGE_PLANE].channels == 1
    assert supported[RenderBufferKind.DISTANCE_TO_IMAGE_PLANE].dtype is wp.float32
    assert supported[RenderBufferKind.RGB_HDR].channels == 3
    assert supported[RenderBufferKind.RGB_HDR].dtype is wp.float32
    assert RenderBufferKind.ALBEDO in supported
    assert supported[RenderBufferKind.ALBEDO].channels == 4
    assert supported[RenderBufferKind.ALBEDO].dtype is wp.uint8
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].channels == 1
    assert supported[RenderBufferKind.DISTANCE_TO_CAMERA].dtype is wp.float32
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].channels == 4
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].dtype is wp.uint8
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].channels == 4
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].dtype is wp.uint8
    assert RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST not in supported
    assert RenderBufferKind.NORMALS in supported
    assert supported[RenderBufferKind.NORMALS].channels == 3
    assert supported[RenderBufferKind.NORMALS].dtype is wp.float32
    assert RenderBufferKind.MOTION_VECTORS in supported
    assert supported[RenderBufferKind.MOTION_VECTORS].channels == 2
    assert supported[RenderBufferKind.MOTION_VECTORS].dtype is wp.float32


def test_cartpole_rgb_camera_validate_config_passes():
    camera = _camera_cfg()
    camera.validate_config()
    validate(camera)


@pytest.mark.parametrize(
    "data_types",
    [
        ["depth"],
        ["distance_to_image_plane"],
        ["rgb", "depth"],
        ["depth", "distance_to_image_plane"],
    ],
)
def test_depth_aliases_validate_config_passes(data_types):
    camera = _camera_cfg(data_types=list(data_types))
    camera.validate_config()
    validate(camera)
    assert camera.data_types == list(data_types)


@pytest.mark.parametrize(
    ("data_types", "unsupported"),
    [
        (["instance_id_segmentation_fast"], ["instance_id_segmentation_fast"]),
        (["simple_shading_full_mdl"], ["simple_shading_full_mdl"]),
    ],
)
def test_unsupported_data_types_match_official_validate_config_wording(data_types, unsupported):
    camera = _camera_cfg(data_types=list(data_types))
    # Official CameraCfg.validate_config lives at camera_cfg.py:263 on this HEAD (errata C3).
    with pytest.raises(ValueError, match=r"Renderer O3DERendererCfg only supports data types") as caught:
        camera.validate_config()
    message = str(caught.value)
    assert "only supports data types ['rgb', 'rgba']" in message or (
        "only supports data types" in message and "rgb" in message and "rgba" in message
    )
    assert "unsupported types:" in message
    for kind in unsupported:
        assert kind in message
    assert camera.data_types == list(data_types)


def test_presets_albedo_does_not_silently_become_rgb():
    camera = _camera_cfg(data_types=["albedo"])
    camera.validate_config()
    assert camera.data_types == ["albedo"]
    assert RenderBufferKind.ALBEDO in O3DERendererCfg().supported_output_types()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"headless": True}, r"headless=True remains fail-closed"),
        ({"async_rendering": True}, r"async_rendering=True is not supported"),
        ({"fail_closed": False}, r"fail_closed must remain True"),
        ({"frame_transport": "zero_copy"}, r"frame_transport must be 'dx12_gpu_copy' or 'cpu_readback'"),
        ({"readback_timeout_ticks": 0}, r"readback_timeout_ticks must be a positive integer"),
        ({"readback_timeout_ticks": -1}, r"readback_timeout_ticks must be a positive integer"),
        ({"semantic_filter": "class:*"}, r"semantic_filter"),
        ({"semantic_segmentation_mapping": {"class:cube": (1, 2, 3, 4)}}, r"semantic_segmentation_mapping"),
        ({"colorize_instance_id_segmentation": False}, r"colorize_instance_id_segmentation"),
        ({"cloning_contexts": ("isaaclab_newton.cloner:NewtonReplicateContext",)}, r"cloning_contexts"),
    ],
)
def test_cfg_construction_fail_closed(kwargs, match):
    with pytest.raises(ValueError, match=match):
        O3DERendererCfg(**kwargs)


def test_fisheye_spawn_fail_closed():
    camera = _camera_cfg(spawn=FisheyeCameraCfg())
    with pytest.raises(ValueError, match="FisheyeCameraCfg"):
        camera.validate_config()


def test_nonzero_distortion_fail_closed():
    camera = _camera_cfg(spawn=PinholeCameraCfg(distortion=OpenCvPinholeDistortionCfg(k1=0.1)))
    with pytest.raises(ValueError, match="distortion"):
        camera.validate_config()


def test_nonzero_aperture_offset_fail_closed():
    camera = _camera_cfg(spawn=PinholeCameraCfg(horizontal_aperture_offset=0.01))
    with pytest.raises(ValueError, match="horizontal_aperture_offset"):
        camera.validate_config()


def test_nonzero_f_stop_fail_closed():
    camera = _camera_cfg(spawn=PinholeCameraCfg(f_stop=2.8))
    with pytest.raises(ValueError, match="f_stop"):
        camera.validate_config()


def test_isp_cfg_fail_closed():
    camera = _camera_cfg(isp_cfg=object())
    with pytest.raises(ValueError, match="isp_cfg"):
        camera.validate_config()


def test_nonempty_render_settings_fail_closed():
    camera = _camera_cfg(render_settings={"omni:rtx:quality": ("Int", 0)})
    with pytest.raises(ValueError, match="render_settings"):
        camera.validate_config()


def test_unresolved_multi_backend_renderer_cfg_fail_closed():
    camera = _camera_cfg(renderer_cfg=MultiBackendRendererCfg())
    with pytest.raises(ValueError, match="unresolved MultiBackendRendererCfg"):
        assert_resolved_o3de_renderer_cfg(camera.renderer_cfg)
    with pytest.raises(AttributeError, match="supported_output_types"):
        camera.validate_config()


def test_deprecated_camera_semantic_filter_is_forwarded_then_rejected():
    camera = _camera_cfg(semantic_filter="class:*")
    assert camera.semantic_filter == "*:*"
    assert camera.renderer_cfg.semantic_filter == "class:*"
    with pytest.raises(ValueError, match="semantic_filter"):
        camera.validate_config()


def test_new_modules_do_not_import_isaacsim():
    roots = [
        Path(__file__).resolve().parents[1] / "isaaclab_o3de" / "renderers",
        Path(__file__).resolve().parents[1] / "isaaclab_o3de" / "__init__.py",
    ]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        else:
            files.extend(p for p in root.rglob("*.py") if p.name != "*.pyc")
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.split(".")[0] == "isaacsim", path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.split(".")[0] == "isaacsim", path

def test_segmentation_kinds_validate_and_colorize_off_is_int32():
    camera = _camera_cfg(data_types=["semantic_segmentation", "instance_segmentation"])
    camera.validate_config()
    validate(camera)
    assert camera.data_types == ["semantic_segmentation", "instance_segmentation"]
    off = O3DERendererCfg(colorize_semantic_segmentation=False, colorize_instance_segmentation=False)
    supported = off.supported_output_types()
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].channels == 1
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].dtype is wp.int32
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].channels == 1
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].dtype is wp.int32
    assert RenderBufferKind.DISTANCE_TO_CAMERA in supported
    assert RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST not in supported

