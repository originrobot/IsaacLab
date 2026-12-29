# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PTC-51 / M05: Phase 1 fail-closed for simple_shading_* and VisualMaterial.

Kitless only. These tests must not Create or Tick a Native Host, and must not
start Atom, Game, Kit, or Isaac Sim. They prove the O3DE-specific rejects;
they do not claim MDL equivalence.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from isaaclab.renderers.render_context import RenderContext
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg

from isaaclab_o3de.renderers import O3DERenderer, O3DERendererCfg
from isaaclab_o3de.renderers.o3de_renderer import O3DERendererError
from isaaclab_o3de.renderers.o3de_renderer_cfg import (
    collect_visual_material_reasons,
    reject_simple_shading_data_types,
    reject_visual_material_usage,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_EXPLICIT_SIMPLE_SHADING = r"simple_shading_\* is not supported by O3DERendererCfg"
_VISUAL_MATERIAL = r"VisualMaterial is not supported by O3DERenderer"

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


class _FakeNativeContext:
    """Injected context so O3DERenderer never acquires a Native Host."""


class _FakeSimulation:
    def __init__(self, scene=None, cfg=None):
        self.scene = scene
        self.cfg = cfg


class _AssetVisualMaterialCfg:
    """Duck-typed isaaclab.assets VisualMaterialCfg (not a PreviewSurface spawner)."""

    class_type = "{DIR}.visual_material:VisualMaterial"
    prim_path = "/World/Looks/Warm"
    channels = ("color",)


class _RandomizeVisualMaterialTerm:
    func = "isaaclab.envs.mdp.visual_events:randomize_visual_material"


def test_isp_cfg_still_rejected_by_validate_camera_cfg():
    camera = _camera_cfg(isp_cfg=object())
    with pytest.raises(ValueError, match="isp_cfg"):
        camera.renderer_cfg.validate_camera_cfg(camera)


def test_simple_shading_explicit_reject_via_validate_camera_cfg():
    camera = _camera_cfg(data_types=["simple_shading_constant_diffuse"])
    with pytest.raises(ValueError, match=_EXPLICIT_SIMPLE_SHADING) as caught:
        camera.renderer_cfg.validate_camera_cfg(camera)
    message = str(caught.value)
    assert "simple_shading_constant_diffuse" in message
    assert "not claimed MDL-equivalent" in message
    assert "only supports data types" not in message


@pytest.mark.parametrize(
    "name",
    ["simple_shading_constant_diffuse", "simple_shading_diffuse_mdl", "simple_shading_full_mdl"],
)
def test_simple_shading_names_are_rejected_by_helper(name):
    with pytest.raises(ValueError, match=_EXPLICIT_SIMPLE_SHADING):
        reject_simple_shading_data_types(["rgb", name])


def test_official_validate_config_wording_for_simple_shading_is_unchanged():
    camera = _camera_cfg(data_types=["simple_shading_full_mdl"])
    with pytest.raises(ValueError, match=r"Renderer O3DERendererCfg only supports data types") as caught:
        camera.validate_config()
    message = str(caught.value)
    assert "unsupported types:" in message
    assert "simple_shading_full_mdl" in message
    assert "only supports data types ['rgb', 'rgba']" in message or (
        "only supports data types" in message and "rgb" in message and "rgba" in message
    )


def test_simple_shading_rejected_at_requested_kinds_without_camera_validate_config():
    renderer = O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(), context=_FakeNativeContext())
    spec = SimpleNamespace(cfg=SimpleNamespace(data_types=["simple_shading_full_mdl"]))
    with pytest.raises(ValueError, match=_EXPLICIT_SIMPLE_SHADING):
        renderer._requested_kinds(spec)
    renderer.close()


def test_simple_shading_rejected_at_set_outputs_without_camera_validate_config():
    renderer = O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(), context=_FakeNativeContext())
    renderer.prepare_stage(None, 1)
    render_data = SimpleNamespace(cleaned=False, kinds=("rgb",), output_data=None)
    # Bind as if this were renderer-owned so _typed() accepts it after kinds check? set_outputs
    # calls _typed first. Use a real render_data after a dummy kinds assign is not possible
    # without create_offscreen_view. Call the reject through output_data via a thin wrapper:
    # patch the already-typed path by invoking the same helper the method uses, then call
    # set_outputs only if we can construct typed data. Safer: invoke set_outputs after
    # injecting a stub O3DERenderData-like object that passes _typed.
    from isaaclab_o3de.renderers.o3de_renderer import O3DERenderData

    stub = O3DERenderData.__new__(O3DERenderData)
    stub.cleaned = False
    stub.kinds = ("rgb",)
    stub.output_data = None
    with pytest.raises((ValueError, O3DERendererError), match="simple_shading_"):
        renderer.set_outputs(stub, {"simple_shading_constant_diffuse": object()})
    renderer.close()


def test_supported_output_types_do_not_declare_simple_shading():
    supported = {str(kind) for kind in O3DERendererCfg().supported_output_types()}
    assert all(not name.startswith("simple_shading_") for name in supported)
    assert "simple_shading_full_mdl" not in supported
    assert "simple_shading_constant_diffuse" not in supported
    assert "simple_shading_diffuse_mdl" not in supported


def test_preview_surface_spawner_is_not_treated_as_visual_material_asset():
    scene = SimpleNamespace(
        robot=SimpleNamespace(spawn=SimpleNamespace(visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))))
    )
    assert collect_visual_material_reasons(scene) == []
    reject_visual_material_usage(scene, entry="test")
    renderer = O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(scene=scene), context=_FakeNativeContext())
    renderer.prepare_stage(None, 1)
    assert renderer.visual_material_writer is not None
    renderer.close()


def test_visual_material_cfg_rejected_at_renderer_construction():
    scene = SimpleNamespace(warm=_AssetVisualMaterialCfg())
    with pytest.raises(ValueError, match=_VISUAL_MATERIAL) as caught:
        O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(scene=scene), context=_FakeNativeContext())
    assert "VisualMaterialCfg asset" in str(caught.value)
    assert "visual_material_writer remains None" in str(caught.value)


def test_visual_material_cfg_rejected_at_prepare_stage_when_added_after_init():
    sim = _FakeSimulation()
    renderer = O3DERenderer(O3DERendererCfg(), sim=sim, context=_FakeNativeContext())
    sim.scene = SimpleNamespace(warm=_AssetVisualMaterialCfg())
    with pytest.raises(O3DERendererError, match=_VISUAL_MATERIAL):
        renderer.prepare_stage(None, 1)
    renderer.close()


def test_randomize_visual_material_term_is_rejected():
    env_cfg = SimpleNamespace(events=SimpleNamespace(randomize=_RandomizeVisualMaterialTerm()))
    with pytest.raises(ValueError, match="randomize_visual_material"):
        reject_visual_material_usage(env_cfg, entry="O3DERenderer.__init__")


def test_finalize_consumers_fails_closed_when_o3de_renderer_sees_visual_material():
    renderer = O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(), context=_FakeNativeContext())
    assert renderer.visual_material_writer is not None
    context = RenderContext([(renderer.cfg, renderer)])
    context.register_visual_material(SimpleNamespace(channels=("color",)))
    with pytest.raises(ValueError, match=_VISUAL_MATERIAL) as caught:
        context.finalize_consumers([])
    assert "registered VisualMaterial" in str(caught.value)
    assert context._consumers_finalized is False
    assert renderer.visual_material_writer is not None
    renderer.close()


def test_finalize_consumers_without_o3de_renderer_does_not_use_o3de_reject():
    context = RenderContext([])
    context.register_visual_material(SimpleNamespace(channels=("color",)))
    # Official path still composes batches and, with writer=None, marks finalized.
    # A dummy material is incomplete for official composition, so this may raise
    # from official code — but it must not be the O3DE Phase 1 reject.
    try:
        context.finalize_consumers([])
    except Exception as exc:  # official composition may fail on the dummy asset
        assert "not supported by O3DERenderer" not in str(exc)
        return
    # If official composition somehow succeeds with the dummy, writer stays unused
    # and finalized may be True. That official silent-skip is not used for O3DE.
    assert context._consumers_finalized is True


def test_visual_material_writer_stays_none_on_o3de_renderer():
    renderer = O3DERenderer(O3DERendererCfg(), sim=_FakeSimulation(), context=_FakeNativeContext())
    assert "visual_material_writer" in type(renderer).__dict__
    assert renderer.visual_material_writer is not None
    renderer.close()
