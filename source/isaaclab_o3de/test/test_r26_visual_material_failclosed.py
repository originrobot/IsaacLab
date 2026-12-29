# Copyright (c) Contributors to the Open 3D Engine Project.
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""PTC-65 kitless: unsupported channels fail; textured color / roughness / metallic allowed."""

from __future__ import annotations

import json

import pytest
import torch

from isaaclab.renderers.base_renderer import VisualMaterialBatch
from isaaclab_o3de.renderers.visual_material_writer import (
    EXPLICITLY_UNSUPPORTED_CHANNELS,
    AtomMaterialTarget,
    O3DEVisualMaterialWriter,
    SUPPORTED_CHANNELS,
)


class _FakeNative:
    def __init__(self) -> None:
        self.sets: list[str] = []
        self._tick = 7
        self._color = [0.91, 0.12, 0.07, 1.0]
        self._roughness = 0.42
        self._rough_lower = 0.0
        self._rough_upper = 1.0
        self._rough_use_texture = False
        self._rough_tex_map = None
        self._metallic = 0.33
        self._metal_use_texture = False
        self._metal_tex_map = None
        self._use_texture = False

    def set_mapped_material_properties(self, descriptor: str) -> None:
        self.sets.append(descriptor)
        payload = json.loads(descriptor)
        for w in payload.get("writes", []):
            if "base_color" in w:
                c = w["base_color"]
                self._color = [float(c[0]), float(c[1]), float(c[2]), 1.0]
            if "roughness" in w:
                val = float(w["roughness"])
                # Emulate PTC-68 NativeHost: textured → bounds; else factor
                if self._rough_use_texture and self._rough_tex_map:
                    self._rough_lower = 0.0
                    self._rough_upper = val
                else:
                    self._roughness = val
            if "metallic" in w:
                if self._metal_use_texture and self._metal_tex_map:
                    raise RuntimeError(
                        "SetMappedMaterialProperties: metallic texture is bound "
                        "(metallic.useTexture=true and metallic.textureMap valid); "
                        "runtime metallic write fail-closed"
                    )
                self._metallic = float(w["metallic"])
            # emulate Native textured keep-useTexture=true when path is theGrid visual
            if w.get("path") == "/World/GroundPlane/Environment/Geometry":
                self._use_texture = True

    def get_mapped_materials(self) -> str:
        return json.dumps(
            {
                "generation": 1,
                "source": "native_mapped_materials",
                "visuals": [
                    {
                        "path": "/cartpole/cart/visuals/mesh_0",
                        "visual_index": 0,
                        "slots": [
                            {
                                "slot": "mesh",
                                "baseColor.color": self._color,
                                "baseColor.useTexture": False,
                                "roughness.factor": self._roughness,
                                "roughness.lowerBound": self._rough_lower,
                                "roughness.upperBound": self._rough_upper,
                                "roughness.useTexture": self._rough_use_texture,
                                "roughness.textureMap": self._rough_tex_map,
                                "metallic.factor": self._metallic,
                                "metallic.useTexture": self._metal_use_texture,
                                "metallic.textureMap": self._metal_tex_map,
                            }
                        ],
                    },
                    {
                        "path": "/World/GroundPlane/Environment/Geometry",
                        "visual_index": 0,
                        "slots": [
                            {
                                "slot": "mesh",
                                "baseColor.color": self._color,
                                "baseColor.useTexture": self._use_texture,
                                "roughness.factor": self._roughness,
                                "roughness.lowerBound": self._rough_lower,
                                "roughness.upperBound": self._rough_upper,
                                "roughness.useTexture": True if self._use_texture else self._rough_use_texture,
                                "roughness.textureMap": (
                                    {"asset_id": "{AA}:1", "path": "assets/dummy_roughness.png.streamingimage"}
                                    if self._use_texture or self._rough_tex_map
                                    else self._rough_tex_map
                                ),
                                "metallic.factor": self._metallic,
                                "metallic.useTexture": self._metal_use_texture,
                                "metallic.textureMap": self._metal_tex_map,
                            }
                        ],
                    },
                ],
            }
        )

    def tick_count(self) -> int:
        return self._tick


PATH_MAP = {
    "/cartpole/cart/visuals/Looks/material": (
        AtomMaterialTarget(path="/cartpole/cart/visuals/mesh_0", visual_index=0, slot="mesh"),
    ),
    "/World/GroundPlane/Looks/theGrid": (
        AtomMaterialTarget(path="/World/GroundPlane/Environment/Geometry", visual_index=0, slot="mesh"),
    ),
}


@pytest.mark.parametrize("channel", sorted(EXPLICITLY_UNSUPPORTED_CHANNELS))
def test_unsupported_channel_fails_at_writer_init(channel: str) -> None:
    assert channel not in SUPPORTED_CHANNELS
    values = torch.zeros(1, 3) if channel.endswith("color") or channel in {"uv_scale", "uv_offset"} else torch.zeros(1)
    if channel in {"uv_scale", "uv_offset"}:
        values = torch.zeros(1, 2)
    batch = VisualMaterialBatch(
        channel=channel,
        material_paths=("/cartpole/cart/visuals/Looks/material",),
        shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
        input_names=(channel,),
        values=values,
    )
    with pytest.raises(ValueError, match="does not support channel"):
        O3DEVisualMaterialWriter((batch,), path_map=PATH_MAP, native_module=_FakeNative())


def test_untextured_color_write_verifies_without_ticking() -> None:
    native = _FakeNative()
    batch = VisualMaterialBatch(
        channel="color",
        material_paths=("/cartpole/cart/visuals/Looks/material",),
        shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
        input_names=("diffuse_color_constant",),
        values=torch.tensor([[0.91, 0.12, 0.07]], dtype=torch.float32),
    )
    writer = O3DEVisualMaterialWriter((batch,), path_map=PATH_MAP, native_module=native)
    writer()
    assert native.sets
    assert writer.last_timing["tick_count_before"] == 7
    assert writer.last_timing["pre_tick_readback_verified"]["required_tick_for_property_visibility"] is False
    writer.close()


def test_textured_color_keeps_use_texture_true() -> None:
    native = _FakeNative()
    batch = VisualMaterialBatch(
        channel="color",
        material_paths=("/World/GroundPlane/Looks/theGrid",),
        shader_paths=("/World/GroundPlane/Looks/theGrid/Shader",),
        input_names=("diffuse_tint",),
        values=torch.tensor([[0.8, 0.1, 0.05]], dtype=torch.float32),
    )
    writer = O3DEVisualMaterialWriter(
        (batch,),
        path_map=PATH_MAP,
        native_module=native,
        textured_material_paths={"/World/GroundPlane/Looks/theGrid"},
    )
    writer()
    assert native._use_texture is True
    checked = writer.last_timing["pre_tick_readback_verified"]["checked"]
    assert any(c.get("baseColor.useTexture") is True for c in checked)
    writer.close()


def test_roughness_and_metallic_write_and_verify() -> None:
    native = _FakeNative()
    batches = (
        VisualMaterialBatch(
            channel="roughness",
            material_paths=("/cartpole/cart/visuals/Looks/material",),
            shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
            input_names=("reflection_roughness_constant",),
            values=torch.tensor([0.42], dtype=torch.float32),
        ),
        VisualMaterialBatch(
            channel="metallic",
            material_paths=("/cartpole/cart/visuals/Looks/material",),
            shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
            input_names=("metallic_constant",),
            values=torch.tensor([0.33], dtype=torch.float32),
        ),
    )
    writer = O3DEVisualMaterialWriter(batches, path_map=PATH_MAP, native_module=native)
    writer()
    payload = json.loads(native.sets[-1])
    assert "roughness" in payload["writes"][0]
    assert "metallic" in payload["writes"][0]
    writer.close()


def test_textured_roughness_uses_bounds_and_keeps_use_texture() -> None:
    native = _FakeNative()
    native._rough_use_texture = True
    native._rough_tex_map = {"asset_id": "{BB}:2", "path": "assets/r.png.streamingimage"}
    native._use_texture = True
    batch = VisualMaterialBatch(
        channel="roughness",
        material_paths=("/World/GroundPlane/Looks/theGrid",),
        shader_paths=("/World/GroundPlane/Looks/theGrid/Shader",),
        input_names=("reflection_roughness_constant",),
        values=torch.tensor([0.55], dtype=torch.float32),
    )
    writer = O3DEVisualMaterialWriter(
        (batch,),
        path_map=PATH_MAP,
        native_module=native,
        textured_material_paths={"/World/GroundPlane/Looks/theGrid"},
    )
    writer()
    checked = writer.last_timing["pre_tick_readback_verified"]["checked"]
    assert any(abs(float(c.get("roughness.upperBound", -1)) - 0.55) < 1e-6 for c in checked)
    assert any(c.get("roughness.useTexture") is True for c in checked)
    writer.close()


def test_metallic_textured_fail_closed() -> None:
    native = _FakeNative()
    native._metal_use_texture = True
    native._metal_tex_map = {"asset_id": "{CC}:3", "path": "assets/m.png.streamingimage"}
    batch = VisualMaterialBatch(
        channel="metallic",
        material_paths=("/cartpole/cart/visuals/Looks/material",),
        shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
        input_names=("metallic_constant",),
        values=torch.tensor([0.7], dtype=torch.float32),
    )
    writer = O3DEVisualMaterialWriter((batch,), path_map=PATH_MAP, native_module=native)
    with pytest.raises(RuntimeError, match="metallic texture is bound"):
        writer()
    writer.close()
