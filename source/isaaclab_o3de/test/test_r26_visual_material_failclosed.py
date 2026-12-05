# Copyright (c) Contributors to the Open 3D Engine Project.
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""PTC-61 kitless: unsupported VisualMaterial channels fail closed on O3DE writer."""

from __future__ import annotations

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

    def set_mapped_material_properties(self, descriptor: str) -> None:
        self.sets.append(descriptor)

    def get_mapped_materials(self) -> str:
        return (
            '{"generation":1,"source":"native_mapped_materials","visuals":['
            '{"path":"/cartpole/cart/visuals/mesh_0","visual_index":0,"slots":['
            '{"slot":"mesh","baseColor.color":[0.91,0.12,0.07,1.0]}]}]}'
        )

    def tick_count(self) -> int:
        return self._tick


PATH_MAP = {
    "/cartpole/cart/visuals/Looks/material": (
        AtomMaterialTarget(path="/cartpole/cart/visuals/mesh_0", visual_index=0, slot="mesh"),
    )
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


def test_color_write_verifies_before_return_without_ticking() -> None:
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
    assert native.sets, "set_mapped_material_properties must be called"
    assert writer.last_timing is not None
    assert writer.last_timing["tick_count_before"] == 7
    assert writer.last_timing["tick_count_after_set"] == 7
    assert writer.last_timing["pre_tick_readback_verified"]["required_tick_for_property_visibility"] is False
    writer.close()


def test_color_write_fails_closed_when_pre_tick_readback_mismatches() -> None:
    class _BadNative(_FakeNative):
        def get_mapped_materials(self) -> str:
            return (
                '{"generation":1,"source":"native_mapped_materials","visuals":['
                '{"path":"/cartpole/cart/visuals/mesh_0","visual_index":0,"slots":['
                '{"slot":"mesh","baseColor.color":[0.1,0.2,0.3,1.0]}]}]}'
            )

    native = _BadNative()
    batch = VisualMaterialBatch(
        channel="color",
        material_paths=("/cartpole/cart/visuals/Looks/material",),
        shader_paths=("/cartpole/cart/visuals/Looks/material/Shader",),
        input_names=("diffuse_color_constant",),
        values=torch.tensor([[0.91, 0.12, 0.07]], dtype=torch.float32),
    )
    writer = O3DEVisualMaterialWriter((batch,), path_map=PATH_MAP, native_module=native)
    with pytest.raises(RuntimeError, match="before the next Tick/read_output"):
        writer()
