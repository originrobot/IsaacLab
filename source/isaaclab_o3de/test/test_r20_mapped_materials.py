# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless Material Phase 1 A–C contracts. No Host, no rebuilt pyd required.

Cartpole mappings do not author roughness/metallic. Payloads must omit those
keys. If a later Host read-back (step D, not this file) sees asset defaults,
StandardPBR type defaults of roughness.factor=1.0 and metallic.factor=0.0 are
allowed and must be recorded; they must not be rewritten to 0.5.

These tests do not claim RTX pixel equivalence, N02 closure, or Phase 2 close.

Step G adds hash / load_mapped_scene coverage for a legacy descriptor
without materials versus one with materials. Still kitless: no Host.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider
from isaaclab_o3de.bridge.state_publisher import build_visual_payload
from isaaclab_o3de.native.provider import NativeSceneBinding, _visual
from isaaclab_o3de.native_context import (
    ContextState,
    NativeContextFailedError,
    O3DENativeContext,
)
from isaaclab_o3de.scene_import.native_material_payload import (
    CARTPOLE_MAPPING,
    load_robot_mapping,
    material_map,
    materials_for_native_visual,
    materials_payload_for_visual,
    mesh_asset_map,
    validate_native_materials,
)

pytestmark = pytest.mark.kitless

PRODUCT = "assets/usdrouteb/cartpole/meshes/b28e0f703779917b.glb.azmodel"
LINK_ORDER = ("cart", "pole", "slider")


def _cartpole_mapping():
    if not CARTPOLE_MAPPING.is_file():
        pytest.skip(f"cartpole mapping is not at {CARTPOLE_MAPPING}")
    return load_robot_mapping(CARTPOLE_MAPPING)


def _link_visuals(mapping):
    robot = mapping.robots[0]
    by_link = {link.link: link for link in robot.links}
    missing = [name for name in LINK_ORDER if name not in by_link]
    if missing:
        raise AssertionError(f"cartpole mapping missing links {missing}")
    return [(name, by_link[name].visuals[0]) for name in LINK_ORDER]


def _payload_for(mapping, visual):
    return build_visual_payload(
        visual, mesh_asset_map(mapping), material_map(mapping), legacy_axis=False
    )


class _PublishedCpuBackend(SceneDataBackend):
    def __init__(self, paths):
        self.paths = list(paths)
        identity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.publication = SceneDataFormat.Transform()
        self.publication.transforms = wp.array(
            [identity for _ in paths], dtype=wp.transformf, device="cpu"
        )
        self.transforms_timestamp = 1

    @property
    def transforms(self):
        return self.publication

    @property
    def transform_count(self):
        return len(self.paths)

    @property
    def transform_paths(self):
        return list(self.paths)


def test_cartpole_payload_colors_come_from_effective_base_color_and_build_visual_payload():
    mapping = _cartpole_mapping()
    materials = material_map(mapping)
    rows = _link_visuals(mapping)
    colors = {}
    for name, visual in rows:
        payload = _payload_for(mapping, visual)
        mats = payload["materials"]
        assert len(mats) == 1
        assert mats[0]["slot"] == "mesh"
        assert "roughness" not in mats[0]
        assert "metallic" not in mats[0]
        expected = [min(1.0, component) for component in materials[visual.material].effective_base_color]
        assert mats[0]["base_color"] == expected
        colors[name] = tuple(mats[0]["base_color"])
    assert len(set(colors.values())) == 3
    # Qualitative order from the mapping (not a pixel measurement).
    assert colors["slider"][0] > colors["cart"][0] > colors["pole"][0]


def test_materials_for_native_visual_is_payload_materials_and_has_no_second_algorithm():
    mapping = _cartpole_mapping()
    assets = mesh_asset_map(mapping)
    materials = material_map(mapping)
    source = inspect.getsource(materials_for_native_visual)
    assert "build_visual_payload" in source
    assert "legacy_axis=False" in source
    assert "effective_base_color" not in source  # must not reimplement tint/clamp
    for _name, visual in _link_visuals(mapping):
        payload = build_visual_payload(visual, assets, materials, legacy_axis=False)
        got = materials_for_native_visual(visual, assets, materials)
        assert got == payload["materials"]
        # A second independent call still equals the payload list (same algorithm, not a cache).
        assert materials_payload_for_visual(mapping, visual) == payload["materials"]


def test_visual_and_descriptor_accept_legal_materials_and_reject_illegal():
    legal = {
        "product": PRODUCT,
        "position": [0.0, 0.0, 0.0],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "materials": [{"slot": "mesh", "base_color": [0.1, 0.2, 0.3]}],
    }
    cleaned = _visual(legal)
    assert cleaned["materials"] == [{"slot": "mesh", "base_color": [0.1, 0.2, 0.3]}]

    omitted = _visual({"product": PRODUCT, "scale": [1.0, 1.0, 1.0], "quaternion": [0.0, 0.0, 0.0, 1.0]})
    assert "materials" not in omitted

    empty = dict(legal)
    empty["materials"] = []
    assert _visual(empty)["materials"] == []

    with pytest.raises(ValueError, match="only slot, base_color, roughness, metallic"):
        _visual({**legal, "materials": [{"slot": "mesh", "emissive": [1, 1, 1]}]})
    with pytest.raises(ValueError, match="only slot, base_color, roughness, metallic"):
        _visual({**legal, "materials": [{"slot": "mesh", "texture": "x.png"}]})
    accepted = _visual(
        {
            **legal,
            "materials": [
                {
                    "slot": "mesh",
                    "base_color": [0.1, 0.2, 0.3],
                    "base_color_texture": "assets/usdrouteb/example.png",
                    "roughness_texture": "assets/usdrouteb/rough.png",
                }
            ],
        }
    )
    assert accepted["materials"][0]["base_color_texture"] == "assets/usdrouteb/example.png"
    assert accepted["materials"][0]["roughness_texture"] == "assets/usdrouteb/rough.png"
    assert accepted["materials"][0]["base_color"] == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="non-empty slot"):
        _visual({**legal, "materials": [{"base_color": [0.1, 0.2, 0.3]}]})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _visual({**legal, "materials": [{"slot": "mesh", "base_color": [0.1, 0.2, 1.5]}]})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        _visual({**legal, "materials": [{"slot": "mesh", "roughness": -0.1}]})
    with pytest.raises(ValueError, match="finite"):
        _visual({**legal, "materials": [{"slot": "mesh", "metallic": float("nan")}]})
    with pytest.raises(ValueError, match="visual must contain only"):
        _visual({**legal, "unknown": 1})


def test_scene_descriptor_carries_cartpole_materials_without_roughness_or_metallic():
    mapping = _cartpole_mapping()
    paths = [f"/World/envs/env_0/{name}" for name in LINK_ORDER]
    objects = []
    products = []
    colors = []
    for path, (name, visual) in zip(paths, _link_visuals(mapping), strict=True):
        asset = mesh_asset_map(mapping)[visual.mesh_asset_id]
        materials = materials_payload_for_visual(mapping, visual)
        products.append(asset.o3de_product)
        colors.append(tuple(materials[0]["base_color"]))
        objects.append(
            {
                "path": path,
                "visuals": [
                    {
                        "product": asset.o3de_product,
                        "quaternion": [0.0, 0.0, 0.0, 1.0],
                        "materials": materials,
                    }
                ],
            }
        )
    assert len(set(products)) == 1
    assert products[0] == PRODUCT
    assert len(set(colors)) == 3
    binding = NativeSceneBinding(SceneDataProvider(_PublishedCpuBackend(paths)), objects)
    parsed = json.loads(binding.scene_descriptor)
    visuals = [obj["visuals"][0] for obj in parsed["objects"]]
    assert [tuple(v["materials"][0]["base_color"]) for v in visuals] == colors
    for visual in visuals:
        assert visual["product"] == PRODUCT
        assert visual["materials"][0]["slot"] == "mesh"
        assert "roughness" not in visual["materials"][0]
        assert "metallic" not in visual["materials"][0]


def test_color_declared_but_empty_materials_is_fail_closed():
    mapping = _cartpole_mapping()
    _name, visual = _link_visuals(mapping)[0]
    with pytest.raises(ValueError, match="declared a color but produced empty materials"):
        from isaaclab_o3de.scene_import.native_material_payload import require_materials_if_color_declared

        require_materials_if_color_declared(visual, material_map(mapping), [])


def test_validate_native_materials_matches_onlymembers_and_unit_range():
    assert validate_native_materials([]) == []
    assert validate_native_materials([{"slot": "mesh", "roughness": 0.0, "metallic": 1.0}]) == [
        {"slot": "mesh", "roughness": 0.0, "metallic": 1.0}
    ]
    with pytest.raises(ValueError, match="duplicate materials slot"):
        validate_native_materials([{"slot": "mesh"}, {"slot": "mesh", "base_color": [0, 0, 0]}])


def test_parse_native_scene_source_allows_optional_materials_and_does_not_call_try_apply():
    """C++ parse is written but not compiled this step; guard the source contract."""
    candidates = []
    try:
        from isaaclab_o3de.native import DEFAULT_ENGINE

        candidates.append(Path(DEFAULT_ENGINE) / "Gems/IsaacLabBridge/Code/Source/Host/NativeHost.cpp")
    except Exception:
        pass
    candidates.append(
        Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.cpp")
    )
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        pytest.skip("NativeHost.cpp not available for the source contract")
    source = path.read_text(encoding="utf-8")
    if "bool ParseNativeScene(" not in source or "bool NativeHost::LoadMappedScene" not in source:
        raise AssertionError("ParseNativeScene / LoadMappedScene markers missing from NativeHost.cpp")
    # Helpers (ParseMaterialOverrides) are defined just above ParseNativeScene.
    start = source.find("bool ReadUnitScalar")
    if start < 0:
        start = source.find("bool ParseMaterialOverrides")
    region = source[start:source.find("bool NativeHost::LoadMappedScene")]
    parse = source.split("bool ParseNativeScene(", 1)[1].split("bool NativeHost::LoadMappedScene", 1)[0]
    assert "ParseMaterialOverrides" in parse
    assert '"product", "position", "quaternion", "scale", "materials"' in parse or (
        '{"product", "position", "quaternion", "scale", "materials"}' in parse
    )
    assert '"slot", "base_color", "roughness", "metallic", "base_color_texture", "roughness_texture", "uv_scale"' in region
    assert "TryApplyMaterials" not in region
    assert "MaterialOverrideSpec" in region
    # Application / read-back belong to step D / PTC-50 and must not sneak into this parse-only change.
    assert "GetMappedMaterials" not in region
    assert "SetPropertyValue" not in region


def test_legacy_descriptor_without_materials_still_binds():
    path = "/World/envs/env_0/Cube"
    binding = NativeSceneBinding(
        SceneDataProvider(_PublishedCpuBackend([path])),
        [{"path": path, "visuals": [{"product": PRODUCT, "quaternion": [0.0, 0.0, 0.0, 1.0]}]}],
    )
    visual = json.loads(binding.scene_descriptor)["objects"][0]["visuals"][0]
    assert "materials" not in visual
    assert visual["product"] == PRODUCT


def _cartpole_legacy_and_materials_descriptors() -> tuple[str, str]:
    """Same cartpole objects: one visual list omits materials, the other includes them."""
    mapping = _cartpole_mapping()
    paths = [f"/World/envs/env_0/{name}" for name in LINK_ORDER]
    legacy_objects = []
    material_objects = []
    for path, (_name, visual) in zip(paths, _link_visuals(mapping), strict=True):
        asset = mesh_asset_map(mapping)[visual.mesh_asset_id]
        materials = materials_payload_for_visual(mapping, visual)
        base = {
            "product": asset.o3de_product,
            "quaternion": [0.0, 0.0, 0.0, 1.0],
        }
        legacy_objects.append({"path": path, "visuals": [dict(base)]})
        material_objects.append({"path": path, "visuals": [{**base, "materials": materials}]})
    legacy = NativeSceneBinding(SceneDataProvider(_PublishedCpuBackend(paths)), legacy_objects).scene_descriptor
    with_materials = NativeSceneBinding(
        SceneDataProvider(_PublishedCpuBackend(paths)), material_objects
    ).scene_descriptor
    return legacy, with_materials


def _mock_open_context() -> O3DENativeContext:
    class _Module:
        def __init__(self) -> None:
            self.loads = 0
            self.generation = 0

        def load_mapped_scene(self, text: str) -> int:
            self.loads += 1
            self.generation += 1
            return self.generation

        def scene_ready(self) -> bool:
            return True

        def scene_generation(self) -> int:
            return self.generation

        def is_open(self) -> bool:
            return True

    ctx = O3DENativeContext()
    ctx._state = ContextState.OPEN_IDLE
    ctx._native = _Module()
    return ctx


def test_legacy_descriptor_hash_differs_from_materials_descriptor():
    """Old JSON still parses; adding materials changes the scene-descriptor hash."""
    legacy, with_materials = _cartpole_legacy_and_materials_descriptors()
    legacy_visual = json.loads(legacy)["objects"][0]["visuals"][0]
    material_visual = json.loads(with_materials)["objects"][0]["visuals"][0]
    assert "materials" not in legacy_visual
    assert material_visual["materials"]
    assert material_visual["product"] == legacy_visual["product"]
    legacy_hash = O3DENativeContext.hash_scene_descriptor(legacy, kind="mapped")
    materials_hash = O3DENativeContext.hash_scene_descriptor(with_materials, kind="mapped")
    assert legacy_hash != materials_hash


def test_load_mapped_scene_fail_closed_when_legacy_then_materials():
    """Same process: load a no-materials descriptor, then one with materials, must refuse."""
    legacy, with_materials = _cartpole_legacy_and_materials_descriptors()
    ctx = _mock_open_context()
    first = ctx.load_mapped_scene(legacy)
    assert first == 1
    assert ctx.native_load_count == 1
    assert ctx.load_mapped_scene(legacy) == 1
    assert ctx.native_load_count == 1
    with pytest.raises(NativeContextFailedError, match="scene descriptor mismatch"):
        ctx.load_mapped_scene(with_materials)
    assert ctx.native_load_count == 1
    assert ctx.is_failed()
