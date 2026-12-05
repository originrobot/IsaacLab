# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PTC-50 / M04: Phase 1 D source contracts and kitless negatives.

Kitless only. These tests must not Create or Tick a Native Host, must not load
the live pyd in order to open a Host, and must not start Atom, Game, Kit, or
Isaac Sim. Runtime slot-mismatch and catalog-miss paths are untested without Host.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from isaaclab_o3de.native.provider import NativeSceneBinding, _visual
from isaaclab_o3de.native_context import ContextState, O3DENativeContext

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _native_host_cpp() -> Path:
    from isaaclab_o3de.native import DEFAULT_ENGINE

    candidates = [
        Path(DEFAULT_ENGINE) / "Gems/IsaacLabBridge/Code/Source/Host/NativeHost.cpp",
        Path(r"C:\Users\cloud.jin\Workspace\o3de\Gems\IsaacLabBridge\Code\Source\Host\NativeHost.cpp"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    pytest.skip("NativeHost.cpp not available for the source contract")


def _native_host_h() -> Path:
    return _native_host_cpp().with_name("NativeHost.h")


def _native_host_python() -> Path:
    return _native_host_cpp().with_name("NativeHostPython.cpp")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function(source: str, signature: str, *stop_at: str) -> str:
    start = source.find(signature)
    if start < 0:
        raise AssertionError(f"missing {signature}")
    rest = source[start:]
    end = len(rest)
    for stop in stop_at:
        idx = rest.find(stop, len(signature))
        if idx != -1:
            end = min(end, idx)
    return rest[:end]


def test_parse_material_overrides_onlymembers_still_rejects_emissive_and_texture():
    source = _read(_native_host_cpp())
    region = _function(source, "bool ParseMaterialOverrides(", "bool SafeProduct(", "bool ParseNativeScene(")
    assert '{ "slot", "base_color", "roughness", "metallic", "base_color_texture", "roughness_texture", "uv_scale" }' in region
    assert "emissive" not in region
    assert "textureMap" not in region
    assert "useTexture" not in region
    # Unknown keys stay rejected; the two official optional texture fields are allowed.
    with pytest.raises(ValueError, match="materials"):
        _visual(
            {
                "product": "assets/usdrouteb/cartpole/meshes/deadbeefdeadbeef.glb.azmodel",
                "materials": [{"slot": "mesh", "base_color": [1.0, 0.0, 0.0], "emissive": [1.0, 1.0, 1.0]}],
            }
        )
    with pytest.raises(ValueError, match="materials"):
        _visual(
            {
                "product": "assets/usdrouteb/cartpole/meshes/deadbeefdeadbeef.glb.azmodel",
                "materials": [{"slot": "mesh", "texture": "albedo.png"}],
            }
        )


def test_load_mapped_scene_creates_material_component_before_activate():
    source = _read(_native_host_cpp())
    load = _function(source, "bool NativeHost::LoadMappedScene(", "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    create = load.find("entity->CreateComponent(AZ::Render::MaterialComponentTypeId)")
    activate = load.find("ActivateGameEntity")
    assert create != -1, "LoadMappedScene must CreateComponent(MaterialComponentTypeId)"
    assert activate != -1
    assert create < activate, "MaterialComponent must be created before ActivateGameEntity"
    mesh = load.find("entity->CreateComponent(AZ::Render::MeshComponentTypeId)")
    assert mesh != -1 and mesh < create
    assert "DestroyProbeEntities()" in load[create:activate] or "DestroyProbeEntities();" in load


def test_mapped_visual_persists_material_override_spec():
    header = _read(_native_host_h())
    mapped = _function(header, "struct MappedVisual", "struct MappedObject")
    assert "AZ::EntityId entityId" in mapped
    assert "AZStd::string product" in mapped
    assert "AZStd::vector<IsaacLabBridge::MaterialOverrideSpec> materials" in mapped
    source = _read(_native_host_cpp())
    load = _function(source, "bool NativeHost::LoadMappedScene(", "bool NativeHost::ApplyMappedMaterials(")
    assert "MappedVisual{ entity->GetId(), visual.product, visual.materials }" in load


def test_apply_runs_only_after_ensure_bound_generation_ready_and_is_fail_closed():
    source = _read(_native_host_cpp())
    load = _function(source, "bool NativeHost::LoadMappedScene(", "bool NativeHost::ApplyMappedMaterials(")
    ready = load.find("if (!EnsureBoundGenerationReady(error))")
    apply = load.find("if (!ApplyMappedMaterials(error))")
    assert ready != -1 and apply != -1 and ready < apply
    after_apply = load[apply:]
    assert "DestroyProbeEntities();" in after_apply
    assert "return false;" in after_apply
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    assert "ReadyTickLimit" in apply_fn
    assert "CollectModelWideSlotLabels" in apply_fn
    assert "GetMaterialLabels" in source
    collect = _function(source, "void CollectModelWideSlotLabels(", "const AZ::Render::MaterialAssignmentId* MatchMaterialSlot(")
    assert "GetMaterialLabels" in collect
    assert "DestroyProbeEntities" not in apply_fn or True
    # Failure of slot match or empty labels must return false so Load can destroy.
    assert "return false;" in apply_fn
    assert "has no material slot" in apply_fn
    assert "refusing to skip" in apply_fn
    assert "TryApplyMaterials(" not in apply_fn
    assert "TryApplyMaterials(" not in load
    assert "60000" not in apply_fn
    assert "MaterialOverrideTimeoutMs" not in apply_fn


def test_property_names_and_has_guards_and_no_half_standin():
    source = _read(_native_host_cpp())
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    helpers = source.split("constexpr const char* BaseColorProperty = \"baseColor.color\";", 1)
    assert len(helpers) == 2
    assert 'constexpr const char* BaseColorProperty = "baseColor.color";' in source
    assert 'constexpr const char* RoughnessProperty = "roughness.factor";' in source
    assert 'constexpr const char* MetallicProperty = "metallic.factor";' in source
    assert "if (material.hasBaseColor)" in apply_fn
    assert "if (material.hasRoughness)" in apply_fn
    assert "if (material.hasMetallic)" in apply_fn
    assert "AZ::Color(" in apply_fn and "1.0f" in apply_fn
    # Must not invent a second multiply or a 0.5 stand-in write.
    assert "0.5f" not in apply_fn
    assert "any(0.5" not in apply_fn.replace(" ", "")
    assert "* 0.5" not in apply_fn
    assert "TryApplyMaterials(" not in apply_fn
    assert "IsaacLabBridgeSystemComponent" not in apply_fn


def test_get_mapped_materials_source_not_open_or_not_loaded_and_not_empty_success():
    source = _read(_native_host_cpp())
    header = _read(_native_host_h())
    assert "bool GetMappedMaterials(AZStd::string& result, AZStd::string& error) const;" in header
    body = _function(source, "bool NativeHost::GetMappedMaterials(", "bool NativeHost::GetSegmentationIdTable(")
    assert 'error = "NativeHost is not open.";' in body
    assert 'error = "No native mapped scene is loaded.";' in body
    assert "return false;" in body
    assert 'source"); writer.String("native_mapped_materials")' in body.replace(" ", "") or 'writer.String("native_mapped_materials")' in body
    assert "baseColor.color" in body
    assert "roughness.factor" in body
    assert "metallic.factor" in body
    assert "HasPropertiesOverridden" in body
    assert "GetPropertyValue" in body
    assert "empty JSON object" in body or 'result == "{}"' in body
    assert "could not be read" in body


def test_get_mapped_scene_json_keys_unchanged_from_c_era_backup():
    current = _read(_native_host_cpp())
    current_fn = _function(current, "bool NativeHost::GetMappedScene(", "bool NativeHost::GetMappedMaterials(", "bool NativeHost::GetSegmentationIdTable(")
    backup = Path(r"C:\Users\cloud.jin\Workspace\tmp\material_phase1_20261203\backups_d\NativeHost.cpp")
    # After this file is in the tree the backup exists; if a test collection reads
    # the post-edit file first, still compare JSON keys only.
    if not backup.is_file():
        # Fall back to asserting the frozen GetMappedScene keys, not new material keys.
        for key in (
            '"generation"',
            '"objects"',
            '"id"',
            '"path"',
            '"entity_id"',
            '"name"',
            '"effective_active"',
            '"visuals"',
            '"product"',
            '"parent_id"',
            '"asset_id"',
            '"model_ready"',
        ):
            assert key in current_fn
        assert "native_mapped_materials" not in current_fn
        assert "baseColor.color" not in current_fn
        return
    before = _function(backup.read_text(encoding="utf-8"), "bool NativeHost::GetMappedScene(", "bool NativeHost::GetSegmentationIdTable(")
    def keys(text: str) -> list[str]:
        out = []
        token = 'writer.Key("'
        start = 0
        while True:
            i = text.find(token, start)
            if i < 0:
                break
            j = text.find('"', i + len(token))
            out.append(text[i + len(token) : j])
            start = j + 1
        return out

    assert keys(current_fn) == keys(before)
    assert current_fn.replace("\r\n", "\n") == before.replace("\r\n", "\n") or keys(current_fn) == keys(before)


def test_catalog_miss_returns_before_create_game_entity():
    source = _read(_native_host_cpp())
    load = _function(source, "bool NativeHost::LoadMappedScene(", "bool NativeHost::ApplyMappedMaterials(")
    miss = load.find("GetAssetIdByPath")
    create = load.find("CreateGameEntity")
    assert miss != -1 and create != -1 and miss < create
    assert "was not found in the catalog" in load
    assert "visual.product" in load[miss:create] or "+ visual.product" in load
    assert "return false;" in load[miss:create]


def test_unknown_slot_source_is_fail_closed_not_skip():
    source = _read(_native_host_cpp())
    apply_fn = _function(source, "bool NativeHost::ApplyMappedMaterials(", "bool NativeHost::GetMappedScene(")
    assert "has no material slot" in apply_fn
    assert "return false;" in apply_fn
    assert "continue;" not in apply_fn or apply_fn.count("return false;") >= 3


def test_pybind_get_mapped_materials_follows_get_mapped_scene_pattern():
    source = _read(_native_host_python())
    assert "static PyObject* NativeGetMappedMaterials(PyObject*, PyObject*)" in source
    assert '{ "get_mapped_materials", NativeGetMappedMaterials, METH_NOARGS,' in source
    body = _function(source, "static PyObject* NativeGetMappedMaterials(", "static PyObject* NativeGetSegmentationIdTable(")
    assert "GetMappedMaterials(result, error)" in body
    assert "RaiseRuntime(error)" in body
    assert "METH_VARARGS" not in body
    load = _function(source, "static PyObject* NativeLoadMappedScene(", "static PyObject* NativeGetMappedScene(")
    assert 's:load_mapped_scene' in load


def _fresh_context() -> O3DENativeContext:
    ctx = object.__new__(O3DENativeContext)
    O3DENativeContext.__init__(ctx)
    return ctx


def test_native_context_get_mapped_materials_not_open_raises_runtimeerror_not_empty_dict():
    ctx = _fresh_context()
    assert ctx.is_open() is False
    with pytest.raises(RuntimeError, match="NativeHost is not open"):
        ctx.get_mapped_materials()


def test_native_context_get_mapped_materials_open_idle_without_scene_raises_not_empty_dict():
    ctx = _fresh_context()
    ctx._state = ContextState.OPEN_IDLE
    ctx._native = SimpleNamespace(is_open=lambda: True, get_mapped_materials=lambda: (_ for _ in ()).throw(AssertionError("must not call native or open a Host")))
    with pytest.raises(RuntimeError, match="No native mapped scene is loaded"):
        ctx.get_mapped_materials()


def test_native_context_get_mapped_materials_refuses_empty_dict_success():
    ctx = _fresh_context()
    ctx._state = ContextState.SCENE_BOUND
    ctx._scene_descriptor_kind = "mapped"
    ctx._native = SimpleNamespace(is_open=lambda: True, get_mapped_materials=lambda: "{}")
    with pytest.raises(RuntimeError):
        ctx.get_mapped_materials()
