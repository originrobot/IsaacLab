# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for kit v2.2 scene manifests (procedural geometry) in scene mapping v2.

The fixtures under ``data/kit_v2.2`` are kit v2.2 scene manifests (``manifest_version`` 3,
``kind: "scene"``) exported on Windows by ``export_isaaclab_scene.py`` with
``physics=newton_mjwarp``; only the Omniverse asset-cache prefix of texture paths is replaced
by ``<asset-cache>``:

- ``lift_franka``: Isaac-Lift-Franka, 16 envs. The Franka config narrows the object
  ``MultiAssetSpawnerCfg`` to 8 shapes, so the sequential clone plan gives 8 world prototypes
  (layout 0,0,1,1,…,7,7): the Object of env 2k+1 is the one of env 2k. The table is a
  ``CuboidCfg`` (size 0.8 x 1.5 x 0.04): a Cube of size 0.04 scaled (20, 37.5, 1), colored by its
  PreviewSurface (0.25, 0.15, 0.15). The ground plane is a scene-wide static.
- ``reach_franka``: Isaac-Reach-Franka, 4 envs. The table is an env-scoped static ``AssetBaseCfg``
  Cube that USD holds in env_0 only; the kit replicates it to envs 1-3.
- ``rough_anymal``: Isaac-Velocity-Rough-AnymalD, 4 envs. The TerrainImporter mesh
  (1,192,968 triangles, no authored UVs, MDL material) is one scene-wide static.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from isaaclab_o3de.bridge import state_publisher
from isaaclab_o3de.scene_import import kit_manifest, robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

DATA_DIR = Path(__file__).parent / "data"
KIT22_DIR = DATA_DIR / "kit_v2.2"
SHM = {"path": "state.bin", "header_bytes": 32, "slots": 2, "slot_bytes": 512}
TABLE_MESH = "lift_franka/a1400c28931c3796"


def _manifest(path: Path) -> dict:
    return kit_manifest.load_manifest(path)


def _scene(name: str, manifest: dict | None = None) -> kit_manifest.KitAsset:
    return kit_manifest.KitAsset("scene", manifest or _manifest(KIT22_DIR / f"{name}.json"), f"assets/usdrouteb/{name}")


def _document(name: str, manifest: dict | None = None) -> dict:
    return kit_manifest.assemble_scene_mapping(name, scenes=[_scene(name, manifest)])


def _by_name(entries: list[dict]) -> dict[str, dict]:
    return {entry["name"]: entry for entry in entries}


def _close(actual, expected, tolerance=1e-6) -> bool:
    return len(actual) == len(expected) and all(abs(a - b) <= tolerance for a, b in zip(actual, expected))


def test_lift_scene_assembles_per_env_object_visuals_and_a_scaled_colored_table():
    document = _document("lift_franka")
    mapping = robot_mapping.parse(document)
    dynamics = _by_name(document["dynamic_objects"])
    assert sorted(dynamics) == ["Object", "table"]
    assert [entry["name"] for entry in document["static_objects"]] == ["GroundPlane"]
    assert "env" not in document["static_objects"][0]

    # MultiAssetSpawnerCfg: every env lists the geometry it really spawned; pairs share a world prototype.
    env_visuals = dynamics["Object"]["env_visuals"]
    assert sorted(env_visuals, key=int) == [str(env) for env in range(16)]
    meshes = {int(env): visuals[0]["mesh_asset_id"] for env, visuals in env_visuals.items()}
    assert all(meshes[2 * k] == meshes[2 * k + 1] for k in range(8))
    assert len({meshes[2 * k] for k in range(8)}) == 8
    assert dynamics["Object"]["visuals"] == env_visuals["0"]
    # The table is homogeneous: one visual set, no per-env table.
    assert "env_visuals" not in dynamics["table"]
    assert [visual["mesh_asset_id"] for visual in dynamics["table"]["visuals"]] == [TABLE_MESH]

    obj = next(spec for spec in mapping.dynamic_objects if spec.name == "Object")
    assert [env for env, _visuals in obj.env_visuals] == list(range(16))
    assert obj.visuals_for_env(5)[0].mesh_asset_id == meshes[4]
    assert obj.visuals_for_env(16) is None

    message = state_publisher.build_load_scene_message(mapping, SHM)
    table = _by_name(message["objects"])["dynamic:table"]["visuals"][0]
    assert _close(table["scale"], (20.0, 37.5, 1.0))  # CuboidCfg: Cube(size=0.04) * scale
    assert _close(table["position"], (0.0, 0.0, 0.0))
    assert len(table["materials"]) == 1 and _close(table["materials"][0]["base_color"], (0.25, 0.15, 0.15))
    declared = {asset["mesh_asset_id"]: asset for asset in message["mesh_assets"]}
    assert declared[TABLE_MESH]["o3de_product"] == "assets/usdrouteb/lift_franka/meshes/a1400c28931c3796.glb.azmodel"
    ground = _by_name(message["statics"])["GroundPlane"]["visuals"][0]
    assert _close(ground["scale"], (100.0, 100.0, 1.0))


def test_lift_acceptance_is_eight_distinct_objects_two_envs_each():
    """Lift is accepted with 8 object kinds (user decision): env 2k and 2k+1 share world prototype k."""
    manifest = _manifest(KIT22_DIR / "lift_franka.json")
    layout = manifest["scene"]["world_prototype_layout"]
    assert manifest["scene"]["num_envs"] == 16 and layout == [env // 2 for env in range(16)]
    assert {int(env): source for env, source in manifest["scene"]["env_sources"].items()} == {
        env: 2 * (env // 2) for env in range(16)
    }
    mapping = robot_mapping.parse(_document("lift_franka"))
    obj = next(spec for spec in mapping.dynamic_objects if spec.name == "Object")
    meshes = {env: tuple(visual.mesh_asset_id for visual in visuals) for env, visuals in obj.env_visuals}
    assert sorted(meshes) == list(range(16))
    # Exactly one object kind per world prototype, and a different kind for each prototype.
    by_prototype: dict[int, set] = {}
    for env, mesh in meshes.items():
        by_prototype.setdefault(layout[env], set()).add(mesh)
    assert all(len(kinds) == 1 for kinds in by_prototype.values())
    assert len({next(iter(kinds)) for kinds in by_prototype.values()}) == 8
    assert len(set(meshes.values())) == 8


def test_lift_scene_mesh_assets_all_carry_uvs_with_generated_ones_marked():
    manifest = _manifest(KIT22_DIR / "lift_franka.json")
    assert manifest["kind"] == kit_manifest.SCENE_KIND and manifest["kit_version"] == "v2.2"
    assert all(asset["has_uv"] for asset in manifest["mesh_assets"])
    generated = {asset["mesh_asset_id"] for asset in manifest["mesh_assets"] if asset["uv_generated"]}
    assert TABLE_MESH in generated and "lift_franka/2fc37aaaf426d548" not in generated  # ground has authored st
    assert manifest["scene"]["env_sources"]["15"] == 14


def test_per_env_bindings_use_each_envs_own_object_visuals():
    mapping = robot_mapping.parse(_document("lift_franka"))
    prim_paths = {"dynamic:Object": "/World/envs/env_0/Object", "dynamic:table": "/World/envs/env_0/table"}
    available = [f"/World/envs/env_{env}/{name}" for env in range(4) for name in ("Object", "table")]
    bindings, paths, env_ids = state_publisher.expand_bindings_for_envs(mapping, prim_paths, range(4), available)
    assert env_ids == (0, 1, 2, 3)
    expected = {
        int(env): visuals[0]["mesh_asset_id"]
        for env, visuals in _by_name(_document("lift_franka")["dynamic_objects"])["Object"]["env_visuals"].items()
    }
    objects = {name: spec for spec, name, _object_id in bindings if name.startswith("dynamic:Object")}
    assert sorted(objects) == [f"dynamic:Object@env_{env}" for env in range(4)]
    for env in range(4):
        assert objects[f"dynamic:Object@env_{env}"].visuals[0].mesh_asset_id == expected[env]
        assert paths[f"dynamic:Object@env_{env}"] == f"/World/envs/env_{env}/Object"
    message = state_publisher.build_load_scene_message(mapping, SHM, bindings, env_ids)
    sent = {entry["name"]: entry["visuals"][0]["mesh_asset_id"] for entry in message["objects"]}
    assert sent["dynamic:Object@env_2"] == expected[2] != sent["dynamic:Object@env_0"]


def test_env_zero_only_mirroring_also_uses_env_zero_visuals():
    document = _document("lift_franka")
    obj = _by_name(document["dynamic_objects"])["Object"]
    obj["visuals"] = copy.deepcopy(obj["env_visuals"]["2"])  # default differs from env 0's own
    mapping = robot_mapping.parse(document)
    prim_paths = {"dynamic:Object": "/World/envs/env_0/Object", "dynamic:table": "/World/envs/env_0/table"}
    bindings, _paths, env_ids = state_publisher.expand_bindings_for_envs(mapping, prim_paths, (0,), [])
    assert env_ids == (0,)
    spec = next(spec for spec, name, _object_id in bindings if name == "dynamic:Object")
    assert spec.visuals[0].mesh_asset_id == obj["env_visuals"]["0"][0]["mesh_asset_id"]


def test_envs_beyond_the_export_keep_default_visuals_with_a_warning(caplog):
    mapping = robot_mapping.parse(_document("lift_franka"))
    prim_paths = {"dynamic:Object": "/World/envs/env_0/Object", "dynamic:table": "/World/envs/env_0/table"}
    available = [f"/World/envs/env_{env}/{name}" for env in (0, 16) for name in ("Object", "table")]
    with caplog.at_level(logging.WARNING, logger=state_publisher.logger.name):
        bindings, _paths, env_ids = state_publisher.expand_bindings_for_envs(mapping, prim_paths, (0, 16), available)
    assert env_ids == (0, 16)
    spec = next(spec for spec, name, _object_id in bindings if name == "dynamic:Object@env_16")
    assert spec.visuals == next(s for s in mapping.dynamic_objects if s.name == "Object").visuals
    assert any("dynamic:Object" in record.getMessage() and "[16]" in record.getMessage() for record in caplog.records)


def test_reach_scene_places_one_table_static_per_env_and_filters_unmirrored_envs():
    document = _document("reach_franka")
    statics = _by_name(document["static_objects"])
    assert sorted(statics) == ["Table", "Table@env_1", "Table@env_2", "Table@env_3", "ground"]
    assert [statics[name].get("env") for name in ("Table", "Table@env_1", "Table@env_3", "ground")] == [0, 1, 3, None]
    mapping = robot_mapping.parse(document)
    everything = state_publisher.build_load_scene_message(mapping, SHM)
    assert len(everything["statics"]) == 5
    mirrored = state_publisher.build_load_scene_message(mapping, SHM, env_ids=(0, 1))
    assert [entry["name"] for entry in mirrored["statics"]] == ["Table", "Table@env_1", "ground"]
    table1 = _by_name(mirrored["statics"])["Table@env_1"]["visuals"][0]
    assert _close(table1["position"], (1.75, 1.25, -0.5))
    assert _close(table1["scale"], (1.0, 1.444444, 1.111111))


def test_rough_terrain_is_one_scene_wide_static_with_generated_uvs():
    document = _document("rough_anymal")
    assert document["dynamic_objects"] == []
    assert [(entry["name"], entry.get("env")) for entry in document["static_objects"]] == [("ground", None)]
    (terrain,) = document["mesh_assets"]
    assert terrain["tris"] == 1192968 and terrain["uv_generated"] is True
    assert terrain["o3de_product"].startswith("assets/usdrouteb/rough_anymal/")
    message = state_publisher.build_load_scene_message(robot_mapping.parse(document), SHM, env_ids=(0,))
    assert [entry["name"] for entry in message["statics"]] == ["ground"]


def test_root_scale_scales_robot_visuals_about_the_link_frame():
    cartpole = _manifest(DATA_DIR / "kit_v2.1" / "cartpole.json")
    document = kit_manifest.assemble_scene_mapping(
        "c", robots=[kit_manifest.KitAsset("cartpole", cartpole, "assets/usdrouteb/cartpole", root_scale=(2.0,) * 3)]
    )
    message = state_publisher.build_load_scene_message(robot_mapping.parse(document), SHM)
    pole = _by_name(message["objects"])["robot:cartpole:pole"]["visuals"][0]
    assert _close(pole["scale"], (0.08, 0.12, 2.0))
    assert _close(pole["position"], (0.0, 0.0, 0.94))


def test_non_uniform_root_scale_is_rejected():
    cartpole = _manifest(DATA_DIR / "kit_v2.1" / "cartpole.json")
    asset = kit_manifest.KitAsset("cartpole", cartpole, "assets/usdrouteb/cartpole", root_scale=(1.0, 2.0, 1.0))
    with pytest.raises(robot_mapping.SceneError, match="must be uniform"):
        kit_manifest.assemble_scene_mapping("c", robots=[asset])


def _robot_with_scene(spawn_scale, root_scale=None, robot_name="robot") -> dict:
    """Cartpole as robot ``robot_name`` next to the Lift scene, whose articulation ``robot`` gets ``spawn_scale``."""
    scene = _manifest(KIT22_DIR / "lift_franka.json")
    assert [art["name"] for art in scene["scene"]["articulations"]] == ["robot"]
    scene["scene"]["articulations"][0]["spawn_scale"] = spawn_scale
    cartpole = _manifest(DATA_DIR / "kit_v2.1" / "cartpole.json")
    robot = kit_manifest.KitAsset(robot_name, cartpole, "assets/usdrouteb/cartpole", root_scale=root_scale)
    return kit_manifest.assemble_scene_mapping("c", robots=[robot], scenes=[_scene("lift_franka", scene)])


def _pole(document: dict) -> dict:
    message = state_publisher.build_load_scene_message(robot_mapping.parse(document), SHM)
    return next(entry for entry in message["objects"] if entry["name"].endswith(":pole"))["visuals"][0]


def test_scene_spawn_scale_is_applied_to_the_robot_of_the_same_name():
    pole = _pole(_robot_with_scene([2.0, 2.0, 2.0]))
    assert _close(pole["scale"], (0.08, 0.12, 2.0))
    assert _close(pole["position"], (0.0, 0.0, 0.94))


def test_null_spawn_scale_leaves_the_robot_unscaled():
    pole = _pole(_robot_with_scene(None))
    assert _close(pole["scale"], (0.04, 0.06, 1.0))
    assert _close(pole["position"], (0.0, 0.0, 0.47))


def test_explicit_root_scale_overrides_the_spawn_scale_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=kit_manifest.logger.name):
        pole = _pole(_robot_with_scene([2.0, 2.0, 2.0], root_scale=(3.0,) * 3))
    assert _close(pole["scale"], (0.12, 0.18, 3.0))
    assert any("overrides" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("spawn_scale", "match"),
    [([1.0, 2.0, 1.0], "not uniform"), ([-1.0, -1.0, -1.0], "not uniform"), ([1.0, 1.0], "three numbers")],
)
def test_malformed_or_non_uniform_spawn_scale_is_rejected(spawn_scale, match):
    with pytest.raises(robot_mapping.SceneError, match=match):
        _robot_with_scene(spawn_scale)


def test_spawn_scale_without_a_robot_of_that_name_is_rejected():
    with pytest.raises(robot_mapping.SceneError, match=r"no robot of that name.*--robot robot="):
        _robot_with_scene([2.0, 2.0, 2.0], robot_name="cartpole")


def test_cli_applies_the_scene_spawn_scale(tmp_path):
    scene = _manifest(KIT22_DIR / "lift_franka.json")
    scene["scene"]["articulations"][0]["spawn_scale"] = [2.0, 2.0, 2.0]
    scene_path = tmp_path / "lift_franka" / "manifest.json"
    scene_path.parent.mkdir()
    scene_path.write_text(json.dumps(scene), encoding="utf-8")
    output = tmp_path / "out.json"
    robot = f"robot={DATA_DIR / 'kit_v2.1' / 'cartpole.json'}"
    assert (
        kit_manifest.main(["--scene-id", "c", "--robot", robot, "--scene", str(scene_path), "--output", str(output)])
        == 0
    )
    assert _close(_pole(json.loads(output.read_text(encoding="utf-8")))["scale"], (0.08, 0.12, 2.0))


@pytest.mark.parametrize(("version", "kind"), [(2, "scene"), (3, None)])
def test_manifest_kind_must_match_its_version(version, kind, tmp_path):
    data = {"manifest_version": version}
    if kind is not None:
        data["kind"] = kind
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data))
    with pytest.raises(robot_mapping.SceneError, match="does not match manifest_version"):
        kit_manifest.load_manifest(path)


def test_scene_and_asset_manifests_cannot_swap_roles():
    scene = _manifest(KIT22_DIR / "reach_franka.json")
    with pytest.raises(robot_mapping.SceneError, match="must be passed as a scene"):
        kit_manifest.assemble_scene_mapping("x", static_objects=[kit_manifest.KitAsset("t", scene, "a")])
    asset = _manifest(DATA_DIR / "kit_v2.1" / "table.json")
    with pytest.raises(robot_mapping.SceneError, match="expected a scene manifest"):
        kit_manifest.assemble_scene_mapping("x", scenes=[kit_manifest.KitAsset("t", asset, "a")])


def test_env_on_a_dynamic_object_is_rejected():
    document = _document("lift_franka")
    _by_name(document["dynamic_objects"])["table"]["env"] = 0
    with pytest.raises(robot_mapping.SceneError, match="unknown"):
        robot_mapping.parse(document)


def test_env_visuals_on_a_static_object_is_rejected():
    document = _document("reach_franka")
    document["static_objects"][0]["env_visuals"] = {"0": document["static_objects"][0]["visuals"]}
    with pytest.raises(robot_mapping.SceneError, match="unknown"):
        robot_mapping.parse(document)


@pytest.mark.parametrize("key", ["01", "-1", "x", ""])
def test_env_visuals_keys_must_be_env_indices(key):
    document = _document("lift_franka")
    obj = _by_name(document["dynamic_objects"])["Object"]
    obj["env_visuals"][key] = obj["env_visuals"].pop("1")
    with pytest.raises(robot_mapping.SceneError, match="non-negative environment index"):
        robot_mapping.parse(document)


def test_env_visuals_reference_declared_meshes():
    document = _document("lift_franka")
    obj = _by_name(document["dynamic_objects"])["Object"]
    obj["env_visuals"]["3"][0]["mesh_asset_id"] = "lift_franka/0000000000000000"
    with pytest.raises(robot_mapping.SceneError, match="env_visuals"):
        robot_mapping.parse(document)


def test_cli_assembles_a_scene_manifest_with_its_export_folder_product(tmp_path):
    output = tmp_path / "reach.json"
    argv = ["--scene-id", "reach", "--scene", str(KIT22_DIR / "reach_franka.json"), "--output", str(output)]
    assert kit_manifest.main(argv) == 0
    mapping = robot_mapping.load(output)
    assert {asset.o3de_product.rsplit("/", 1)[0] for asset in mapping.mesh_assets} == {
        "assets/usdrouteb/reach_franka/meshes"
    }
    assert [spec.env for spec in mapping.static_objects] == [0, 1, 2, 3, None]


def test_help_is_ascii_and_prints_under_a_cp1252_redirect():
    """Windows consoles redirected to a file encode stdout as the ANSI code page (cp1252), not UTF-8."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab_o3de.scene_import.kit_manifest", "--help"],
        capture_output=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert result.stdout.isascii()
    assert b"Assemble scene mappings v2 from USD->glTF kit" in result.stdout
