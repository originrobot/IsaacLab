# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless tests for kit v2.4 texture paths: relative in the export, resolvable in the project.

The fixtures under ``data/kit_v2.4`` are verbatim kit v2.4 manifests exported on Windows
(``C:\\ptc17_kit24\\out``): the scene manifests of Isaac-Lift-Franka (16 envs) and
Isaac-Reach-Franka (4 envs) with ``physics=newton_mjwarp``, and the asset manifest of the Seattle
lab table (export folder ``table``). Kit v2.4 copies every material texture into the export's
``textures/`` folder and writes it as ``textures/<name>``; the asset cache's local path of a
downloaded texture survives only as its ``https://`` URL in ``textures[].sources``.
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
from pathlib import Path, PurePosixPath

import pytest
from isaaclab_o3de.scene_import import kit_manifest, robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

DATA_DIR = Path(__file__).parent / "data"
KIT24_DIR = DATA_DIR / "kit_v2.4"
FIXTURES = {"lift_franka": "scene", "reach_franka": "scene", "table": "asset"}
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tga", ".exr", ".hdr", ".dds", ".tif", ".tiff", ".bmp")


def _manifest(name: str) -> dict:
    return kit_manifest.load_manifest(KIT24_DIR / f"{name}.json")


def _asset(name: str, manifest: dict | None = None, product_root: str | None = None) -> kit_manifest.KitAsset:
    manifest = manifest or _manifest(name)
    root = product_root or kit_manifest.default_product_root(manifest, KIT24_DIR / f"{name}.json")
    return kit_manifest.KitAsset(name, manifest, root)


def _document(name: str, manifest: dict | None = None, product_root: str | None = None) -> dict:
    asset = _asset(name, manifest, product_root)
    if FIXTURES[name] == "scene":
        return kit_manifest.assemble_scene_mapping(name, scenes=[asset])
    return kit_manifest.assemble_scene_mapping(name, static_objects=[asset])


def _strings(value) -> list[str]:
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return [value] if isinstance(value, str) else []


def _texture_values(materials: dict) -> list[str]:
    return [text for text in _strings(materials) if text.lower().endswith(IMAGE_SUFFIXES)]


def _is_local_absolute(text: str) -> bool:
    return text.startswith(("/", "\\")) or (len(text) > 1 and text[1] == ":")


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_kit_export_writes_relative_texture_paths(name):
    manifest = _manifest(name)
    assert manifest["kit_version"] == "v2.4"
    files = [entry["file"] for entry in manifest["textures"]]
    assert files and manifest["textures_unresolved"] == []
    for file in files:
        path = PurePosixPath(file)
        assert not path.is_absolute() and ".." not in path.parts and ":" not in file and "\\" not in file
        assert path.parent == PurePosixPath("textures")
    values = _texture_values(manifest["materials"])
    assert values and set(values) <= set(files)
    # No machine-local path anywhere: sources are what USD authored (relative) or the asset's URL.
    for entry in manifest["textures"]:
        assert all(not _is_local_absolute(source) for source in entry["sources"]), entry


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_material_textures_become_project_paths_under_the_product_root(name):
    manifest = _manifest(name)
    root = kit_manifest.default_product_root(manifest, KIT24_DIR / f"{name}.json")
    document = _document(name)
    values = _texture_values(document["materials"])
    assert len(values) == len(_texture_values(manifest["materials"]))
    assert all(value.startswith(f"{root}/textures/") for value in values)
    robot_mapping.parse(document)  # the texture strings stay audit fields the parser accepts


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_texture_paths_resolve_after_copying_the_export_folder_into_the_project(name, tmp_path):
    """README: the export folder (``meshes/``, ``textures/``) is copied to ``<project>/Assets/UsdRouteB/<folder>``."""
    manifest = _manifest(name)
    export = tmp_path / "export" / name
    for entry in manifest["textures"]:
        target = export / entry["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(entry["sha256"].encode())
    project = tmp_path / "Project"
    shutil.copytree(export, project / "Assets" / "UsdRouteB" / name)

    def resolve(relative: str) -> Path:
        # Product paths are lowercased; the project folders keep their case (Windows resolves either way).
        path = project
        for part in PurePosixPath(relative).parts:
            matches = [child for child in path.iterdir() if child.name.lower() == part.lower()]
            assert len(matches) == 1, (relative, part)
            path = matches[0]
        return path

    by_file = {entry["file"]: entry for entry in manifest["textures"]}
    for value in _texture_values(_document(name)["materials"]):
        resolved = resolve(value)
        assert resolved.is_file()
        assert resolved.read_bytes() == by_file[f"textures/{resolved.name}"]["sha256"].encode()


def test_cli_rewrites_textures_with_an_explicit_product_root(tmp_path):
    output = tmp_path / "table.json"
    argv = [
        "--scene-id",
        "t",
        "--static",
        f"table={KIT24_DIR / 'table.json'}@Assets/Props/Table",
        "--output",
        str(output),
    ]
    assert kit_manifest.main(argv) == 0
    values = _texture_values(json.loads(output.read_text())["materials"])
    assert values and all(value.startswith("Assets/Props/Table/textures/") for value in values)


def test_pre_v24_manifests_keep_their_authored_texture_values():
    manifest = kit_manifest.load_manifest(DATA_DIR / "kit_v2.1" / "table.json")
    document = kit_manifest.assemble_scene_mapping(
        "t", static_objects=[kit_manifest.KitAsset("table", manifest, "assets/usdrouteb/table")]
    )
    assert document["materials"] == manifest["materials"]


@pytest.mark.parametrize(
    "file", ["C:/cache/a.png", "/home/u/a.png", "textures/../a.png", "../a.png", "a.png", "textures\\a.png"]
)
def test_texture_files_must_be_relative_under_textures(file):
    manifest = copy.deepcopy(_manifest("table"))
    manifest["textures"][0]["file"] = file
    with pytest.raises(robot_mapping.SceneError, match="not a relative textures/<name> path"):
        _document("table", manifest)


def test_material_texture_missing_from_the_table_is_rejected():
    manifest = copy.deepcopy(_manifest("table"))
    manifest["textures"] = manifest["textures"][1:]
    with pytest.raises(robot_mapping.SceneError, match="not listed in the manifest's textures table"):
        _document("table", manifest)


def test_unresolved_textures_are_warned_about(caplog):
    manifest = copy.deepcopy(_manifest("table"))
    manifest["textures_unresolved"] = ["Materials/Textures/missing.png"]
    with caplog.at_level(logging.WARNING, logger=kit_manifest.__name__):
        _document("table", manifest)
    assert "missing.png" in caplog.text


def test_v24_lift_keeps_the_v22_mesh_ids_and_eight_objects():
    v22 = kit_manifest.load_manifest(DATA_DIR / "kit_v2.2" / "lift_franka.json")
    v24 = _manifest("lift_franka")
    assert {a["mesh_asset_id"] for a in v24["mesh_assets"]} == {a["mesh_asset_id"] for a in v22["mesh_assets"]}
    assert v24["scene"]["world_prototype_layout"] == [env // 2 for env in range(16)]
    obj = next(spec for spec in robot_mapping.parse(_document("lift_franka")).dynamic_objects if spec.name == "Object")
    assert len({tuple(visual.mesh_asset_id for visual in visuals) for _, visuals in obj.env_visuals}) == 8
