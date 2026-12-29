# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for scene mapping v2 (real meshes): kit manifest assembly, schema, load_scene.

The fixtures under ``data/kit_v2.1`` are verbatim USD→glTF kit v2.1 asset manifests (box
baseline, kit ``v2.1 2026-11-13``; ``manifest_version`` is still 2). Cartpole is one implicit
Cube shared by three non-uniformly scaled visuals, with OmniPBR colors and ``diffuse_tint``.
The Seattle lab table is one mesh with two GeomSubset material slots, a 90° rotation plus
0.01 unit scale in ``local_to_world``; v2.1 repaired 15 zero-length normals, so its
``mesh_asset_id`` is ``table_instanceable/1746ee45b46cd369`` (the only id that changed
from kit v2).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
from isaaclab_o3de.bridge import state_publisher
from isaaclab_o3de.scene_import import kit_manifest, robot_mapping, visual_transforms

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

KIT_DIR = Path(__file__).parent / "data" / "kit_v2.1"
SHM = {"path": "state.bin", "header_bytes": 32, "slots": 2, "slot_bytes": 512}
CARTPOLE_MESH = "cartpole/fde2d3292adf28e4"
TABLE_MESH = "table_instanceable/1746ee45b46cd369"
HALF_SQRT2 = math.sqrt(0.5)


def _manifest(name: str) -> dict:
    return kit_manifest.load_manifest(KIT_DIR / f"{name}.json")


def _scene_document(cartpole: dict | None = None, table: dict | None = None) -> dict:
    """The cartpole robot plus the table static, assembled the way the CLI does it."""
    return kit_manifest.assemble_scene_mapping(
        "cartpole_table",
        robots=[kit_manifest.KitAsset("cartpole", cartpole or _manifest("cartpole"), "Assets/UsdRouteB/Cartpole")],
        static_objects=[kit_manifest.KitAsset("table", table or _manifest("table"), "assets/usdrouteb/table")],
    )


def _load_scene(document: dict) -> dict:
    return state_publisher.build_load_scene_message(robot_mapping.parse(document), SHM)


def _visual(message: dict, name: str, index: int = 0) -> dict:
    for entry in message["objects"] + message["statics"]:
        if entry["name"] == name:
            return entry["visuals"][index]
    raise AssertionError(f"{name} is not in the load_scene message")


def _assert_close(actual, expected, tolerance=1e-9):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert math.isclose(got, want, abs_tol=tolerance), (actual, expected)


def test_kit_assembly_produces_a_valid_v2_mapping_with_derived_products():
    mapping = robot_mapping.parse(_scene_document())
    assert mapping.mapping_version == robot_mapping.MESH_MAPPING_VERSION
    assert mapping.is_mesh_mapping and not mapping.needs_legacy_axis_fix
    # Ids follow the v1 rule unchanged: links only (the table is static).
    assert [(name, object_id) for _spec, name, object_id in mapping.iter_state_objects()] == [
        ("robot:cartpole:cart", 1),
        ("robot:cartpole:pole", 2),
        ("robot:cartpole:slider", 3),
    ]
    assert _manifest("cartpole")["kit_version"] == "v2.1"
    assert _manifest("table")["kit_version"] == "v2.1"
    assert _manifest("table")["mesh_assets"][0]["mesh_asset_id"] == TABLE_MESH
    assert _manifest("table")["mesh_assets"][0]["normals_repaired"] == 15
    products = {asset.mesh_asset_id: asset.o3de_product for asset in mapping.mesh_assets}
    # The kit manifest has no o3de_product: derived from the glb's export-relative path (meshes/) under
    # the project folder the export was copied to, lowercased like AP. The table's name follows the v2.1 content hash.
    assert products == {
        CARTPOLE_MESH: "assets/usdrouteb/cartpole/meshes/fde2d3292adf28e4.glb.azmodel",
        TABLE_MESH: "assets/usdrouteb/table/meshes/1746ee45b46cd369.glb.azmodel",
    }


def test_shared_mesh_is_declared_once_and_referenced_by_every_visual():
    # Cartpole's cart, pole, and slider are one implicit Cube: identical geometry, one id.
    message = _load_scene(_scene_document())
    assert [asset["mesh_asset_id"] for asset in message["mesh_assets"]] == [CARTPOLE_MESH, TABLE_MESH]
    link_meshes = [entry["visuals"][0]["mesh_asset_id"] for entry in message["objects"]]
    assert link_meshes == [CARTPOLE_MESH] * 3


def test_non_uniform_local_to_link_scale_survives_into_load_scene():
    message = _load_scene(_scene_document())
    slider = _visual(message, "robot:cartpole:slider")
    _assert_close(slider["scale"], (0.03, 8.0, 0.06))
    _assert_close(slider["position"], (0.0, 0.0, 0.0))
    _assert_close(slider["rotation_xyzw"], (0.0, 0.0, 0.0, 1.0))
    pole = _visual(message, "robot:cartpole:pole")
    _assert_close(pole["scale"], (0.04, 0.06, 1.0))
    _assert_close(pole["position"], (0.0, 0.0, 0.47))  # local_to_link, not local_to_world (x=0.12)


def test_static_local_to_world_rotation_and_unit_scale_decompose_exactly():
    # Non-symmetric case from the task book: Rz(90°) with a 0.01 unit scale, 0.55 m along x.
    table = _visual(_load_scene(_scene_document()), "table")
    _assert_close(table["position"], (0.55, 0.0, 0.0))
    _assert_close(table["rotation_xyzw"], (0.0, 0.0, HALF_SQRT2, HALF_SQRT2))
    _assert_close(table["scale"], (0.01, 0.01, 0.01))


def test_legacy_v1_axis_value_right_multiplies_rz180_per_visual():
    document = _scene_document()
    document["gltf_axis_conversion"] = robot_mapping.GLTF_AXIS_LEGACY_ROT_X_NEG90
    message = _load_scene(document)
    pole = _visual(message, "robot:cartpole:pole")
    # Right-multiplied: the visual spins in its own frame; translation and scale are untouched.
    _assert_close(pole["rotation_xyzw"], (0.0, 0.0, 1.0, 0.0))
    _assert_close(pole["position"], (0.0, 0.0, 0.47))
    _assert_close(pole["scale"], (0.04, 0.06, 1.0))
    table = _visual(message, "table")
    _assert_close(table["rotation_xyzw"], (0.0, 0.0, -HALF_SQRT2, HALF_SQRT2))  # Rz(90°)·Rz(180°) = Rz(-90°)
    _assert_close(table["position"], (0.55, 0.0, 0.0))


def test_v2_axis_value_applies_no_correction():
    document = _scene_document()
    assert document["gltf_axis_conversion"] == robot_mapping.GLTF_AXIS_NET_IDENTITY
    _assert_close(_visual(_load_scene(document), "robot:cartpole:cart")["rotation_xyzw"], (0.0, 0.0, 0.0, 1.0))


def test_unknown_axis_conversion_is_rejected():
    document = _scene_document()
    document["gltf_axis_conversion"] = "zup_to_yup_rot_x_90"
    with pytest.raises(robot_mapping.SceneError, match="unknown glTF axis conversion"):
        robot_mapping.parse(document)


def test_manifests_with_different_axis_conversions_cannot_be_mixed():
    legacy = _manifest("table")
    legacy["gltf_axis_conversion"] = robot_mapping.GLTF_AXIS_LEGACY_ROT_X_NEG90
    with pytest.raises(robot_mapping.SceneError, match="disagree"):
        _scene_document(table=legacy)


def test_two_material_slots_resolve_per_subset():
    table = _manifest("table")
    # The box-baseline table materials are texture-only; author colors to see them routed.
    table["materials"]["/DemoTable/Visuals/Looks/table_parts"].update(base_color=[0.2, 0.3, 0.4], roughness=0.6)
    table["materials"]["/DemoTable/Visuals/Looks/table_base"].update(base_color=[0.9, 0.8, 0.7], metallic=1.0)
    message = _load_scene(_scene_document(table=table))
    assert message["mesh_assets"][1]["material_slots"] == ["subset:subset", "subset:subset_1"]
    assert _visual(message, "table")["materials"] == [
        {"slot": "subset:subset", "base_color": [0.2, 0.3, 0.4], "roughness": 0.6},
        {"slot": "subset:subset_1", "base_color": [0.9, 0.8, 0.7], "metallic": 1.0},
    ]


def test_texture_only_materials_send_no_overrides():
    assert _visual(_load_scene(_scene_document()), "table")["materials"] == []


def test_omnipbr_tint_is_premultiplied_into_the_base_color():
    # The slider's orange comes entirely from diffuse_tint (task book §3.5).
    materials = _visual(_load_scene(_scene_document()), "robot:cartpole:slider")["materials"]
    assert [entry["slot"] for entry in materials] == ["mesh"]
    _assert_close(materials[0]["base_color"], (0.92, 0.59, 0.20), tolerance=1e-4)


def test_subset_material_for_a_missing_slot_is_rejected():
    document = _scene_document()
    document["static_objects"][0]["visuals"][0]["subset_materials"]["subset_9"] = "/DemoTable/Visuals/Looks/table_base"
    with pytest.raises(robot_mapping.SceneError, match=r"no material slot 'subset:subset_9'"):
        robot_mapping.parse(document)


def test_visual_referencing_an_undeclared_mesh_is_rejected():
    document = _scene_document()
    document["robots"][0]["links"][0]["visuals"][0]["mesh_asset_id"] = "cartpole/0000000000000000"
    with pytest.raises(robot_mapping.SceneError, match=r"robots\[0\]\.links\[0\]\.visuals\[0\]\.mesh_asset_id"):
        robot_mapping.parse(document)


def test_duplicate_mesh_asset_ids_are_rejected():
    document = _scene_document()
    document["mesh_assets"].append(copy.deepcopy(document["mesh_assets"][0]))
    with pytest.raises(robot_mapping.SceneError, match="duplicate mesh asset"):
        robot_mapping.parse(document)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1, 0.5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "sheared"),
        ([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "mirrors"),
        ([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "non-zero"),
        ([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], "affine"),
    ],
)
def test_transforms_o3de_cannot_express_are_rejected(matrix, message):
    document = _scene_document()
    document["robots"][0]["links"][0]["visuals"][0]["local_to_link"] = matrix
    with pytest.raises(robot_mapping.SceneError, match=message):
        robot_mapping.parse(document)


def test_v1_box_fields_are_rejected_in_a_v2_mapping():
    document = _scene_document()
    document["robots"][0]["links"][0]["size"] = [0.1, 0.1, 0.1]
    with pytest.raises(robot_mapping.SceneError, match=r"links\[0\]\.size: unknown field"):
        robot_mapping.parse(document)


def test_v2_statics_must_not_carry_a_position():
    document = _scene_document()
    document["static_objects"][0]["position"] = [0.0, 0.0, 0.0]
    with pytest.raises(robot_mapping.SceneError, match="placed by their visuals"):
        robot_mapping.parse(document)


def test_kit_v22_generated_uv_fields_pass_through_to_the_mapping():
    # Kit v2.2 (M-1) writes TEXCOORD_0 for UV-less meshes such as cartpole's implicit Cube and marks it.
    cartpole = _manifest("cartpole")
    cartpole["mesh_assets"][0].update(has_uv=True, uv_generated=True, uv_reason="generated_box_projection")
    document = _scene_document(cartpole=cartpole)
    mapping = robot_mapping.parse(document)
    assert {asset.mesh_asset_id for asset in mapping.mesh_assets} == {CARTPOLE_MESH, TABLE_MESH}
    declared = {asset["mesh_asset_id"]: asset for asset in document["mesh_assets"]}
    assert declared[CARTPOLE_MESH]["uv_generated"] is True


def test_robot_visual_without_a_link_is_rejected_by_the_assembler():
    cartpole = _manifest("cartpole")
    cartpole["visual_prims"][0]["link"] = None
    with pytest.raises(robot_mapping.SceneError, match="names no link"):
        _scene_document(cartpole=cartpole)


def test_v1_mappings_still_load_and_send_boxes():
    mapping = robot_mapping.load(Path(robot_mapping.__file__).parent / "mappings" / "franka_table.json")
    message = state_publisher.build_load_scene_message(mapping, SHM)
    assert message["mapping_version"] == robot_mapping.MAPPING_VERSION
    assert "mesh_assets" not in message
    assert {"shape", "size", "color"} <= set(message["objects"][0])


def test_cli_writes_a_loadable_mapping(tmp_path):
    output = tmp_path / "scene.json"
    exit_code = kit_manifest.main(
        [
            "--scene-id",
            "cartpole_table",
            "--robot",
            f"cartpole={KIT_DIR / 'cartpole.json'}@assets/usdrouteb/cartpole",
            "--static",
            f"table={KIT_DIR / 'table.json'}@assets/usdrouteb/table",
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    mapping = robot_mapping.load(output)
    assert json.loads(output.read_text())["mapping_version"] == 2
    assert len(mapping.mesh_assets) == 2


@pytest.mark.parametrize(
    ("asset_id", "export_folder"),
    [("franka_panda", "franka"), ("table_instanceable", "table"), ("dex_cube_instanceable", "dex_cube")],
)
def test_default_product_root_follows_the_export_folder_not_the_asset_id(asset_id, export_folder, tmp_path):
    # PTC-15 layout: <project>/Assets/UsdRouteB/<export folder>/<hash>.glb (verifier report 7.1).
    manifest = {"asset_id": asset_id}
    expected = f"assets/usdrouteb/{export_folder}"
    assert kit_manifest.default_product_root(manifest, tmp_path / export_folder / "manifest.json") == expected
    assert kit_manifest.default_product_root(manifest, tmp_path / "manifests" / f"{export_folder}.json") == expected
    # Kit v2.2 records the export folder itself; it wins over the file name.
    named = {"asset_id": asset_id, "export_name": export_folder}
    assert kit_manifest.default_product_root(named, tmp_path / "copy.json") == expected


def test_cli_default_product_root_resolves_the_table_product(tmp_path):
    output = tmp_path / "scene.json"
    # data/kit_v2.1/table.json is the box_baseline copy of export folder "table" (asset_id table_instanceable).
    assert (
        kit_manifest.main(["--scene-id", "t", "--static", f"table={KIT_DIR / 'table.json'}", "--output", str(output)])
        == 0
    )
    products = {asset.o3de_product for asset in robot_mapping.load(output).mesh_assets}
    assert products == {"assets/usdrouteb/table/meshes/1746ee45b46cd369.glb.azmodel"}


def test_decompose_trs_round_trips_a_rotated_non_uniform_matrix():
    # 30° about x, then per-axis scale (2, 3, 4), translated: T·R·S.
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    rotation = ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    scale = (2.0, 3.0, 4.0)
    matrix = tuple(
        tuple(rotation[row][col] * scale[col] for col in range(3)) + ((1.0, 2.0, 3.0)[row],) for row in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    position, quat, got_scale = visual_transforms.decompose_trs(matrix)
    _assert_close(position, (1.0, 2.0, 3.0))
    _assert_close(got_scale, scale)
    _assert_close(quat, (math.sin(math.radians(15)), 0.0, 0.0, math.cos(math.radians(15))))
