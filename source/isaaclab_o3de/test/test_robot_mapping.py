# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE bridge scene-mapping schema and the shipped Franka example."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from isaaclab_o3de.scene_import import robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

EXAMPLE_MAPPING_PATH = Path(robot_mapping.__file__).parent / "mappings" / "franka_table.json"
"""Path of the mapping shipped with the package (also present in an installed wheel)."""

FRANKA_LINKS = {
    "panda_link0",
    "panda_link1",
    "panda_link2",
    "panda_link3",
    "panda_link4",
    "panda_link5",
    "panda_link6",
    "panda_link7",
    "panda_hand",
    "panda_leftfinger",
    "panda_rightfinger",
}
"""Link set extracted from the franka_panda.usda actually referenced by ``FRANKA_PANDA_CFG``."""

PINNED_EXAMPLE_ID_TABLE = {
    "dynamic:cube_a": 1,
    "dynamic:cube_b": 2,
    "robot:franka:panda_hand": 3,
    "robot:franka:panda_leftfinger": 4,
    "robot:franka:panda_link0": 5,
    "robot:franka:panda_link1": 6,
    "robot:franka:panda_link2": 7,
    "robot:franka:panda_link3": 8,
    "robot:franka:panda_link4": 9,
    "robot:franka:panda_link5": 10,
    "robot:franka:panda_link6": 11,
    "robot:franka:panda_link7": 12,
    "robot:franka:panda_rightfinger": 13,
}
"""The complete id table the shipped example must produce, verified against an actual
``load`` + ``assign_ids`` run. Changing any entry changes the entity ids the O3DE side derives,
so it is a wire-contract break that can only happen together with a matching Gem change."""

PINNED_A1_ID_TABLE = {
    "robot:a1:FL_calf": 1,
    "robot:a1:FL_foot": 2,
    "robot:a1:FL_hip": 3,
    "robot:a1:FL_thigh": 4,
    "robot:a1:FR_calf": 5,
    "robot:a1:FR_foot": 6,
    "robot:a1:FR_hip": 7,
    "robot:a1:FR_thigh": 8,
    "robot:a1:RL_calf": 9,
    "robot:a1:RL_foot": 10,
    "robot:a1:RL_hip": 11,
    "robot:a1:RL_thigh": 12,
    "robot:a1:RR_calf": 13,
    "robot:a1:RR_foot": 14,
    "robot:a1:RR_hip": 15,
    "robot:a1:RR_thigh": 16,
    "robot:a1:trunk": 17,
}
"""The id table the shipped A1 locomotion mapping must produce (link set taken from the
``IsaacContrib-Velocity-Rough-UnitreeA1`` scene's published transform paths)."""


def _write_mutated_example(tmp_path: Path, mutate: Callable[[dict], None]) -> Path:
    """Write a copy of the shipped example mapping with ``mutate`` applied to the parsed JSON."""
    data = json.loads(EXAMPLE_MAPPING_PATH.read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_example_mapping_roundtrip():
    mapping = robot_mapping.load(EXAMPLE_MAPPING_PATH)
    assert mapping.mapping_version == robot_mapping.MAPPING_VERSION
    assert mapping.scene_id == "franka_table"
    assert len(mapping.robots) == 1
    robot = mapping.robots[0]
    assert robot.name == "franka"
    assert {link.link for link in robot.links} == FRANKA_LINKS
    assert len(mapping.static_objects) == 1
    assert len(mapping.dynamic_objects) == 2
    assert len(mapping.camera_mounts) == 1
    # Representative values survive the JSON -> dataclass roundtrip verbatim...
    link0 = robot.links[0]
    assert link0.link == "panda_link0"
    assert link0.size == (0.12, 0.12, 0.14)
    assert link0.color == (0.3, 0.3, 0.35)
    # ...and JSON lists are coerced to tuples, so specs stay hashable.
    assert isinstance(link0.size, tuple)
    assert isinstance(link0.color, tuple)
    # The table top ends up at 0.6 m (0.575 center + half of the 0.05 m top), matching the table
    # height of Isaac Lab's Franka pick tasks; the robot base keeps its real-task overlap with
    # the table footprint on purpose.
    assert mapping.static_objects[0].position == (0.55, 0.0, 0.575)


def test_assign_ids_is_deterministic_and_unique(tmp_path):
    first = robot_mapping.load(EXAMPLE_MAPPING_PATH).assign_ids()
    second = robot_mapping.load(EXAMPLE_MAPPING_PATH).assign_ids()
    mapping = robot_mapping.load(EXAMPLE_MAPPING_PATH)
    assert mapping.assign_ids() == mapping.assign_ids()
    assert first == second
    # Ids are consecutive integers starting at 1, so there are no duplicates and no gaps.
    assert sorted(first.values()) == list(range(1, len(first) + 1))
    assert len(first) == len(FRANKA_LINKS) + 2  # every robot link and dynamic object is present
    for link in mapping.robots[0].links:
        assert f"robot:franka:{link.link}" in first
    for obj in mapping.dynamic_objects:
        assert f"dynamic:{obj.name}" in first
    # Static objects never enter the state stream, so they must not be assigned ids.
    assert all(name.startswith(("robot:", "dynamic:")) for name in first)
    assert not any("table" in name for name in first)


def test_assign_ids_pins_the_shipped_example_id_table():
    assert robot_mapping.load(EXAMPLE_MAPPING_PATH).assign_ids() == PINNED_EXAMPLE_ID_TABLE


def test_all_shipped_mappings_load_and_validate():
    """Every mapping in the package's mappings dir loads, validates, and yields stable ids.

    Guarantees future shipped scenes (like the A1 locomotion mapping) cannot regress the
    schema contract silently just because no test names them directly.
    """
    mappings_dir = EXAMPLE_MAPPING_PATH.parent
    shipped = sorted(mappings_dir.glob("*.json"))
    assert len(shipped) >= 2, "expected at least the franka_table and a1_locomotion mappings"
    for path in shipped:
        mapping = robot_mapping.load(path)
        ids = mapping.assign_ids()
        assert len(ids) == len(ids.values()) and len(set(ids.values())) == len(ids), path.name
        # Re-loading produces the byte-identical id table: determinism across processes.
        assert robot_mapping.load(path).assign_ids() == ids, path.name


def test_assign_ids_pins_the_shipped_a1_id_table():
    """The A1 locomotion mapping's id table is a wire contract, pinned like the Franka one."""
    mapping = robot_mapping.load(EXAMPLE_MAPPING_PATH.parent / "a1_locomotion.json")
    assert mapping.assign_ids() == PINNED_A1_ID_TABLE
    assert mapping.scene_id == "a1_locomotion"


def test_id_order_is_code_point_order_not_locale_order():
    """Non-ASCII names sort by Unicode code point, not by any locale collation.

    Code point order puts 'z' (U+007A) before 'ä' (U+00E4) before 'Ω' (U+03A9); a German
    phonebook collation would order 'ä' with 'a', i.e. before 'z'. The declaration order of the
    links is deliberately not the sorted one, pinning that ids depend on the names alone.
    """
    mapping = robot_mapping.RobotMapping(
        mapping_version=robot_mapping.MAPPING_VERSION,
        scene_id="sort_probe",
        robots=(
            robot_mapping.RobotSpec(
                name="probe",
                links=(
                    robot_mapping.LinkSpec(link="arm_Ω", size=(0.1, 0.1, 0.1), color=(0.5, 0.5, 0.5)),
                    robot_mapping.LinkSpec(link="arm_z", size=(0.1, 0.1, 0.1), color=(0.5, 0.5, 0.5)),
                    robot_mapping.LinkSpec(link="arm_ä", size=(0.1, 0.1, 0.1), color=(0.5, 0.5, 0.5)),
                ),
            ),
        ),
        static_objects=(),
        dynamic_objects=(),
        camera_mounts=(),
    )
    assert mapping.assign_ids() == {
        "robot:probe:arm_z": 1,
        "robot:probe:arm_ä": 2,
        "robot:probe:arm_Ω": 3,
    }


def test_iter_state_objects_covers_state_driven_objects_only():
    """``iter_state_objects`` walks exactly the state stream: robot links + dynamics, never statics."""
    mapping = robot_mapping.load(EXAMPLE_MAPPING_PATH)
    entries = list(mapping.iter_state_objects())
    # 11 robot links + 2 dynamic objects; the static table is not a state-driven object.
    assert len(entries) == 13
    assert [object_id for _, _, object_id in entries] == list(range(1, 14))
    for spec, canonical_name, object_id in entries:
        assert PINNED_EXAMPLE_ID_TABLE[canonical_name] == object_id
        if canonical_name.startswith("robot:"):
            assert isinstance(spec, robot_mapping.LinkSpec)
            assert canonical_name == f"robot:franka:{spec.link}"
        else:
            assert isinstance(spec, robot_mapping.ObjectSpec)
            assert canonical_name == f"dynamic:{spec.name}"
    # Statics carry no id and never join the state stream, so "table" must be absent in any form.
    assert not any(isinstance(spec, robot_mapping.ObjectSpec) and spec.name == "table" for spec, _, _ in entries)
    assert "dynamic:table" not in {canonical_name for _, canonical_name, _ in entries}


def test_rejects_unknown_shape(tmp_path):
    def set_sphere(data: dict) -> None:
        data["dynamic_objects"][0]["shape"] = "sphere"

    path = _write_mutated_example(tmp_path, set_sphere)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("dynamic_objects[0].shape")):
        robot_mapping.load(path)


def test_rejects_bad_sizes_and_colors(tmp_path):
    def set_negative_size(data: dict) -> None:
        data["robots"][0]["links"][0]["size"] = [0.12, -0.4, 0.14]

    path = _write_mutated_example(tmp_path, set_negative_size)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("robots[0].links[0].size")):
        robot_mapping.load(path)

    def set_two_component_size(data: dict) -> None:
        data["dynamic_objects"][1]["size"] = [0.06, 0.06]

    path = _write_mutated_example(tmp_path, set_two_component_size)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("dynamic_objects[1].size")):
        robot_mapping.load(path)

    def set_oversized_color(data: dict) -> None:
        data["static_objects"][0]["color"] = [0.55, 1.7, 0.25]

    path = _write_mutated_example(tmp_path, set_oversized_color)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("static_objects[0].color")):
        robot_mapping.load(path)


def test_camera_mount_requires_existing_link(tmp_path):
    def set_unknown_mount_link(data: dict) -> None:
        data["camera_mounts"][0]["link"] = "panda_nonexistent_link"

    path = _write_mutated_example(tmp_path, set_unknown_mount_link)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("camera_mounts[0].link")):
        robot_mapping.load(path)


def test_rejects_wrong_mapping_version(tmp_path):
    def bump_version(data: dict) -> None:
        data["mapping_version"] = 3  # 1 (boxes) and 2 (meshes) are both supported

    path = _write_mutated_example(tmp_path, bump_version)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("mapping_version")):
        robot_mapping.load(path)


def test_version_gate_precedes_field_parsing(tmp_path):
    def bump_version_add_unknown_key_and_bad_shape(data: dict) -> None:
        data["mapping_version"] = 3
        data["unknown_top_level_key"] = None
        data["dynamic_objects"][0]["shape"] = "sphere"

    path = _write_mutated_example(tmp_path, bump_version_add_unknown_key_and_bad_shape)
    with pytest.raises(robot_mapping.SceneError, match="unsupported mapping schema version") as excinfo:
        robot_mapping.load(path)
    # The version gate fires alone: neither the unknown key nor the bad shape may leak into it.
    assert "unknown field" not in str(excinfo.value)
    assert "unsupported shape" not in str(excinfo.value)


def test_rejects_static_object_without_position(tmp_path):
    def drop_static_position(data: dict) -> None:
        del data["static_objects"][0]["position"]

    path = _write_mutated_example(tmp_path, drop_static_position)
    with pytest.raises(robot_mapping.SceneError, match=re.escape("static_objects[0].position")):
        robot_mapping.load(path)


def test_rejects_duplicate_canonical_names(tmp_path):
    def rename_link_to_another_link(data: dict) -> None:
        data["robots"][0]["links"][1]["link"] = "panda_link0"

    path = _write_mutated_example(tmp_path, rename_link_to_another_link)
    expected = "robots[0].links[1].link: duplicate canonical name 'robot:franka:panda_link0'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)

    def rename_dynamic_to_another_dynamic(data: dict) -> None:
        data["dynamic_objects"][1]["name"] = "cube_a"

    path = _write_mutated_example(tmp_path, rename_dynamic_to_another_dynamic)
    expected = "dynamic_objects[1].name: duplicate canonical name 'dynamic:cube_a'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)


def test_rejects_duplicate_robot_names(tmp_path):
    def duplicate_robot_under_new_links(data: dict) -> None:
        clone = json.loads(json.dumps(data["robots"][0]))
        for link in clone["links"]:
            link["link"] = f"copy_{link['link']}"
        data["robots"].append(clone)

    path = _write_mutated_example(tmp_path, duplicate_robot_under_new_links)
    expected = "robots[1].name: duplicate robot name 'franka'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)


def test_rejects_static_dynamic_name_overlap(tmp_path):
    def rename_dynamic_to_static_name(data: dict) -> None:
        data["dynamic_objects"][0]["name"] = "table"

    path = _write_mutated_example(tmp_path, rename_dynamic_to_static_name)
    expected = "dynamic_objects[0].name: object name 'table' is already used by the static object at static_objects[0]"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)


def test_rejects_colon_in_names(tmp_path):
    """The ``:`` separator joins canonical names, so every name field must reject it."""

    def colon_in_robot_name(data: dict) -> None:
        data["robots"][0]["name"] = "franka:panda"

    path = _write_mutated_example(tmp_path, colon_in_robot_name)
    expected = "robots[0].name: name 'franka:panda' must not contain ':'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)

    def colon_in_link_name(data: dict) -> None:
        data["robots"][0]["links"][0]["link"] = "panda:link0"

    path = _write_mutated_example(tmp_path, colon_in_link_name)
    expected = "robots[0].links[0].link: name 'panda:link0' must not contain ':'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)

    def colon_in_static_name(data: dict) -> None:
        data["static_objects"][0]["name"] = "table:top"

    path = _write_mutated_example(tmp_path, colon_in_static_name)
    expected = "static_objects[0].name: name 'table:top' must not contain ':'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)

    def colon_in_dynamic_name(data: dict) -> None:
        data["dynamic_objects"][0]["name"] = "cube:a"

    path = _write_mutated_example(tmp_path, colon_in_dynamic_name)
    expected = "dynamic_objects[0].name: name 'cube:a' must not contain ':'"
    with pytest.raises(robot_mapping.SceneError, match=re.escape(expected)):
        robot_mapping.load(path)
