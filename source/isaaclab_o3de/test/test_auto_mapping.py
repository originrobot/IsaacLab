# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless unit tests for the O3DE auto scene-mapping builder."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from isaaclab_o3de.scene_import import auto_mapping, robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_pin_env_paths_collapses_envs_to_env_0_in_order():
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_1/Robot/trunk",
        "/World/envs/env_0/Robot/FL_hip",
        "/World/table",
    ]
    assert auto_mapping.pin_env_paths(paths) == [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_0/Robot/FL_hip",
        "/World/table",
    ]


def test_group_scene_paths_splits_robots_and_dynamics():
    robots, dynamics = auto_mapping.group_scene_paths(
        [
            "/World/envs/env_0/Robot/trunk",
            "/World/envs/env_0/Robot/FL_hip",
            "/World/table",
            "/World/envs/env_0/cube",
        ]
    )
    assert robots == {"Robot": ["/World/envs/env_0/Robot/trunk", "/World/envs/env_0/Robot/FL_hip"]}
    assert dynamics == ["/World/table", "/World/envs/env_0/cube"]


def test_group_scene_paths_env_root_paths_are_dynamics():
    # Paths directly under /env_N/ (no robot segment) must not create a fake robot named "cube".
    _, dynamics = auto_mapping.group_scene_paths(["/World/envs/env_0/cube"])
    assert dynamics == ["/World/envs/env_0/cube"]


def test_robot_name_collision_adds_suffix():
    # env_0 and env_1 both publish a robot named "Robot": they must stay separate groups —
    # merging them would collide in the canonical name "robot:Robot:trunk" and overwrite one
    # group's prim-path binding — so the second group gets a numeric suffix instead.
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_1/Robot/trunk",
        "/World/Robot/trunk",
    ]
    robots, dynamics = auto_mapping.group_scene_paths(paths)
    assert set(robots) == {"Robot", "Robot_2"}
    # Every group kept its own link set.
    assert len(robots["Robot"]) + len(robots["Robot_2"]) == 2
    # The rename assignment is deterministic: the env_0 group keeps the clean name
    # regardless of input order, and the later-sorted prefix takes the suffix.
    assert robots["Robot"] == ["/World/envs/env_0/Robot/trunk"]
    assert robots["Robot_2"] == ["/World/envs/env_1/Robot/trunk"]
    # The non-env look-alike is still a standalone dynamic, never a robot group.
    assert dynamics == ["/World/Robot/trunk"]


class _Spawn:
    def __init__(self, scale=None, size=None):
        # Real shape spawn cfgs (e.g. CuboidCfg) carry `size` in meters and have no `scale`
        # field; file/mesh spawn cfgs carry `scale` multipliers and have no `size`.
        if scale is not None:
            self.scale = scale
        if size is not None:
            self.size = size


class _EntityCfg:
    def __init__(self, prim_path, scale=None, size=None, init_state=None):
        self.prim_path = prim_path
        self.spawn = _Spawn(scale=scale, size=size)
        self.init_state = init_state


class _Entity:
    def __init__(self, cfg, data=None):
        self.cfg = cfg
        self.data = data


class _TerrainCfg:
    def __init__(self, terrain_type="plane", generator=None):
        self.terrain_type = terrain_type
        self.terrain_generator = generator


class _Terrain:
    def __init__(self, cfg):
        self.cfg = cfg


class _GeneratorCfg:
    # Mirrors the real TerrainGeneratorCfg surface: `size` is the per-sub-terrain
    # (width along x, length along y) pair in meters — not a scalar.
    def __init__(self, size=(8.0, 6.0), num_rows=5, num_cols=5):
        self.size = size
        self.num_rows = num_rows
        self.num_cols = num_cols


def test_terrain_slab_plane_defaults():
    entry = auto_mapping.terrain_static_entry(_Terrain(_TerrainCfg("plane")))
    assert entry["name"] == "terrain"
    assert entry["shape"] == "box"
    assert entry["position"][2] < 0.0  # top surface at ground level, slightly sunk
    assert entry["size"][2] == pytest.approx(0.2)
    # Plane terrains carry no authored extent: the slab spans the full default square and
    # is centered under its top at -0.005 (0.2 m thick => center at -0.105).
    assert entry["size"][0] == 60.0
    assert entry["size"][1] == 60.0
    assert entry["position"][2] == pytest.approx(-0.105)


def test_terrain_slab_generator_uses_grid_size():
    # Real TerrainGeneratorCfg.size is (width along x, length along y) of EACH sub-terrain;
    # rows tile x and columns tile y in the real generator, so the slab spans 8 m x 5 rows
    # = 40 m across x and 6 m x 5 cols = 30 m across y.
    gen = _GeneratorCfg(size=(8.0, 6.0), num_rows=5, num_cols=5)
    entry = auto_mapping.terrain_static_entry(_Terrain(_TerrainCfg("generator", gen)))
    assert entry["size"][0] == pytest.approx(40.0)
    assert entry["size"][1] == pytest.approx(30.0)
    # An asymmetric grid proves rows tile x and columns tile y — 2 rows of 12 m across x,
    # 3 columns of 8 m across y — so 12 m x 8 m sub-terrains in a 2-row x 3-col layout
    # give a 24 m x 24 m slab.
    gen = _GeneratorCfg(size=(12.0, 8.0), num_rows=2, num_cols=3)
    entry = auto_mapping.terrain_static_entry(_Terrain(_TerrainCfg("generator", gen)))
    assert entry["size"][0] == pytest.approx(24.0)
    assert entry["size"][1] == pytest.approx(24.0)


def test_terrain_slab_generator_without_size_keeps_default_square():
    # A generator cfg whose `size` is None (or missing entirely) must not crash: the slab
    # keeps the default 60 m square.
    entry = auto_mapping.terrain_static_entry(_Terrain(_TerrainCfg("generator", _GeneratorCfg(size=None))))
    assert entry["size"][0] == pytest.approx(60.0)
    assert entry["size"][1] == pytest.approx(60.0)
    entry = auto_mapping.terrain_static_entry(
        _Terrain(_TerrainCfg("generator", SimpleNamespace(num_rows=2, num_cols=3)))
    )
    assert entry["size"][0] == pytest.approx(60.0)
    assert entry["size"][1] == pytest.approx(60.0)


def test_terrain_slab_none_without_scene():
    assert auto_mapping.terrain_static_entry(None) is None


def test_scene_statics_skip_mirrored_short_names():
    scene = SimpleNamespace(
        rigid_objects={
            "table": _Entity(
                _EntityCfg("/World/table", scale=(2.0, 2.0, 1.0)),
                data=SimpleNamespace(default_root_pose=[[1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0]]),
            ),
        },
    )
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts={"table"})
    assert entries == []
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts=set())
    assert len(entries) == 1
    assert entries[0]["position"] == [1.0, 2.0, 0.5]
    # File-style spawn (scale multipliers, no authored size): the 0.5 m base cube scaled
    # by (2, 2, 1) -> a 1.0 x 1.0 x 0.5 m box.
    assert entries[0]["size"] == [1.0, 1.0, 0.5]


def test_scene_statics_do_not_overskip_on_bare_world_prefixes():
    # A scene-level backend body (/World/table) must not over-skip: with prefix matching
    # its bare /World parent dragged every /World/... rigid object into the skip; matched
    # by short name, only the same-named body is skipped and a different object survives.
    scene = SimpleNamespace(
        rigid_objects={
            "table": _Entity(
                _EntityCfg("/World/table"),
                data=SimpleNamespace(default_root_pose=[[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]]),
            ),
            "prop": _Entity(
                _EntityCfg("/World/other/prop"),
                data=SimpleNamespace(default_root_pose=[[1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0]]),
            ),
        }
    )
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts={"table"})
    assert [entry["name"] for entry in entries] == ["prop"]


def test_scene_statics_shape_spawn_size_wins_over_scale_heuristic():
    # Shape spawn cfgs (e.g. CuboidCfg) author extents in meters via `size` and carry no
    # `scale`: those meters must win over the base-cube-times-scale heuristic.
    scene = SimpleNamespace(
        rigid_objects={
            "block": _Entity(
                _EntityCfg("/World/block", size=(1.5, 0.8, 0.4)),
                data=SimpleNamespace(default_root_pose=[[3.0, -1.0, 0.2, 0.0, 0.0, 0.0, 1.0]]),
            ),
        },
    )
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts=set())
    assert len(entries) == 1
    assert entries[0]["size"] == [1.5, 0.8, 0.4]
    assert entries[0]["position"] == [3.0, -1.0, 0.2]


def test_scene_statics_position_falls_back_to_init_state_pos():
    # Real entities publish the default root pose on `entity.data` (the entity itself has
    # no `default_root_state` attribute); an entity without data must fall back to the
    # cfg's authored `init_state.pos`.
    scene = SimpleNamespace(
        rigid_objects={"crate": _Entity(_EntityCfg("/World/crate", init_state=SimpleNamespace(pos=(9.0, 8.0, 0.7))))}
    )
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts=set())
    assert len(entries) == 1
    assert entries[0]["position"] == [9.0, 8.0, 0.7]


def test_scene_statics_unknown_spawn_gets_bare_base_cube():
    # An entity whose spawn carries neither size nor scale: the bare 0.5 m base cube at
    # the origin (no data, no init_state either).
    scene = SimpleNamespace(rigid_objects={"ghost": _Entity(_EntityCfg("/World/ghost"))})
    entries = auto_mapping.scene_static_entries(scene, mirrored_shorts=set())
    assert len(entries) == 1
    assert entries[0]["size"] == [0.5, 0.5, 0.5]
    assert entries[0]["position"] == [0.0, 0.0, 0.0]


def test_build_auto_mapping_produces_valid_schema():
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_1/Robot/trunk",  # collapses away
        "/World/envs/env_0/Robot/FL_hip",
        "/World/table",
    ]
    bounds = {  # per-path body extents; env_1 duplicate mirrors env_0's
        "/World/envs/env_0/Robot/trunk": (0.26, 0.14, 0.07),
        "/World/envs/env_0/Robot/FL_hip": (0.07, 0.07, 0.06),
        "/World/envs/env_1/Robot/trunk": (0.26, 0.14, 0.07),
        "/World/table": (1.0, 2.0, 0.05),
    }
    scene = SimpleNamespace(terrain=None, rigid_objects={})
    mapping_dict, prim_paths = auto_mapping.build_auto_mapping_dict(paths, bounds, scene)
    mapping = auto_mapping.parse_mapping(mapping_dict)
    assert mapping.scene_id == "auto"
    assert prim_paths["robot:Robot:trunk"] == "/World/envs/env_0/Robot/trunk"
    assert prim_paths["dynamic:table"] == "/World/table"
    # The exact contract the visualizer consumes: every state object the schema
    # assigns an id has a bound prim path, and vice versa — no suffix matching later.
    assert set(mapping.assign_ids()) == set(prim_paths)
    assert {spec.link for spec in mapping.robots[0].links} == {"trunk", "FL_hip"}
    # table (a physics body) is state-driven, NOT a static
    assert [obj.name for obj in mapping.dynamic_objects] == ["table"]
    assert mapping.static_objects == ()


def test_build_auto_mapping_skips_template_scoped_rigid_objects():
    # Isaac Lab leaves entity cfg prim paths as templates ({ENV_REGEX_NS}); the skip must
    # still recognize that the backend already publishes the env_0 copy of the same
    # object, or the schema rejects the bare-name overlap and every manipulation task
    # dies at initialize.
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_0/table",
    ]
    entity = _Entity(
        _EntityCfg("/World/envs/env_{}/table"),
        data=SimpleNamespace(default_root_pose=[[1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0]]),
    )
    scene = SimpleNamespace(terrain=None, rigid_objects={"table": entity})
    mapping_dict, prim_paths = auto_mapping.build_auto_mapping_dict(paths, {}, scene)
    mapping = auto_mapping.parse_mapping(mapping_dict)  # must NOT raise
    assert [obj.name for obj in mapping.dynamic_objects] == ["table"]
    assert mapping.static_objects == ()


def test_build_auto_mapping_falls_back_to_default_size():
    paths = ["/World/envs/env_0/Robot/trunk"]
    scene = SimpleNamespace(terrain=_Terrain(_TerrainCfg("plane")), rigid_objects={})
    mapping_dict, prim_paths = auto_mapping.build_auto_mapping_dict(paths, {}, scene)
    mapping = auto_mapping.parse_mapping(mapping_dict)
    assert mapping.robots[0].links[0].size == (0.1, 0.1, 0.1)
    # plane terrain still contributes its slab
    assert [obj.name for obj in mapping.static_objects] == ["terrain"]


def test_build_auto_mapping_degenerate_bounds_fall_back_whole_and_floor():
    # Two more _size_for fallback cases: ANY unusable axis (Task 1's zero-extent
    # sentinel, (2.0, 0.0, 0.0)) discards the whole entry to the default cube — a
    # partial AABB is not trustworthy geometry — while known-but-degenerate axes
    # are only floored to 0.02 m ((0.26, 0.14, 0.007) -> (0.26, 0.14, 0.02)).
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_0/Robot/FL_hip",
    ]
    bounds = {
        "/World/envs/env_0/Robot/trunk": (2.0, 0.0, 0.0),
        "/World/envs/env_0/Robot/FL_hip": (0.26, 0.14, 0.007),
    }
    scene = SimpleNamespace(terrain=None, rigid_objects={})
    mapping_dict, prim_paths = auto_mapping.build_auto_mapping_dict(paths, bounds, scene)
    mapping = auto_mapping.parse_mapping(mapping_dict)
    sizes = {link.link: link.size for link in mapping.robots[0].links}
    assert sizes["trunk"] == (0.1, 0.1, 0.1)
    assert sizes["FL_hip"] == (0.26, 0.14, 0.02)


def test_build_auto_mapping_assembles_two_same_named_robots():
    # The highest-complexity assembly branch, end to end: rename -> canonical ->
    # cross-robot uniqueness -> deterministic ids. Two same-named robots in DIFFERENT
    # env scopes both survive pinning; sorted-prefix order gives "/World/envs/..."
    # the clean name and "/World/props/..." the _2 suffix (the literals below were
    # verified against the actual build output before pinning them).
    paths = [
        "/World/envs/env_0/Robot/trunk",
        "/World/envs/env_0/Robot/FL_hip",
        "/World/props/env_0/Robot/trunk",
        "/World/props/env_0/Robot/FL_hip",
    ]
    scene = SimpleNamespace(terrain=None, rigid_objects={})
    mapping_dict, prim_paths = auto_mapping.build_auto_mapping_dict(paths, {}, scene)
    mapping = auto_mapping.parse_mapping(mapping_dict)
    assert {robot.name for robot in mapping.robots} == {"Robot", "Robot_2"}
    assert set(mapping.assign_ids()) == set(prim_paths)
    assert set(prim_paths) == {
        "robot:Robot:trunk",
        "robot:Robot:FL_hip",
        "robot:Robot_2:trunk",
        "robot:Robot_2:FL_hip",
    }
    assert prim_paths["robot:Robot:trunk"] == "/World/envs/env_0/Robot/trunk"
    assert prim_paths["robot:Robot_2:trunk"] == "/World/props/env_0/Robot/trunk"


def test_match_existing_mapping_prefers_exact_subset(tmp_path):
    (tmp_path / "a1_locomotion.json").write_text(
        json.dumps(
            {
                "robots": [{"name": "a1", "links": [{"link": "trunk", "size": [1, 1, 1], "color": [0, 0, 0]}]}],
                "static_objects": [],
                "dynamic_objects": [],
                "camera_mounts": [],
            }
        )
    )
    (tmp_path / "partial.json").write_text(
        json.dumps(
            {
                "robots": [
                    {
                        "name": "x",
                        "links": [
                            {"link": "trunk", "size": [1, 1, 1], "color": [0, 0, 0]},
                            {"link": "not_in_scene", "size": [1, 1, 1], "color": [0, 0, 0]},
                        ],
                    }
                ],
                "static_objects": [],
                "dynamic_objects": [],
                "camera_mounts": [],
            }
        )
    )
    paths = ["/World/envs/env_0/Robot/trunk"]
    assert auto_mapping.match_existing_mapping(paths, tmp_path) == "a1_locomotion.json"


def test_match_existing_mapping_none_when_no_subset(tmp_path):
    (tmp_path / "franka_table.json").write_text(
        json.dumps(
            {
                "robots": [
                    {"name": "franka", "links": [{"link": "panda_link0", "size": [1, 1, 1], "color": [0, 0, 0]}]}
                ],
                "static_objects": [],
                "dynamic_objects": [],
                "camera_mounts": [],
            }
        )
    )
    assert auto_mapping.match_existing_mapping(["/World/envs/env_0/Robot/trunk"], tmp_path) is None


def test_match_existing_mapping_empty_dir(tmp_path):
    assert auto_mapping.match_existing_mapping(["/World/a"], tmp_path) is None


def test_match_existing_mapping_pins_the_shipped_a1_contract():
    # The shipped a1_locomotion.json must keep matching a scene that publishes the A1
    # body names, and the shipped franka_table.json must not match an A1 scene — a
    # hand edit that renames a link would silently drop A1 scenes to auto-built
    # placeholders; this pins that contract.
    mappings_dir = Path(robot_mapping.__file__).parent / "mappings"
    a1_links = json.loads((mappings_dir / "a1_locomotion.json").read_text(encoding="utf-8"))
    link_names = [link["link"] for link in a1_links["robots"][0]["links"]]
    paths = [f"/World/envs/env_0/Robot/{link}" for link in link_names]
    assert auto_mapping.match_existing_mapping(paths, mappings_dir) == "a1_locomotion.json"


def test_match_existing_mapping_skips_structurally_malformed_files(tmp_path):
    (tmp_path / "aaa_good.json").write_text(
        json.dumps(
            {
                "robots": [{"name": "a1", "links": [{"link": "trunk", "size": [1, 1, 1], "color": [0, 0, 0]}]}],
                "static_objects": [],
                "dynamic_objects": [],
                "camera_mounts": [],
            }
        )
    )
    # Parseable but structurally malformed siblings must be skipped, never crash the match.
    (tmp_path / "zzz_broken_robots_entry.json").write_text(json.dumps({"robots": [5]}))
    (tmp_path / "yyy_broken_robots_scalar.json").write_text(json.dumps({"robots": 5}))
    (tmp_path / "xxx_broken_links.json").write_text(json.dumps({"robots": [{"name": "a", "links": 3}]}))
    (tmp_path / "www_broken_dynamics.json").write_text(json.dumps({"dynamic_objects": 7}))
    assert auto_mapping.match_existing_mapping(["/World/envs/env_0/Robot/trunk"], tmp_path) == "aaa_good.json"


class _Backend:
    def __init__(self, paths, bounds=None):
        self.transform_paths = list(paths)
        self.body_bounds = bounds


class _Provider:
    def __init__(self, backend, scene):
        self.backend = backend
        self._scene = scene

    def get_interactive_scene(self):
        return self._scene


def _write_mapping_file(directory, name, scene_id, links):
    (directory / name).write_text(
        json.dumps(
            {
                "mapping_version": 1,
                "scene_id": scene_id,
                "robots": [
                    {"name": "r", "links": [{"link": link, "size": [1, 1, 1], "color": [0, 0, 0]} for link in links]}
                ],
                "static_objects": [],
                "dynamic_objects": [],
                "camera_mounts": [],
            }
        )
    )


def test_resolve_auto_uses_matching_file(tmp_path):
    from isaaclab_o3de.visualizers import o3de_visualizer

    _write_mapping_file(tmp_path, "stub_scene.json", "stub_id", ["trunk"])
    provider = _Provider(_Backend(["/World/envs/env_0/Robot/trunk"]), SimpleNamespace(terrain=None, rigid_objects={}))
    mapping, prim_paths, label = o3de_visualizer.resolve_mapping_for_scene("auto", None, provider, tmp_path)
    assert label == "stub_scene.json"
    assert mapping.scene_id == "stub_id"
    assert prim_paths["robot:r:trunk"] == "/World/envs/env_0/Robot/trunk"


def test_resolve_auto_builds_when_no_file_matches(tmp_path):
    from isaaclab_o3de.visualizers import o3de_visualizer

    provider = _Provider(_Backend(["/World/envs/env_0/Robot/trunk"]), SimpleNamespace(terrain=None, rigid_objects={}))
    mapping, prim_paths, label = o3de_visualizer.resolve_mapping_for_scene("auto", None, provider, tmp_path)
    assert label == "auto"
    assert mapping.scene_id == "auto"
    assert prim_paths["robot:Robot:trunk"] == "/World/envs/env_0/Robot/trunk"


def test_resolve_explicit_file_bypasses_matching(tmp_path):
    from isaaclab_o3de.visualizers import o3de_visualizer

    _write_mapping_file(tmp_path, "explicit.json", "explicit_id", ["trunk"])
    _write_mapping_file(tmp_path, "aaa_bigger.json", "bigger_id", ["trunk", "extra_link"])
    provider = _Provider(
        _Backend(["/World/envs/env_0/Robot/trunk", "/World/envs/env_0/Robot/extra_link"]),
        SimpleNamespace(terrain=None, rigid_objects={}),
    )
    mapping, _paths, label = o3de_visualizer.resolve_mapping_for_scene("explicit.json", None, provider, tmp_path)
    assert label == "explicit.json"
    assert mapping.scene_id == "explicit_id"


def test_resolve_raises_when_backend_publishes_nothing(tmp_path):
    from isaaclab_o3de.visualizers import o3de_visualizer

    provider = _Provider(_Backend([]), SimpleNamespace(terrain=None, rigid_objects={}))
    with pytest.raises(ValueError):
        o3de_visualizer.resolve_mapping_for_scene("auto", None, provider, tmp_path)


def test_dump_mapping_round_trips_through_the_schema(tmp_path):
    # _dump_mapping's contract is a hand-tuning entry point: the dumped JSON must reload
    # through the shipped schema validator unchanged. A position-less auto dynamic omits the
    # key entirely (the schema rejects null positions, so omitting is what keeps the dump
    # reloadable), the terrain static keeps its mandatory position, and a mapping WITH a
    # camera mount survives the round trip with its mount fields intact.
    from isaaclab_o3de.visualizers import o3de_visualizer

    # An auto-built mapping straight from the resolver: the empty mappings dir matches no
    # file, so the scene auto-builds one robot link, one position-less dynamic, and one
    # positioned terrain static.
    paths = ["/World/envs/env_0/Robot/trunk", "/World/table"]
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_type="plane"))
    scene = SimpleNamespace(terrain=terrain, rigid_objects={})
    provider = _Provider(_Backend(paths), scene)
    mapping, _prim_paths, label = o3de_visualizer.resolve_mapping_for_scene("auto", None, provider, tmp_path)
    assert label == "auto"
    o3de_visualizer._dump_mapping(mapping, tmp_path, label)
    dump_path = tmp_path / "auto.json"
    dumped = json.loads(dump_path.read_text(encoding="utf-8"))
    assert dumped["dynamic_objects"][0]["name"] == "table"
    assert "position" not in dumped["dynamic_objects"][0]  # position-less dynamics omit the key
    assert "position" in dumped["static_objects"][0]  # the terrain slab keeps its authored position
    reloaded = robot_mapping.load(dump_path)  # the dump reloads schema-valid
    assert len(reloaded.robots) == len(mapping.robots)
    assert len(reloaded.static_objects) == len(mapping.static_objects)
    assert len(reloaded.dynamic_objects) == len(mapping.dynamic_objects)
    assert [robot.name for robot in reloaded.robots] == [robot.name for robot in mapping.robots]
    assert [obj.name for obj in reloaded.static_objects] == [obj.name for obj in mapping.static_objects]
    assert [obj.name for obj in reloaded.dynamic_objects] == [obj.name for obj in mapping.dynamic_objects]
    assert reloaded == mapping  # dataclass equality: the whole mapping round-trips

    # A mapping WITH a camera mount (the shipped example carries one on panda_hand): the
    # mount's link and offsets must survive the dump -> load round trip.
    file_mapping = robot_mapping.load(Path(robot_mapping.__file__).parent / "mappings" / "franka_table.json")
    assert file_mapping.camera_mounts  # the shipped example must carry the mount this test pins
    o3de_visualizer._dump_mapping(file_mapping, tmp_path, "franka_table.json")
    reloaded_file = robot_mapping.load(tmp_path / "franka_table.json")
    assert reloaded_file.camera_mounts == file_mapping.camera_mounts
    assert reloaded_file == file_mapping
