# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless tests for the generated-terrain seed and fingerprint (kit v2.3, verifier round 3 item 1).

``data/kit_v2.3/rough_anymal.json`` is the kit v2.3 scene manifest of Isaac-Velocity-Rough-AnymalD
(4 envs, ``physics=newton_mjwarp``) exported on Windows by ``export_isaaclab_scene.py --seed 42``. Its
terrain visual prim carries ``terrain`` (seed and float32-points fingerprint); two exports gave the
same fingerprint, and a live run with ``env.seed=42`` matched it.
"""

from __future__ import annotations

import copy
import hashlib
import logging
from pathlib import Path

import isaaclab_o3de.visualizers.o3de_visualizer as o3de_visualizer
import numpy as np
import pytest
from isaaclab_o3de.scene_import import kit_manifest, robot_mapping

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

DATA_DIR = Path(__file__).parent / "data"
TERRAIN_PRIM = "/World/ground/terrain/mesh"
ROUGH_POINTS = 626417
ROUGH_SHA256 = "4cc462b75f1f9d18a341bd858826f137d4ffd8f54e66f3aa73e16d92d67d6f05"


def _document(kit: str = "kit_v2.3") -> dict:
    manifest = kit_manifest.load_manifest(DATA_DIR / kit / "rough_anymal.json")
    scene = kit_manifest.KitAsset("scene", manifest, "assets/usdrouteb/rough_anymal")
    return kit_manifest.assemble_scene_mapping("rough_anymal", scenes=[scene])


class _Attribute:
    def __init__(self, value):
        self._value = value

    def Get(self):
        return self._value


class _Prim:
    def __init__(self, points):
        self._points = points

    def IsValid(self):
        return self._points is not None

    def GetAttribute(self, name):
        return _Attribute(self._points if name == "points" else None)


class _Stage:
    """The two USD calls :func:`o3de_visualizer.terrain_points_fingerprint` makes."""

    def __init__(self, meshes: dict[str, np.ndarray]):
        self._meshes = meshes

    def GetPrimAtPath(self, path):
        return _Prim(self._meshes.get(path))


def _terrain_mapping(points: np.ndarray, seed: int = 42) -> robot_mapping.RobotMapping:
    """The rough mapping with its terrain fingerprint replaced by the one of ``points``."""
    document = _document()
    flat = np.ascontiguousarray(points, dtype="<f4")
    document["static_objects"][0]["terrain"].update(
        seed=seed, points=int(flat.shape[0]), points_sha256=hashlib.sha256(flat.tobytes()).hexdigest()
    )
    return robot_mapping.parse(document)


def test_generated_terrain_follows_the_global_numpy_seed_not_the_generator_seed():
    """The root cause: sub-terrains draw from ``np.random``, so only the environment seed fixes them."""
    from isaaclab.terrains import TerrainGenerator
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

    def fingerprint(global_seed: int, generator_seed: int | None) -> str:
        cfg = copy.deepcopy(ROUGH_TERRAINS_CFG)
        cfg.num_rows, cfg.num_cols, cfg.use_cache, cfg.curriculum, cfg.seed = 2, 2, False, False, generator_seed
        np.random.seed(global_seed)  # what configure_seed(env_cfg.seed) does before the scene is built
        vertices = np.asarray(TerrainGenerator(cfg, device="cpu").terrain_mesh.vertices, dtype="<f4")
        return hashlib.sha256(vertices.tobytes()).hexdigest()

    assert fingerprint(42, None) == fingerprint(42, None)
    assert fingerprint(42, None) != fingerprint(7, None)
    # TerrainGeneratorCfg.seed alone does not pin the terrain.
    assert fingerprint(1, 42) != fingerprint(2, 42)


def test_rough_terrain_static_carries_the_export_seed_and_mesh_fingerprint():
    manifest = kit_manifest.load_manifest(DATA_DIR / "kit_v2.3" / "rough_anymal.json")
    assert manifest["kit_version"] == "v2.3" and manifest["scene"]["seed"] == 42
    document = _document()
    (ground,) = document["static_objects"]
    assert ground["terrain"] == {
        "seed": 42,
        "points": ROUGH_POINTS,
        "points_sha256": ROUGH_SHA256,
        "prim_path": TERRAIN_PRIM,
    }
    (spec,) = robot_mapping.parse(document).static_objects
    assert spec.terrain == robot_mapping.TerrainSpec(42, TERRAIN_PRIM, ROUGH_POINTS, ROUGH_SHA256)


def test_kit_v22_terrain_has_no_fingerprint_and_is_not_checked():
    (spec,) = robot_mapping.parse(_document("kit_v2.2")).static_objects
    assert spec.terrain is None
    o3de_visualizer.check_terrains(robot_mapping.parse(_document("kit_v2.2")), stage=None)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda t: t.pop("seed"), "missing"),
        (lambda t: t.update(extra=1), "unknown"),
        (lambda t: t.update(seed=True), "expected an integer"),
        (lambda t: t.update(points="626417"), "expected an integer"),
        (lambda t: t.update(points_sha256=ROUGH_SHA256.upper()), "64 lowercase hex"),
        (lambda t: t.update(points_sha256=ROUGH_SHA256[:63]), "64 lowercase hex"),
    ],
)
def test_malformed_terrain_blocks_are_rejected(change, match):
    document = _document()
    change(document["static_objects"][0]["terrain"])
    with pytest.raises(robot_mapping.SceneError, match=match):
        robot_mapping.parse(document)


def test_terrain_on_a_dynamic_object_is_rejected():
    document = _document()
    document["dynamic_objects"].append({**copy.deepcopy(document["static_objects"][0]), "name": "moving_ground"})
    with pytest.raises(robot_mapping.SceneError, match="unknown"):
        robot_mapping.parse(document)


def test_live_terrain_matching_the_fingerprint_passes():
    points = np.arange(12, dtype=np.float64).reshape(4, 3) * 0.1  # float64 in, compared as float32
    o3de_visualizer.check_terrains(_terrain_mapping(points), _Stage({TERRAIN_PRIM: points}))


def test_live_terrain_from_another_seed_is_refused_with_the_seed_to_run():
    points = np.arange(12, dtype=np.float32).reshape(4, 3)
    other = points.copy()
    other[2, 2] += 0.01
    with pytest.raises(ValueError, match=r"seed 7 .*--seed 7 \(or the hydra override env\.seed=7\)"):
        o3de_visualizer.check_terrains(_terrain_mapping(points, seed=7), _Stage({TERRAIN_PRIM: other}))


@pytest.mark.parametrize("stage", [None, _Stage({})], ids=["no-stage", "no-terrain-prim"])
def test_uncheckable_terrain_is_an_error_by_default(stage):
    mapping = _terrain_mapping(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="strict_terrain_check=False") as error:
        o3de_visualizer.check_terrains(mapping, stage)
    assert ("no USD stage" in str(error.value)) == (stage is None)
    assert (TERRAIN_PRIM in str(error.value)) == (stage is not None)


def test_uncheckable_terrain_only_warns_when_not_strict(caplog):
    mapping = _terrain_mapping(np.zeros((3, 3), dtype=np.float32))
    with caplog.at_level(logging.WARNING, logger=o3de_visualizer.logger.name):
        o3de_visualizer.check_terrains(mapping, None, strict=False)
        o3de_visualizer.check_terrains(mapping, _Stage({}), strict=False)
    messages = [record.getMessage() for record in caplog.records]
    assert any("no USD stage" in message for message in messages)
    assert any(TERRAIN_PRIM in message and "not checked" in message for message in messages)


def test_a_mismatching_terrain_is_refused_even_when_not_strict():
    points = np.arange(12, dtype=np.float32).reshape(4, 3)
    with pytest.raises(ValueError, match="differs"):
        o3de_visualizer.check_terrains(_terrain_mapping(points), _Stage({TERRAIN_PRIM: points + 1}), strict=False)


def test_strict_terrain_check_is_on_by_default():
    from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg

    assert O3DEBackendCfg().strict_terrain_check is True


@pytest.mark.parametrize("strict", [True, False])
def test_initialize_checks_the_terrain_with_the_cfg_strictness_before_connecting(monkeypatch, strict):
    from types import SimpleNamespace

    from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg

    from isaaclab.visualizers import VisualizerCfg

    class _FakeSim:
        def __init__(self, provider):
            self._provider = provider

        def get_scene_data_provider(self):
            return self._provider

    mapping = _terrain_mapping(np.zeros((3, 3), dtype=np.float32))
    monkeypatch.setattr(o3de_visualizer, "resolve_mapping_for_scene", lambda *args: (mapping, {}, "rough"))
    monkeypatch.setattr(o3de_visualizer, "_live_stage", lambda: None)
    seen = []

    def check(mapping_arg, stage, *, strict):
        seen.append((mapping_arg, stage, strict))
        raise RuntimeError("stop before connecting")

    monkeypatch.setattr(o3de_visualizer, "check_terrains", check)
    monkeypatch.setattr(o3de_visualizer, "O3DEBridgeClient", lambda *args: pytest.fail("connected before the check"))
    visualizer = o3de_visualizer.O3DEVisualizer(
        VisualizerCfg(backend=O3DEBackendCfg(strict_terrain_check=strict))
    )
    with pytest.raises(RuntimeError, match="stop before connecting"):
        visualizer.initialize(
            _FakeSim(SimpleNamespace(num_envs=1, backend=SimpleNamespace(transform_paths=()))),
            cameras=[],
        )
    assert seen == [(mapping, None, strict)]
