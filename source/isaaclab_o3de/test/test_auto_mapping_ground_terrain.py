# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: auto-mapping must bind static GroundPlane / terrain meshes.

Ground and generated terrain live under ``/World/ground`` and are not Newton
published bodies. NativeSceneBinding must accept those spawn-once visuals
without requiring a provider transform row.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch  # noqa: F401  Windows: torch before pxr
import warp as wp

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

PLANE_POINTS = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0)]
PLANE_COUNTS = [4]
PLANE_INDICES = [0, 1, 3, 2]
GROUND_PLANE_USDA = Path(
    r"C:\Users\cloud.jin\Workspace\tmp\https\omniverse-content-production.s3-us-west-2.amazonaws.com"
    r"\Assets\Isaac\6.2\Isaac\IsaacLab\Environments\Grid\default_ground_plane_checker_v1"
    r"\default_ground_plane.usda"
)
TORSO = "/World/envs/env_0/Robot/torso"
GROUND = "/World/ground"
LIVE_PLANE = "/World/ground/terrain/Environment/Geometry"


def _plane_mesh(stage, path: str, scale=(100.0, 100.0, 1.0)):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(PLANE_POINTS)
    mesh.GetFaceVertexCountsAttr().Set(PLANE_COUNTS)
    mesh.GetFaceVertexIndicesAttr().Set(PLANE_INDICES)
    mesh.AddScaleOp().Set(scale)
    return mesh.GetPrim()


def _referenced_ground_plane(stage):
    from pxr import UsdGeom

    assert GROUND_PLANE_USDA.is_file(), f"missing local ground plane USDA: {GROUND_PLANE_USDA}"
    ground = stage.DefinePrim(GROUND, "Xform")
    terrain = stage.DefinePrim(f"{GROUND}/terrain", "Xform")
    terrain.GetReferences().AddReference(GROUND_PLANE_USDA.as_posix())
    prim = stage.GetPrimAtPath(LIVE_PLANE)
    assert prim and prim.IsA(UsdGeom.Mesh), f"referenced ground plane missing {LIVE_PLANE}"
    return prim


class _PublishedCpuBackend(SceneDataBackend):
    def __init__(self, paths):
        self.paths = list(paths)
        identity = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
        self.publication = SceneDataFormat.Transform()
        self.publication.transforms = wp.array(
            [identity for _ in paths], dtype=wp.transformf, device="cpu"
        )
        self.transforms_timestamp = 3

    @property
    def transforms(self):
        return self.publication

    @property
    def transform_count(self):
        return len(self.paths)

    @property
    def transform_paths(self):
        return list(self.paths)


def test_catalog_matches_live_terrain_ground_plane_identity():
    """Live Newton plane path is /World/ground/terrain/Environment/Geometry."""
    from pxr import Usd
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    catalog = cat.AssetCatalog(resolve_paths(parse_args([])).project)
    stage = Usd.Stage.CreateInMemory()
    prim = _referenced_ground_plane(stage)
    identities, _arcs = catalog.composition_identities(prim)
    assert LIVE_PLANE in identities
    started = time.perf_counter()
    matched = catalog.match(prim)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"ground plane match hung or scanned the full catalog: {elapsed:.2f}s"
    assert matched["geometry_verified"] is True
    assert matched["product"].endswith(".glb.azmodel")
    assert "2fc37aaaf426d548" in matched["product"]


def test_native_scene_binding_accepts_unpublished_static_ground():
    from isaaclab_o3de.native.provider import NativeSceneBinding

    published = [TORSO]
    provider = SceneDataProvider(_PublishedCpuBackend(published))
    objects = [
        {
            "path": TORSO,
            "visuals": [{"product": "assets/usdrouteb/ant/meshes/311a5f9478b2c1a7.glb.azmodel"}],
        },
        {
            "path": GROUND,
            "visuals": [
                {
                    "product": "assets/usdrouteb/lift_franka/meshes/2fc37aaaf426d548.glb.azmodel",
                    "scale": [100.0, 100.0, 1.0],
                }
            ],
        },
    ]
    binding = NativeSceneBinding(provider, objects)
    assert GROUND in binding.paths
    assert TORSO in binding.paths
    frame = binding.snapshot()
    assert list(frame.paths) == [TORSO]
    assert frame.ids.tolist() == [binding._ids[TORSO]]
    mixed = binding.snapshot(paths=[GROUND, TORSO])
    assert list(mixed.paths) == [TORSO]
    only_ground = binding.snapshot(paths=[GROUND])
    assert list(only_ground.paths) == []
    unpublished = NativeSceneBinding(
        provider,
        objects
        + [
            {
                "path": "/World/not_a_static_ground",
                "visuals": [{"product": "assets/usdrouteb/ant/meshes/311a5f9478b2c1a7.glb.azmodel"}],
            }
        ],
    )
    assert "/World/not_a_static_ground" in unpublished.paths
    skipped = unpublished.snapshot()
    assert "/World/not_a_static_ground" not in skipped.paths


def test_build_auto_objects_includes_static_ground_plane():
    from pxr import Usd, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.provider import NativeSceneBinding
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    paths = resolve_paths(parse_args([]))
    catalog = cat.AssetCatalog(paths.project)
    g1_usd = Path(paths.assets) / "Isaac" / "IsaacLab" / "Robots" / "Unitree" / "G1" / "g1_minimal.usd"
    assert g1_usd.is_file(), f"missing local G1 USD mirror: {g1_usd}"

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    root.GetReferences().AddReference(g1_usd.as_posix())
    _referenced_ground_plane(stage)

    bodies = [
        str(p.GetPath())
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    published = bodies[:]
    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=published), num_envs=1)
    objects, proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    by_path = {obj["path"]: obj for obj in objects}
    assert any(path.startswith("/World/envs/env_0/Robot/") for path in by_path)
    ground_objs = [
        obj
        for obj in objects
        if obj["path"] == GROUND or obj["path"].startswith(GROUND + "/")
    ]
    assert ground_objs, "static /World/ground plane was not mapped"
    scales = [visual.get("scale", [1.0, 1.0, 1.0]) for obj in ground_objs for visual in obj["visuals"]]
    assert any(scale[0] == pytest.approx(100.0) and scale[1] == pytest.approx(100.0) for scale in scales)
    proof_paths = [item["path"] for item in proof]
    assert any(path == GROUND or path.startswith(GROUND + "/") for path in proof_paths)
    binding = NativeSceneBinding(
        SceneDataProvider(_PublishedCpuBackend(published)),
        objects,
    )
    assert any(path == GROUND or path.startswith(GROUND + "/") for path in binding.paths)
    frame = binding.snapshot()
    assert GROUND not in frame.paths
    assert all(not path.startswith(GROUND + "/") for path in frame.paths)
    np.testing.assert_array_equal(frame.positions[:, 2], np.full(len(frame.paths), 0.5, dtype=np.float32))


def test_catalog_rejects_generated_terrain_when_live_point_count_differs():
    """Unseeded Rough terrain must not bind the seed-42 export, and must fail fast."""
    from pxr import Usd, UsdGeom
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    catalog = cat.AssetCatalog(resolve_paths(parse_args([])).project)
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/ground", "Xform")
    stage.DefinePrim("/World/ground/terrain", "Xform")
    mesh = UsdGeom.Mesh.Define(stage, "/World/ground/terrain/mesh")
    mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0.1), (0, 1, -0.1), (1, 1, 0.2), (0.5, 0.5, 0.3)])
    mesh.GetFaceVertexCountsAttr().Set([3, 3, 3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 1, 3, 2, 1, 4, 3])
    started = time.perf_counter()
    with pytest.raises(cat.MappingError, match="unmapped/unsupported geometry"):
        catalog.match(mesh.GetPrim())
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"mismatched generated terrain hashed large exports: {elapsed:.2f}s"
