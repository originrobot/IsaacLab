# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: omit published rigid bodies with zero authored visible geometry.

Fail-closed: bodies that own visible geometry but lack a mapped/cached product
still raise MappingError. NativeSceneBinding gathers by path, so omitting a
body cannot shift object ids relative to publication rows.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_native_scene_binding_subset_indexes_by_path_not_publication_order():
    from isaaclab_o3de.native.provider import NativeSceneBinding

    published = [
        "/World/envs/env_0/Robot/imu_link",  # omitted from objects
        "/World/envs/env_0/Robot/torso_link",
        "/World/envs/env_0/Robot/head_link",
    ]

    class _Backend:
        transform_paths = published
        transforms_timestamp = 7

    class _Provider:
        backend = _Backend()
        transform_count = len(published)

        def get_transforms(self, output, allow_passthrough=True):
            raise AssertionError("snapshot not required for index proof")

    objects = [
        {
            "path": "/World/envs/env_0/Robot/head_link",
            "visuals": [{"product": "assets/usdrouteb/g1_minimal/meshes/x.glb.azmodel"}],
        },
        {
            "path": "/World/envs/env_0/Robot/torso_link",
            "visuals": [{"product": "assets/usdrouteb/g1_minimal/meshes/y.glb.azmodel"}],
        },
    ]
    binding = NativeSceneBinding(_Provider(), objects)
    assert binding.paths == (
        "/World/envs/env_0/Robot/head_link",
        "/World/envs/env_0/Robot/torso_link",
    )
    assert "/World/envs/env_0/Robot/imu_link" not in binding.paths
    assert binding._ids["/World/envs/env_0/Robot/head_link"] == 1
    assert binding._ids["/World/envs/env_0/Robot/torso_link"] == 2
    assert binding._rows["/World/envs/env_0/Robot/imu_link"] == 0
    assert binding._rows["/World/envs/env_0/Robot/torso_link"] == 1
    assert binding._rows["/World/envs/env_0/Robot/head_link"] == 2
    # Gathering uses path->row, so skipping imu_link cannot remap torso/head rows.
    assert binding._rows[binding.paths[0]] == 2  # head still publication row 2
    assert binding._rows[binding.paths[1]] == 1  # torso still publication row 1


def test_build_auto_objects_skips_g1_imu_link_with_no_authored_visible_geometry():
    """G1_MINIMAL imu_link is a RigidBody Xform with no geometry -- must be omitted."""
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
    # Kitless CloudPC uses the asset_mirror file path (HTTPS nucleus not required).
    root.GetReferences().AddReference(g1_usd.as_posix())

    imu = stage.GetPrimAtPath("/World/envs/env_0/Robot/imu_link")
    assert imu, "G1_MINIMAL must expose /imu_link"
    assert imu.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not any(cat.visible_geometry(p) for p in Usd.PrimRange(imu, Usd.TraverseInstanceProxies()))

    bodies = [
        str(p.GetPath())
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    assert "/World/envs/env_0/Robot/imu_link" in bodies
    published = bodies[:]  # single env
    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
    objects, proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    paths_out = [o["path"] for o in objects]
    assert "/World/envs/env_0/Robot/imu_link" not in paths_out
    assert len(paths_out) == len(published) - 1
    assert set(paths_out).issubset(set(published))
    assert all(o["visuals"] for o in objects)
    binding = NativeSceneBinding(
        SimpleNamespace(
            backend=SimpleNamespace(transform_paths=published, transforms_timestamp=1),
            transform_count=len(published),
            get_transforms=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no snapshot")),
        ),
        objects,
    )
    for path in paths_out:
        assert binding._rows[path] == published.index(path)


def test_build_auto_objects_still_fails_when_visible_geometry_is_unmapped():
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    paths = resolve_paths(parse_args([]))
    catalog = cat.AssetCatalog(paths.project)

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    body = stage.DefinePrim("/World/envs/env_0/Robot/odd_link", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(body)
    mesh = UsdGeom.Mesh.Define(stage, "/World/envs/env_0/Robot/odd_link/geometry/mesh")
    mesh.GetPointsAttr().Set([(0, 0, 0), (0.13, 0, 0), (0, 0.17, 0), (0, 0, 0.19)])
    mesh.GetFaceVertexCountsAttr().Set([3, 3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])

    published = ["/World/envs/env_0/Robot/odd_link"]
    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
    with pytest.raises(cat.MappingError, match="unmapped/unsupported geometry|refusing omission"):
        cat.build_auto_objects(provider, stage, 1, paths.project, plan, catalog=catalog)
