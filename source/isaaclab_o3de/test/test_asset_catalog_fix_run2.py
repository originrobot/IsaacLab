# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Regression: implicit Sphere/Capsule match, shared instance-proxy identities, clone-plan gaps."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

SHADOW_USD = Path(
    r"C:\Users\cloud.jin\Workspace\tmp\https\omniverse-content-production.s3-us-west-2.amazonaws.com"
    r"\Assets\Isaac\6.2\Isaac\Robots_Multiphysics\ShadowRobot\ShadowHandMultiPhysics_v0\right_hand\right_hand.usda"
)


def _catalog():
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    return cat, cat.AssetCatalog(resolve_paths(parse_args([])).project)


def test_match_accepts_exported_implicit_sphere():
    from pxr import Usd, UsdGeom

    cat, catalog = _catalog()
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Sphere.Define(stage, "/ant/torso/visuals/torso_geom").GetPrim()
    UsdGeom.Sphere(prim).GetRadiusAttr().Set(0.25)
    matched = catalog.match(prim)
    assert matched["geometry_verified"] is True
    assert matched["implicit"] == "Sphere"
    assert matched["product"].endswith(".glb.azmodel")


def test_match_mesh_falls_back_to_catalog_digest_when_identity_misses():
    from pxr import Usd, UsdGeom

    cat, catalog = _catalog()
    unique = {}
    for record in catalog.records:
        if record["implicit"] is not None:
            continue
        glb = Path(record["glb"])
        if not glb.is_file() or glb.stat().st_size > 64 * 1024 * 1024:
            continue
        try:
            digest = catalog.geometry(record)["triangle_sha256"]
        except cat.MappingError:
            continue
        unique.setdefault(digest, []).append(record)
    record = next(rows[0] for digest, rows in unique.items() if len(rows) == 1)
    triangles = catalog.geometry(record)["triangles"]
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/unmapped/digest_probe")
    points = [tuple(float(x) for x in row) for row in triangles.reshape(-1, 3)]
    mesh.GetPointsAttr().Set(points)
    mesh.GetFaceVertexCountsAttr().Set([3] * len(triangles))
    mesh.GetFaceVertexIndicesAttr().Set(list(range(len(points))))
    matched = catalog.match(mesh.GetPrim())
    assert matched["geometry_verified"] is True
    assert matched["triangle_sha256"] == catalog.geometry(record)["triangle_sha256"]


def test_match_accepts_exported_implicit_capsule_axis_x():
    from pxr import Usd, UsdGeom

    cat, catalog = _catalog()
    stage = Usd.Stage.CreateInMemory()
    capsule = UsdGeom.Capsule.Define(stage, "/humanoid/torso/visuals/torso")
    capsule.GetRadiusAttr().Set(0.07)
    capsule.GetHeightAttr().Set(0.14)
    capsule.GetAxisAttr().Set("X")
    matched = catalog.match(capsule.GetPrim())
    assert matched["geometry_verified"] is True
    assert matched["implicit"] == "Capsule"


def test_composition_identities_recover_source_for_later_shared_instance():
    from pxr import Usd

    cat, catalog = _catalog()
    assert SHADOW_USD.is_file(), f"missing local Shadow USD mirror: {SHADOW_USD}"
    stage = Usd.Stage.CreateInMemory()
    for name in ("RightRobot", "LeftRobot"):
        prim = stage.DefinePrim(f"/World/envs/env_0/{name}", "Xform")
        prim.GetReferences().AddReference(SHADOW_USD.as_posix())
        prim.GetVariantSet("Physics").SetVariantSelection("mujoco")
        prim.GetVariantSet("Colliders").SetVariantSelection("simplified")
    mesh = stage.GetPrimAtPath("/World/envs/env_0/LeftRobot/Geometry/rh_forearm/forearm_0/forearm_0")
    assert mesh and mesh.IsInstanceProxy()
    identities, _arcs = catalog.composition_identities(mesh)
    assert "/right_shadow_hand/Geometry/rh_forearm/forearm_0/forearm_0" in identities
    matched = catalog.match(mesh)
    assert matched["geometry_verified"] is True


def test_build_auto_objects_omits_published_body_absent_from_clone_plan_and_usd():
    from pxr import Usd, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    paths = resolve_paths(parse_args([]))
    catalog = cat.AssetCatalog(paths.project)
    g1_usd = Path(paths.assets) / "Isaac" / "IsaacLab" / "Robots" / "Unitree" / "G1" / "g1_minimal.usd"
    assert g1_usd.is_file(), f"missing local G1 USD mirror: {g1_usd}"

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    root.GetReferences().AddReference(g1_usd.as_posix())
    bodies = [
        str(p.GetPath())
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    published = bodies + ["/World/envs/env_0/SpillFloor"]
    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
    objects, _proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    paths_out = [o["path"] for o in objects]
    assert "/World/envs/env_0/SpillFloor" not in paths_out
    assert set(paths_out).issubset(set(bodies))
    assert paths_out


def test_build_auto_objects_binds_newton_cable_edge_bodies_from_basis_curves():
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    paths = resolve_paths(parse_args([]))
    catalog = cat.AssetCatalog(paths.project)
    stage = Usd.Stage.CreateInMemory()
    cable = stage.DefinePrim("/World/envs/env_0/Cable", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(cable)
    stage.DefinePrim("/World/envs/env_0/Cable/geometry", "Xform")
    curve = UsdGeom.BasisCurves.Define(stage, "/World/envs/env_0/Cable/geometry/mesh")
    curve.GetPointsAttr().Set([(0.03 * i, 0.0, 0.0) for i in range(4)])
    curve.GetCurveVertexCountsAttr().Set([4])
    curve.GetWidthsAttr().Set([0.01])
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    published = [
        "/World/envs/env_0/Cable/geometry/mesh_edge_body_0",
        "/World/envs/env_0/Cable/geometry/mesh_edge_body_1",
        "/World/envs/env_0/Cable/geometry/mesh_edge_body_2",
    ]
    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Cable", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
    objects, proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    assert [o["path"] for o in objects] == published
    assert all(o["visuals"] for o in objects)
    assert all(v["geometry_verified"] for p in proof for v in p["visuals"])


KEYBOARD_STAGE = Path(
    r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17\Assets\UsdRouteB\keyboard_so101\stage.usda"
)


def test_match_accepts_keyboard_plate_visual_unit_cube():
    from pxr import Usd

    _cat, catalog = _catalog()
    assert KEYBOARD_STAGE.is_file(), f"missing keyboard scene stage: {KEYBOARD_STAGE}"
    stage = Usd.Stage.Open(str(KEYBOARD_STAGE))
    prim = stage.GetPrimAtPath("/World/envs/env_0/Keyboard/base_link/plate_visual")
    assert prim and prim.GetTypeName() == "Cube"
    matched = catalog.match(prim)
    assert matched["geometry_verified"] is True
    assert matched["implicit"] == "Cube"
    assert matched["product"].endswith(".glb.azmodel")


def test_match_accepts_keyboard_key_visual_mesh():
    from pxr import Usd

    _cat, catalog = _catalog()
    assert KEYBOARD_STAGE.is_file(), f"missing keyboard scene stage: {KEYBOARD_STAGE}"
    stage = Usd.Stage.Open(str(KEYBOARD_STAGE))
    prim = stage.GetPrimAtPath("/World/envs/env_0/Keyboard/keys/key_000/visual")
    assert prim and prim.GetTypeName() == "Mesh"
    matched = catalog.match(prim)
    assert matched["geometry_verified"] is True
    assert matched["product"].endswith(".glb.azmodel")
