# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: auto-mapping must keep authored visual scale.

A published rigid-body mesh is its own body. Relative-to-self transforms are
identity, so authored ``xformOp:scale`` must still reach the mapped visual.
Child visuals already keep millimetre-to-metre scale relative to their link.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

STACK_CUBE_GLB = Path(
    r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17"
    r"\Assets\UsdRouteB\stack_cube_franka\meshes\42340c561c9b5435.glb"
)
SHADOW_USD = Path(
    r"C:\Users\cloud.jin\Workspace\tmp\https\omniverse-content-production.s3-us-west-2.amazonaws.com"
    r"\Assets\Isaac\6.2\Isaac\Robots_Multiphysics\ShadowRobot\ShadowHandMultiPhysics_v0\right_hand\right_hand.usda"
)
CUBE_PATH = "/World/envs/env_0/Cube_1/Cube"
CUBE_SCALE = 0.025
SHADOW_FOREARM_MESH = "/World/envs/env_0/RightRobot/Geometry/rh_forearm/forearm_0/forearm_0"
SHADOW_FOREARM_BODY = "/World/envs/env_0/RightRobot/Geometry/rh_forearm"


def _catalog():
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    paths = resolve_paths(parse_args([]))
    return cat, cat.AssetCatalog(paths.project), paths


def _mesh_from_glb(stage, path: str, glb: Path):
    from pxr import UsdGeom
    from isaaclab_o3de.native.asset_catalog import glb_triangles

    triangles, _doc = glb_triangles(glb)
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = [tuple(float(x) for x in row) for row in triangles.reshape(-1, 3)]
    mesh.GetPointsAttr().Set(points)
    mesh.GetFaceVertexCountsAttr().Set([3] * len(triangles))
    mesh.GetFaceVertexIndicesAttr().Set(list(range(len(points))))
    return mesh


def test_published_rigid_body_mesh_keeps_authored_scale():
    from pxr import Usd, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan

    cat, catalog, paths = _catalog()
    assert STACK_CUBE_GLB.is_file(), f"missing local stack cube export: {STACK_CUBE_GLB}"

    stage = Usd.Stage.CreateInMemory()
    mesh = _mesh_from_glb(stage, CUBE_PATH, STACK_CUBE_GLB)
    mesh.AddScaleOp().Set((CUBE_SCALE, CUBE_SCALE, CUBE_SCALE))
    UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())

    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Cube_1/Cube", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=[CUBE_PATH]))
    objects, _proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    assert [o["path"] for o in objects] == [CUBE_PATH]
    visuals = objects[0]["visuals"]
    assert len(visuals) == 1
    assert visuals[0]["scale"] == pytest.approx([CUBE_SCALE, CUBE_SCALE, CUBE_SCALE])
    assert visuals[0]["position"] == pytest.approx([0.0, 0.0, 0.0])


def test_child_visual_keeps_millimetre_link_scale():
    from pxr import Usd, UsdPhysics
    from isaaclab.cloner.clone_plan import make_clone_plan

    cat, catalog, paths = _catalog()
    assert SHADOW_USD.is_file(), f"missing local Shadow USD mirror: {SHADOW_USD}"

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_0/RightRobot", "Xform")
    root.GetReferences().AddReference(SHADOW_USD.as_posix())
    root.GetVariantSet("Physics").SetVariantSelection("mujoco")
    root.GetVariantSet("Colliders").SetVariantSelection("simplified")
    bodies = [
        str(p.GetPath())
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    assert SHADOW_FOREARM_BODY in bodies
    mesh = stage.GetPrimAtPath(SHADOW_FOREARM_MESH)
    assert mesh and mesh.IsInstanceProxy()

    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/RightRobot", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=bodies))
    objects, _proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    forearm = next(o for o in objects if o["path"] == SHADOW_FOREARM_BODY)
    assert forearm["visuals"]
    for visual in forearm["visuals"]:
        assert visual["scale"] == pytest.approx([0.001, 0.001, 0.001], rel=1e-5, abs=1e-6)


def test_nonuniform_scale_component_accepts_millimetre_scale():
    source = Path(
        r"C:\Users\cloud.jin\Workspace\o3de"
        r"\Code\Framework\AzFramework\AzFramework\Components\NonUniformScaleComponent.cpp"
    ).read_text(encoding="utf-8")
    assert "MinNonUniformScale" in source
    assert "scale.GetMinElement() >= AZ::MinTransformScale" not in source
