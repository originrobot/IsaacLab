# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Regression: catalog GLB parser accepts existing local exports larger than 64 MiB."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

GO1_TRUNK_GLB = Path(
    r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17"
    r"\Assets\UsdRouteB\unitree_go1\meshes\b844d1579892540c.glb"
)


def test_glb_triangles_accepts_existing_go1_trunk_export_over_64_mib():
    from isaaclab_o3de.native.asset_catalog import glb_triangles

    assert GO1_TRUNK_GLB.is_file(), f"missing local Go1 trunk export: {GO1_TRUNK_GLB}"
    assert GO1_TRUNK_GLB.stat().st_size > 64 * 1024 * 1024
    triangles, doc = glb_triangles(GO1_TRUNK_GLB)
    assert len(triangles) == 734330
    assert len(doc["meshes"]) == 1


def test_glb_triangles_still_rejects_non_gltf_bytes(tmp_path):
    from isaaclab_o3de.native.asset_catalog import MappingError, glb_triangles

    bogus = tmp_path / "not_a_mesh.glb"
    bogus.write_bytes(b"not-a-glb")
    with pytest.raises(MappingError, match="unsupported GLB"):
        glb_triangles(bogus)


GO1_USD = Path(
    r"C:\Users\cloud.jin\Workspace\tmp\https\omniverse-content-production.s3-us-west-2.amazonaws.com"
    r"\Assets\Isaac\6.2\Isaac\IsaacLab\Robots\Unitree\Go1\go1.usd"
)


def test_match_accepts_exported_implicit_cylinder():
    from pxr import Usd, UsdGeom

    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    catalog = cat.AssetCatalog(resolve_paths(parse_args([])).project)
    stage = Usd.Stage.CreateInMemory()
    cylinder = UsdGeom.Cylinder.Define(stage, "/go1/trunk/visuals/mesh_1")
    cylinder.GetRadiusAttr().Set(0.03500000014901161)
    cylinder.GetHeightAttr().Set(0.019999999552965164)
    cylinder.GetAxisAttr().Set("Z")
    matched = catalog.match(cylinder.GetPrim())
    assert matched["geometry_verified"] is True
    assert matched["implicit"] == "Cylinder"
    assert matched["product"].endswith(".glb.azmodel")

