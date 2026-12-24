# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Kitless: mapped link visuals must receive provider poses at visualizer init.

H1 limbs, Franka links and Shadow fingers are link-local meshes. NativeHost
spawns mapped owners at identity. If NativeO3DEVisualizer.initialize() never
submits the SceneDataProvider frame, those parts collapse onto the origin and
disappear from the first offscreen/viewport frame.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
import torch  # noqa: F401  Windows: torch before pxr
import warp as wp

from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg, VisualizerCfg
from isaaclab_o3de.native.provider import NativeSceneBinding
from isaaclab_o3de.native_context import ContextHolderKind, ContextState, O3DENativeContext
from isaaclab_o3de.visualizers.native_visualizer import NativeO3DEVisualizer
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

LIMB = "/World/envs/env_0/Robot/left_ankle_link"
TORSO = "/World/envs/env_0/Robot/torso_link"
LIMB_POSE = [0.01, 0.40, 0.14, 0.0, 0.0, 0.0, 1.0]
TORSO_POSE = [-0.17, 0.50, 1.05, 0.0, 0.0, 0.0, 1.0]


class _PublishedCpuBackend(SceneDataBackend):
    def __init__(self):
        self.paths = [LIMB, TORSO]
        self.publication = SceneDataFormat.Transform()
        self.publication.transforms = wp.array(
            [LIMB_POSE, TORSO_POSE], dtype=wp.transformf, device="cpu"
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


class _Host:
    def __init__(self) -> None:
        self.loads = 0
        self.submits: list[tuple] = []
        self.ticks = 0
        self.frame = -1
        self.count = 0

    def is_open(self) -> bool:
        return True

    def load_mapped_scene(self, text: str) -> int:
        self.loads += 1
        return 1

    def scene_ready(self) -> bool:
        return True

    def scene_generation(self) -> int:
        return 1

    def get_mapped_scene(self) -> str:
        return json.dumps(
            {
                "generation": 1,
                "objects": [
                    {"visuals": [{"model_ready": True}]},
                    {"visuals": [{"model_ready": True}]},
                ],
            }
        )

    def remote_console(self, disable: bool):
        return json.dumps({"after_enabled": False, "after_started": False})

    def update_transforms(self, frame_id, ids, positions, quaternions):
        self.submits.append(
            (
                int(frame_id),
                np.array(ids, copy=True),
                np.array(positions, copy=True),
                np.array(quaternions, copy=True),
            )
        )
        self.frame = int(frame_id)
        self.count = len(ids)
        return {"frame_id": int(frame_id), "accepted_count": len(ids)}

    def tick(self):
        self.ticks += 1

    def last_tick_receipt(self):
        return {
            "last_applied_frame_id": self.frame,
            "applied_count": self.count,
            "close_requested": False,
        }


class _Lease:
    def __init__(self, ctx: O3DENativeContext) -> None:
        self.context = ctx
        self.released = False
        self.lease_id = 1

    def close(self) -> None:
        self.released = True

    def release(self) -> None:
        self.released = True


def test_visualizer_initialize_submits_link_local_provider_poses():
    provider = SceneDataProvider(_PublishedCpuBackend())
    objects = [
        {"path": LIMB, "visuals": [{"product": "assets/usdrouteb/h1_minimal/meshes/9950b4d726406ff4.glb.azmodel"}]},
        {"path": TORSO, "visuals": [{"product": "assets/usdrouteb/h1_minimal/meshes/fd4c8247df36c306.glb.azmodel"}]},
    ]
    binding = NativeSceneBinding(provider, objects)
    host = _Host()
    ctx = O3DENativeContext()
    ctx._state = ContextState.OPEN_IDLE
    ctx._native = host
    ctx._tick_owner = ContextHolderKind.VISUALIZER

    sim = SimpleNamespace(
        get_scene_data_provider=lambda: provider,
        stage=object(),
        get_clone_plan=lambda: object(),
    )
    viz = NativeO3DEVisualizer(
        VisualizerCfg(
            backend=O3DEBackendCfg(
                mode="native",
                native_auto_mapping=True,
                native_disable_remote_console=True,
            )
        )
    )
    with (
        patch.object(O3DENativeContext, "instance", return_value=None),
        patch.object(O3DENativeContext, "acquire_lease", return_value=_Lease(ctx)),
        patch(
            "isaaclab_o3de.native.asset_catalog.build_auto_objects",
            return_value=(objects, [{"path": LIMB}, {"path": TORSO}], {}, frozenset()),
        ),
        patch(
            "isaaclab_o3de.visualizers.native_visualizer.NativeSceneBinding",
            lambda _provider, _objects: binding,
        ),
        patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=1),
    ):
        viz.initialize(sim, cameras=[PerspectiveCameraCfg()])

    assert host.submits, "initialize() must submit provider poses before the first frame"
    _frame_id, ids, positions, _quats = host.submits[0]
    by_id = {int(i): positions[n] for n, i in enumerate(ids)}
    np.testing.assert_allclose(by_id[binding._ids[LIMB]], LIMB_POSE[:3], atol=1e-5)
    np.testing.assert_allclose(by_id[binding._ids[TORSO]], TORSO_POSE[:3], atol=1e-5)
    viz.close()


TABLE_USD = (
    r"C:\Users\cloud.jin\Workspace\tmp\https"
    r"\omniverse-content-production.s3-us-west-2.amazonaws.com"
    r"\Assets\Isaac\6.2\Isaac\Props\Mounts\SeattleLabTable\table_instanceable.usd"
)
TABLE_GEOM = "/World/envs/env_0/Table/Visuals/TableGeom"
CUBE = "/World/envs/env_0/Cube_1/Cube"


class _CubeBackend(SceneDataBackend):
    paths = [CUBE]
    publication = SceneDataFormat.Transform()
    publication.transforms = wp.array(
        [[0.4, 0.0, 0.02, 0.0, 0.0, 0.0, 1.0]], dtype=wp.transformf, device="cpu"
    )
    transforms_timestamp = 1

    @property
    def transforms(self):
        return self.publication

    @property
    def transform_count(self):
        return 1

    @property
    def transform_paths(self):
        return list(self.paths)


def test_native_scene_binding_accepts_unpublished_table_visual():
    provider = SceneDataProvider(_CubeBackend())
    objects = [
        {"path": CUBE, "visuals": [{"product": "assets/usdrouteb/stack_cube_franka/meshes/42340c561c9b5435.glb.azmodel"}]},
        {
            "path": TABLE_GEOM,
            "visuals": [{"product": "assets/usdrouteb/stack_cube_bin_franka/meshes/1746ee45b46cd369.glb.azmodel"}],
        },
    ]
    binding = NativeSceneBinding(provider, objects)
    assert TABLE_GEOM in binding.paths
    frame = binding.snapshot()
    assert list(frame.paths) == [CUBE]
    assert TABLE_GEOM not in frame.paths


def test_build_auto_objects_includes_unpublished_seattle_lab_table():
    from pathlib import Path
    from pxr import Usd, UsdGeom, UsdPhysics  # noqa: F401
    from isaaclab.cloner.clone_plan import make_clone_plan
    from isaaclab_o3de.native import asset_catalog as cat
    from isaaclab_o3de.native.train_native import parse_args, resolve_paths

    assert Path(TABLE_USD).is_file(), f"missing local SeattleLabTable USD: {TABLE_USD}"
    paths = resolve_paths(parse_args([]))
    catalog = cat.AssetCatalog(paths.project)
    cube_glb = Path(paths.project) / "Assets" / "UsdRouteB" / "stack_cube_franka" / "meshes" / "42340c561c9b5435.glb"
    assert cube_glb.is_file(), f"missing local stack cube export: {cube_glb}"
    stage = Usd.Stage.CreateInMemory()
    triangles, _doc = cat.glb_triangles(cube_glb)
    cube = UsdGeom.Mesh.Define(stage, CUBE)
    points = [tuple(float(x) for x in row) for row in triangles.reshape(-1, 3)]
    cube.GetPointsAttr().Set(points)
    cube.GetFaceVertexCountsAttr().Set([3] * len(triangles))
    cube.GetFaceVertexIndicesAttr().Set(list(range(len(points))))
    cube.AddScaleOp().Set((0.025, 0.025, 0.025))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    table = stage.DefinePrim("/World/envs/env_0/Table", "Xform")
    table.GetReferences().AddReference(Path(TABLE_USD).as_posix())
    geom = stage.GetPrimAtPath(TABLE_GEOM)
    assert geom and geom.IsA(UsdGeom.Mesh), f"table visual missing {TABLE_GEOM}"

    plan = make_clone_plan(
        (SimpleNamespace(prim_path="/World/envs/env_{}/Cube_1/Cube", spawn=None),),
        world_prototypes=[(0,)],
        num_worlds=1,
        env_template="/World/envs/env_{}",
    )
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=[CUBE]), num_envs=1)
    objects, proof, _pm, _tx = cat.build_auto_objects(
        provider, stage, 1, paths.project, plan, catalog=catalog
    )
    by_path = {obj["path"]: obj for obj in objects}
    assert CUBE in by_path
    table_objs = [obj for obj in objects if "Table" in obj["path"]]
    assert table_objs, "unpublished SeattleLabTable visual was not mapped"
    proof_paths = [item["path"] for item in proof]
    assert any("Table" in path for path in proof_paths)
    binding = NativeSceneBinding(
        SceneDataProvider(_CubeBackend()),
        objects,
    )
    assert any("Table" in path for path in binding.paths)
    frame = binding.snapshot()
    assert all("Table" not in path for path in frame.paths)

