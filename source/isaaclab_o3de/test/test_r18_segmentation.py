# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""R18 / PTC-45 kitless contracts for baked segmentation labels and fail-closed kinds.

These tests do not start a real Native Host. Host live-readback of the ID pass is a
separate, process-isolated case gated by an environment variable.
"""

from __future__ import annotations

import pytest

from isaaclab.renderers import RenderBufferKind
from isaaclab.renderers.segmentation_colors import BACKGROUND_ID, UNLABELLED_ID, random_color_from_id
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg

from isaaclab_o3de.renderers import O3DERendererCfg
from isaaclab_o3de.scene_import.robot_mapping import (
    LinkSpec,
    RobotMapping,
    RobotSpec,
    VisualSpec,
    canonical_robot_link_name,
)
from isaaclab_o3de.scene_import.segmentation_labels import (
    LABEL_SOURCE_KIND,
    bake_segmentation_tables,
    build_camera_info,
    color_for_id,
    colorize_id_image,
    join_native_visual,
    remap_object_ids,
    written_id_maps_from_native_table,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_IDENTITY = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _cartpole_mapping() -> RobotMapping:
    """Minimal cartpole-like mapping with real prim_path / link fields (no LabelsAPI)."""

    def visual(prim: str) -> VisualSpec:
        return VisualSpec(mesh_asset_id="cartpole/cube", transform=_IDENTITY, prim_path=prim)

    return RobotMapping(
        mapping_version=2,
        scene_id="cartpole",
        robots=(
            RobotSpec(
                name="robot",
                links=(
                    LinkSpec(link="cart", visuals=(visual("/cartpole/cart/visuals/mesh_0"),)),
                    LinkSpec(link="pole", visuals=(visual("/cartpole/pole/visuals/mesh_0"),)),
                    LinkSpec(link="slider", visuals=(visual("/cartpole/slider/visuals/mesh_0"),)),
                ),
            ),
        ),
        static_objects=(),
        dynamic_objects=(),
        camera_mounts=(),
    )


def test_bake_uses_real_mapping_fields_not_labels_api():
    tables = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    assert tables["source_kind"] == LABEL_SOURCE_KIND
    assert tables["usd_semantics_labels_api"] is False
    assert "LabelsAPI" not in tables["source_note"] or "not" in tables["source_note"].lower()
    assert tables["reserved"]["BACKGROUND"] == BACKGROUND_ID == 0
    assert tables["reserved"]["UNLABELLED"] == UNLABELLED_ID == 1

    prims = {entry["prim_path"] for entry in tables["instance"]}
    assert prims == {
        "/cartpole/cart/visuals/mesh_0",
        "/cartpole/pole/visuals/mesh_0",
        "/cartpole/slider/visuals/mesh_0",
    }
    assert {entry["id"] for entry in tables["instance"]}.isdisjoint({BACKGROUND_ID, UNLABELLED_ID})
    links = {entry["label"] for entry in tables["semantic"]}
    assert links == {"cart", "pole", "slider"}
    assert all(entry["type"] == "link" for entry in tables["semantic"])
    assert all(entry["source_field"] == "robots[].links[].link" for entry in tables["semantic"])
    names = {entry["canonical_name"] for entry in tables["instance"]}
    assert names == {
        canonical_robot_link_name("robot", "cart"),
        canonical_robot_link_name("robot", "pole"),
        canonical_robot_link_name("robot", "slider"),
    }


def test_bake_ids_are_stable_across_calls_and_envs_unique():
    first = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    second = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    assert first["instance"] == second["instance"]
    assert first["semantic"] == second["semantic"]
    two_env = bake_segmentation_tables(_cartpole_mapping(), num_envs=2)
    inst_ids = [entry["id"] for entry in two_env["instance"]]
    assert inst_ids == sorted(inst_ids)
    assert len(inst_ids) == len(set(inst_ids)) == 6
    # Semantic groups stay shared across envs (same link label).
    assert len(two_env["semantic"]) == 3
    env0 = [e["instance_label"] for e in two_env["instance"] if e["env_index"] == 0]
    env1 = [e["instance_label"] for e in two_env["instance"] if e["env_index"] == 1]
    assert env0 == [
        "/cartpole/cart/visuals/mesh_0",
        "/cartpole/pole/visuals/mesh_0",
        "/cartpole/slider/visuals/mesh_0",
    ]
    assert env1 == [
        "/cartpole/cart/visuals/mesh_0@env_1",
        "/cartpole/pole/visuals/mesh_0@env_1",
        "/cartpole/slider/visuals/mesh_0@env_1",
    ]


def test_palette_is_official_deterministic_not_python_random():
    assert color_for_id(BACKGROUND_ID) == (0, 0, 0, 0)
    assert color_for_id(UNLABELLED_ID) == (0, 0, 0, 255)
    for stable_id in (2, 3, 7, 99, 1024):
        first = color_for_id(stable_id)
        second = color_for_id(stable_id)
        official = random_color_from_id(stable_id)
        assert first == second == official
        assert first[3] == 255
        assert first != (0, 0, 0, 0)


def test_build_info_colorize_off_uses_int_keys_and_real_labels():
    tables = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    info = build_camera_info(tables, "semantic_segmentation", colorize=False)
    labels = info["idToLabels"]
    assert labels[BACKGROUND_ID] == {"class": "BACKGROUND"}
    assert labels[UNLABELLED_ID] == {"class": "UNLABELLED"}
    by_label = {payload["link"]: key for key, payload in labels.items() if isinstance(payload, dict) and "link" in payload}
    assert set(by_label) == {"cart", "pole", "slider"}
    assert all(isinstance(key, int) for key in labels)

    inst = build_camera_info(tables, "instance_segmentation", colorize=False)
    assert inst["idToLabels"][BACKGROUND_ID] == "BACKGROUND"
    assert "/cartpole/cart/visuals/mesh_0" in inst["idToLabels"].values()
    assert "idToSemantics" in inst
    cart_id = next(e["id"] for e in tables["instance"] if e["link"] == "cart")
    assert inst["idToSemantics"][cart_id] == {"link": "cart"}


def test_build_info_colorize_on_keys_are_palette_tuples():
    tables = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    info = build_camera_info(tables, "semantic_segmentation", colorize=True)
    labels = info["idToLabels"]
    assert labels[color_for_id(BACKGROUND_ID)] == {"class": "BACKGROUND"}
    assert labels[color_for_id(UNLABELLED_ID)] == {"class": "UNLABELLED"}
    for entry in tables["semantic"]:
        assert labels[color_for_id(int(entry["id"]))] == {"link": entry["label"]}
        assert isinstance(color_for_id(int(entry["id"])), tuple)


def test_remap_and_colorize_helpers_match_table():
    import numpy as np

    tables = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    cart = next(e for e in tables["instance"] if e["link"] == "cart")
    pole = next(e for e in tables["instance"] if e["link"] == "pole")
    raw = np.array([[0, 101], [102, 101]], dtype=np.uint32)
    object_id_to_stable = {101: cart["id"], 102: pole["id"]}
    remapped = remap_object_ids(raw, object_id_to_stable)
    assert remapped.dtype == np.int32
    assert remapped[0, 0] == BACKGROUND_ID
    assert remapped[0, 1] == cart["id"]
    assert remapped[1, 0] == pole["id"]
    assert remapped[1, 1] == cart["id"]
    # Unknown positive object id becomes UNLABELLED, not a fabricated class.
    unknown = remap_object_ids(np.array([[7]], dtype=np.uint32), {})
    assert unknown[0, 0] == UNLABELLED_ID
    color = colorize_id_image(remapped)
    assert color.shape == (2, 2, 4)
    assert color.dtype == np.uint8
    assert tuple(color[0, 0]) == color_for_id(BACKGROUND_ID)
    assert tuple(color[0, 1]) == color_for_id(cart["id"])


def test_live_verified_segmentation_kinds_are_declared():
    cfg = O3DERendererCfg()
    supported = cfg.supported_output_types()
    assert RenderBufferKind.SEMANTIC_SEGMENTATION in supported
    assert RenderBufferKind.INSTANCE_SEGMENTATION in supported
    assert RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST not in supported
    # Default colorize remains on: 4ch uint8 official palette layout.
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].channels == 4
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].dtype is __import__("warp").uint8
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].channels == 4
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].dtype is __import__("warp").uint8
    camera = CameraCfg(
        prim_path="/World/camera",
        spawn=PinholeCameraCfg(),
        data_types=["semantic_segmentation"],
        renderer_cfg=O3DERendererCfg(),
    )
    camera.validate_config()
    assert camera.data_types == ["semantic_segmentation"]
    banned = CameraCfg(
        prim_path="/World/camera",
        spawn=PinholeCameraCfg(),
        data_types=["instance_id_segmentation_fast"],
        renderer_cfg=O3DERendererCfg(),
    )
    with pytest.raises(ValueError, match=r"Renderer O3DERendererCfg only supports data types") as caught:
        banned.validate_config()
    message = str(caught.value)
    assert "instance_id_segmentation_fast" in message
    assert "simple_shading_full_mdl" not in {str(k) for k in cfg.supported_output_types()}


def test_colorize_off_is_allowed_and_unverified_fields_stay_fail_closed():
    off = O3DERendererCfg(colorize_semantic_segmentation=False, colorize_instance_segmentation=False)
    supported = off.supported_output_types()
    wp = __import__("warp")
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].channels == 1
    assert supported[RenderBufferKind.SEMANTIC_SEGMENTATION].dtype is wp.int32
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].channels == 1
    assert supported[RenderBufferKind.INSTANCE_SEGMENTATION].dtype is wp.int32
    with pytest.raises(ValueError, match="semantic_filter"):
        O3DERendererCfg(semantic_filter="class:cart")
    with pytest.raises(ValueError, match="semantic_segmentation_mapping"):
        O3DERendererCfg(semantic_segmentation_mapping={"class:cube": (1, 2, 3, 4)})
    with pytest.raises(ValueError, match="colorize_instance_id_segmentation"):
        O3DERendererCfg(colorize_instance_id_segmentation=False)


def test_join_native_visual_treats_visual_index_zero_as_valid():
    tables = bake_segmentation_tables(_cartpole_mapping(), num_envs=1)
    hit = join_native_visual("/cartpole/cart", 0, tables["instance"])
    assert hit is not None
    assert hit["rule"] == "native_owner_path_is_prefix_of_mapping_prim_path"
    assert hit["entry"]["prim_path"] == "/cartpole/cart/visuals/mesh_0"
    assert join_native_visual("/cartpole/cart", 1, tables["instance"]) is None
    native_table = {
        "shader_written_id_rule": "object_id + 1",
        "objects": [
            {
                "path": "/cartpole/cart",
                "visuals": [{"visual_index": 0, "object_id": 0, "written_id": 1}],
            },
            {
                "path": "/cartpole/pole",
                "visuals": [{"visual_index": 0, "object_id": 1, "written_id": 2}],
            },
        ],
    }
    inst_map, sem_map, joins = written_id_maps_from_native_table(native_table, tables)
    assert inst_map[1] == next(e["id"] for e in tables["instance"] if e["link"] == "cart")
    assert inst_map[2] == next(e["id"] for e in tables["instance"] if e["link"] == "pole")
    assert sem_map[1] == next(e["id"] for e in tables["semantic"] if e["label"] == "cart")
    assert all(j["joined"] for j in joins)


def test_already_delivered_kinds_are_not_regressed():
    supported = set(O3DERendererCfg().supported_output_types())
    expected = {
        RenderBufferKind.RGB,
        RenderBufferKind.RGBA,
        RenderBufferKind.DEPTH,
        RenderBufferKind.DISTANCE_TO_IMAGE_PLANE,
        RenderBufferKind.DISTANCE_TO_CAMERA,
        RenderBufferKind.RGB_HDR,
        RenderBufferKind.SEMANTIC_SEGMENTATION,
        RenderBufferKind.INSTANCE_SEGMENTATION,
        RenderBufferKind.MOTION_VECTORS,
    }
    assert expected <= supported
    assert RenderBufferKind.INSTANCE_ID_SEGMENTATION_FAST not in supported
