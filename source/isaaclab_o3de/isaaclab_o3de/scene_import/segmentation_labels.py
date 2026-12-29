# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bake segmentation id tables from an ``isaaclab_o3de`` robot mapping.

The tables are derived from real mapping fields (``prim_path``, ``robots[].links[].link``,
object names). This is **not** a ``UsdSemantics.LabelsAPI`` runtime and does not import USD
tags into Atom. Reserved ids follow :mod:`isaaclab.renderers.segmentation_colors`.

Colorize uses the documented official palette :func:`random_color_from_id` (deterministic
golden-ratio hash; not Python ``random`` and not a per-frame shuffle).
"""

from __future__ import annotations

from typing import Any, Iterable, Literal

from isaaclab.renderers.segmentation_colors import (
    BACKGROUND_ID,
    UNLABELLED_ID,
    random_color_from_id,
)

from isaaclab_o3de.scene_import.robot_mapping import (
    ObjectSpec,
    RobotMapping,
    canonical_dynamic_object_name,
    canonical_robot_link_name,
)

LABEL_SOURCE_KIND = "isaaclab_o3de_robot_mapping"
"""Documented origin of baked ``(type, label)`` entries."""

LABEL_SOURCE_NOT_USD_SEMANTICS_LABELS_API = True

SEMANTIC_TYPE_LINK = "link"
SEMANTIC_TYPE_NAME = "name"

SegKind = Literal["semantic_segmentation", "instance_segmentation", "instance_id_segmentation_fast"]


def _reserved_semantic_label(name: str) -> dict[str, str]:
    return {"class": name}


def _semantic_payload(semantic_type: str, label: str) -> dict[str, str]:
    return {semantic_type: label}


def iterate_mapped_visuals(mapping: RobotMapping, *, num_envs: int = 1) -> list[dict[str, Any]]:
    """Walk mapping visuals in a stable order and describe each one.

    Order: robots (mapping order) → links → visuals; then static objects; then dynamic
    objects (including ``env_visuals`` overrides). ``num_envs`` repeats robot / dynamic
    visuals per environment index ``0 .. num_envs-1``. Scene-wide statics (``env is None``)
    are emitted once (``env_index=None``); env-scoped statics only for their env.
    """
    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}")

    rows: list[dict[str, Any]] = []

    def add_visual(
        *,
        env_index: int | None,
        owner_kind: str,
        owner_name: str,
        link: str | None,
        canonical_name: str,
        visual_index: int,
        prim_path: str | None,
        mesh_asset_id: str,
        semantic_type: str,
        semantic_label: str,
    ) -> None:
        rows.append(
            {
                "env_index": env_index,
                "owner_kind": owner_kind,
                "owner_name": owner_name,
                "link": link,
                "canonical_name": canonical_name,
                "visual_index": int(visual_index),
                "prim_path": prim_path,
                "mesh_asset_id": mesh_asset_id,
                "semantic_type": semantic_type,
                "semantic_label": semantic_label,
            }
        )

    for env_index in range(num_envs):
        for robot in mapping.robots:
            for link in robot.links:
                for visual_index, visual in enumerate(link.visuals):
                    add_visual(
                        env_index=env_index,
                        owner_kind="robot_link",
                        owner_name=robot.name,
                        link=link.link,
                        canonical_name=canonical_robot_link_name(robot.name, link.link),
                        visual_index=visual_index,
                        prim_path=visual.prim_path,
                        mesh_asset_id=visual.mesh_asset_id,
                        semantic_type=SEMANTIC_TYPE_LINK,
                        semantic_label=link.link,
                    )

    for obj in mapping.static_objects:
        env_targets: Iterable[int | None]
        if obj.env is None:
            env_targets = (None,)
        else:
            if obj.env < 0 or obj.env >= num_envs:
                continue
            env_targets = (obj.env,)
        for env_index in env_targets:
            for visual_index, visual in enumerate(obj.visuals):
                add_visual(
                    env_index=env_index,
                    owner_kind="static_object",
                    owner_name=obj.name,
                    link=None,
                    canonical_name=obj.name,
                    visual_index=visual_index,
                    prim_path=visual.prim_path or (obj.terrain.prim_path if obj.terrain is not None else None),
                    mesh_asset_id=visual.mesh_asset_id,
                    semantic_type=SEMANTIC_TYPE_NAME,
                    semantic_label=obj.name,
                )

    for env_index in range(num_envs):
        for obj in mapping.dynamic_objects:
            visuals = obj.visuals_for_env(env_index)
            if visuals is None:
                visuals = obj.visuals
            for visual_index, visual in enumerate(visuals):
                add_visual(
                    env_index=env_index,
                    owner_kind="dynamic_object",
                    owner_name=obj.name,
                    link=None,
                    canonical_name=canonical_dynamic_object_name(obj.name),
                    visual_index=visual_index,
                    prim_path=visual.prim_path,
                    mesh_asset_id=visual.mesh_asset_id,
                    semantic_type=SEMANTIC_TYPE_NAME,
                    semantic_label=obj.name,
                )

    return rows


def bake_segmentation_tables(mapping: RobotMapping, *, num_envs: int = 1) -> dict[str, Any]:
    """Bake stable instance / semantic id tables from *mapping*.

    Ids ``0`` (BACKGROUND) and ``1`` (UNLABELLED) are reserved and never assigned to a
    visual. Instance ids are unique per ``(env_index, canonical_name, visual_index)``.
    Semantic ids group visuals that share the same ``(semantic_type, semantic_label)``.

    A visual without a usable ``prim_path`` still receives a semantic id from its mapping
    field, but its instance ``idToLabels`` path falls back to a documented synthetic key
    ``canonical://{canonical_name}#{visual_index}`` (still derived from mapping fields,
    not invented class names).
    """
    visuals = iterate_mapped_visuals(mapping, num_envs=num_envs)
    instance_entries: list[dict[str, Any]] = []
    semantic_key_to_id: dict[tuple[str, str], int] = {}
    semantic_entries: list[dict[str, Any]] = []
    next_instance_id = 2
    next_semantic_id = 2

    for row in visuals:
        inst_id = next_instance_id
        next_instance_id += 1
        prim_path = row["prim_path"]
        if prim_path:
            instance_label = _instance_label_for_env(prim_path, row["env_index"])
            instance_label_source = "mapping.visual.prim_path"
        else:
            instance_label = f"canonical://{row['canonical_name']}#{row['visual_index']}"
            instance_label_source = "mapping.canonical_name+visual_index"
        semantic_key = (row["semantic_type"], row["semantic_label"])
        sem_id = semantic_key_to_id.get(semantic_key)
        if sem_id is None:
            sem_id = next_semantic_id
            next_semantic_id += 1
            semantic_key_to_id[semantic_key] = sem_id
            semantic_entries.append(
                {
                    "id": sem_id,
                    "type": row["semantic_type"],
                    "label": row["semantic_label"],
                    "payload": _semantic_payload(row["semantic_type"], row["semantic_label"]),
                    "source_field": (
                        "robots[].links[].link" if row["semantic_type"] == SEMANTIC_TYPE_LINK else "objects[].name"
                    ),
                }
            )
        instance_entries.append(
            {
                "id": inst_id,
                "semantic_id": sem_id,
                "env_index": row["env_index"],
                "owner_kind": row["owner_kind"],
                "owner_name": row["owner_name"],
                "link": row["link"],
                "canonical_name": row["canonical_name"],
                "visual_index": row["visual_index"],
                "prim_path": prim_path,
                "mesh_asset_id": row["mesh_asset_id"],
                "instance_label": instance_label,
                "instance_label_source": instance_label_source,
            }
        )

    return {
        "source_kind": LABEL_SOURCE_KIND,
        "usd_semantics_labels_api": False,
        "source_note": (
            "Baked from isaaclab_o3de robot mapping fields (prim_path / link / object name). "
            "Not a UsdSemantics.LabelsAPI runtime and not a USD-to-Atom tag import."
        ),
        "scene_id": mapping.scene_id,
        "num_envs": num_envs,
        "reserved": {
            "BACKGROUND": BACKGROUND_ID,
            "UNLABELLED": UNLABELLED_ID,
        },
        "instance": instance_entries,
        "semantic": semantic_entries,
    }


def _instance_label_for_env(prim_path: str, env_index: int | None) -> str:
    if env_index is None:
        return prim_path
    # Keep the authored prim_path; when more than one env exists, suffix the env so
    # instance labels stay unique without inventing a USD stage layout.
    if env_index == 0:
        return prim_path
    return f"{prim_path}@env_{env_index}"


def color_for_id(stable_id: int) -> tuple[int, int, int, int]:
    """Return the documented official palette color for *stable_id*."""
    return random_color_from_id(int(stable_id))


def _info_key(stable_id: int, colorize: bool) -> int | tuple[int, int, int, int]:
    if colorize:
        return color_for_id(stable_id)
    return int(stable_id)


def build_camera_info(
    tables: dict[str, Any],
    kind: SegKind,
    *,
    colorize: bool,
) -> dict[str, dict]:
    """Build Replicator-shaped ``idToLabels`` / ``idToSemantics`` from a baked table.

    Colorize-off keys are stable integer ids. Colorize-on keys are ``(r, g, b, a)`` tuples
    from :func:`color_for_id`. BACKGROUND and UNLABELLED are always present.
    """
    if kind not in {
        "semantic_segmentation",
        "instance_segmentation",
        "instance_id_segmentation_fast",
    }:
        raise ValueError(f"unsupported segmentation kind: {kind!r}")

    id_to_labels: dict[Any, Any] = {}
    id_to_semantics: dict[Any, Any] = {}
    semantic_by_id = {int(entry["id"]): entry for entry in tables["semantic"]}

    if kind == "semantic_segmentation":
        id_to_labels[_info_key(BACKGROUND_ID, colorize)] = _reserved_semantic_label("BACKGROUND")
        id_to_labels[_info_key(UNLABELLED_ID, colorize)] = _reserved_semantic_label("UNLABELLED")
        for entry in tables["semantic"]:
            id_to_labels[_info_key(int(entry["id"]), colorize)] = dict(entry["payload"])
    else:
        id_to_labels[_info_key(BACKGROUND_ID, colorize)] = "BACKGROUND"
        id_to_labels[_info_key(UNLABELLED_ID, colorize)] = "UNLABELLED"
        id_to_semantics[_info_key(BACKGROUND_ID, colorize)] = _reserved_semantic_label("BACKGROUND")
        id_to_semantics[_info_key(UNLABELLED_ID, colorize)] = _reserved_semantic_label("UNLABELLED")
        for entry in tables["instance"]:
            key = _info_key(int(entry["id"]), colorize)
            id_to_labels[key] = str(entry["instance_label"])
            sem = semantic_by_id.get(int(entry["semantic_id"]))
            if sem is not None:
                id_to_semantics[key] = dict(sem["payload"])

    info: dict[str, dict] = {"idToLabels": id_to_labels}
    if kind != "semantic_segmentation":
        info["idToSemantics"] = id_to_semantics
    return info



def join_native_visual(native_path: str, visual_index: int, instance_entries: list[dict]) -> dict[str, Any] | None:
    """Join one Native Host visual to a baked instance entry.

    ``visual_index=0`` is a legal index and must not be treated as missing.

    Rules (first match wins):
    1. Native owner path is a prefix of the mapping ``prim_path``, and the
       remainder starts with ``visuals/`` (kit-relative hosts such as
       ``/cartpole/cart`` → ``/cartpole/cart/visuals/...``).
    2. Native path's final segment equals the mapping folder immediately above
       ``visuals/`` in ``prim_path`` (Lab published-body hosts such as
       ``/World/envs/env_0/Robot/cart`` → ``/cartpole/cart/visuals/...``).
    """

    path = str(native_path or "")
    wanted = int(visual_index)
    native_tail = path.rstrip("/").rsplit("/", 1)[-1] if path else ""
    for entry in instance_entries:
        raw_visual_index = entry.get("visual_index")
        if raw_visual_index is None:
            continue
        try:
            entry_visual_index = int(raw_visual_index)
        except (TypeError, ValueError):
            continue
        if entry_visual_index != wanted:
            continue
        prim = str(entry.get("prim_path") or "")
        prefix = path.rstrip("/") + "/"
        if prim.startswith(prefix) and prim[len(prefix):].startswith("visuals/"):
            return {"entry": entry, "rule": "native_owner_path_is_prefix_of_mapping_prim_path"}
        parts = [part for part in prim.split("/") if part]
        if native_tail and "visuals" in parts:
            visuals_i = parts.index("visuals")
            if visuals_i > 0 and parts[visuals_i - 1] == native_tail:
                return {"entry": entry, "rule": "native_tail_matches_mapping_link_above_visuals"}
    return None


def written_id_maps_from_native_table(
    table: dict[str, Any],
    baked: dict[str, Any],
) -> tuple[dict[int, int], dict[int, int], list[dict[str, Any]]]:
    """Build written_id -> baked instance/semantic id maps from a native object-id table."""

    written_to_instance: dict[int, int] = {}
    written_to_semantic: dict[int, int] = {}
    joins: list[dict[str, Any]] = []
    instance_entries = list(baked.get("instance") or [])
    for obj in list(table.get("objects") or []):
        for visual in list(obj.get("visuals") or []):
            raw_index = visual.get("visual_index")
            if raw_index is None:
                visual_index = 0
            else:
                visual_index = int(raw_index)
            hit = join_native_visual(str(obj.get("path") or ""), visual_index, instance_entries)
            rec = {
                "path": obj.get("path"),
                "visual_index": visual.get("visual_index"),
                "object_id": visual.get("object_id"),
                "written_id": visual.get("written_id"),
                "joined": hit is not None,
                "rule": None if hit is None else hit["rule"],
                "instance_id": None if hit is None else hit["entry"]["id"],
                "semantic_id": None if hit is None else hit["entry"]["semantic_id"],
            }
            joins.append(rec)
            if hit is not None and visual.get("written_id") is not None:
                written_to_instance[int(visual["written_id"])] = int(hit["entry"]["id"])
                written_to_semantic[int(visual["written_id"])] = int(hit["entry"]["semantic_id"])
    return written_to_instance, written_to_semantic, joins


def remap_object_ids(
    object_id_image,
    object_id_to_stable: dict[int, int],
    *,
    unknown: int = UNLABELLED_ID,
):
    """Remap a raw object-id image to stable baked ids.

    Unmapped positive object ids become *unknown* (default UNLABELLED). Non-positive
    values (clear / miss) become BACKGROUND. The input is not modified.
    """
    import numpy as np

    raw = np.asarray(object_id_image)
    out = np.empty(raw.shape, dtype=np.int32)
    # Vectorised path for the common miss value 0; remaining ids go through a dict lookup.
    zero = raw == 0
    out[zero] = BACKGROUND_ID
    nonzero = ~zero
    if not np.any(nonzero):
        return out
    flat = raw[nonzero].reshape(-1)
    mapped = np.empty(flat.shape, dtype=np.int32)
    table = {int(k): int(v) for k, v in object_id_to_stable.items()}
    for i, value in enumerate(flat.tolist()):
        mapped[i] = table.get(int(value), unknown)
    out[nonzero] = mapped.reshape(raw[nonzero].shape)
    return out


def colorize_id_image(id_image):
    """Convert a 1-channel int32 id image into 4ch uint8 using the official palette."""
    import numpy as np

    ids = np.asarray(id_image)
    if ids.ndim == 3 and ids.shape[-1] == 1:
        ids = ids[..., 0]
    unique = np.unique(ids)
    lut: dict[int, tuple[int, int, int, int]] = {int(v): color_for_id(int(v)) for v in unique.tolist()}
    color = np.zeros(ids.shape + (4,), dtype=np.uint8)
    for stable_id, rgba in lut.items():
        color[ids == stable_id] = rgba
    return color
