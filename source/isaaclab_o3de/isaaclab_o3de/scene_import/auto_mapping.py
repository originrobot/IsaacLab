# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime scene-mapping construction for the O3DE visualizer's ``auto`` mode.

Builds a schema-v1 mapping dict from what the running scene actually publishes — the
scene data backend's transform paths (robot links and every physics body) plus the
interactive scene (terrain, visual-only spawns) — so any task works with the O3DE
viewport without a hand-authored mapping file. The dict is parsed through the same
schema validation as file mappings (:func:`robot_mapping.parse`), so ids stay
deterministic and the O3DE side stays mapping-agnostic.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path

from isaaclab_o3de.scene_import import robot_mapping

logger = logging.getLogger(__name__)
"""Module logger for the one-line diagnostics the auto builder emits as it approximates."""

_ENV_SEGMENT = re.compile(r"/env_(\d+)/")


def pin_env_paths(paths: Sequence[str]) -> list[str]:
    """Collapse multi-environment path variants to their env_0 form, keeping first-seen order."""
    pinned: list[str] = []
    seen: set[str] = set()
    for path in paths:
        collapsed = _ENV_SEGMENT.sub("/env_0/", path, count=1)
        if collapsed not in seen:
            seen.add(collapsed)
            pinned.append(collapsed)
    return pinned


def _last_segment(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _robot_prefix_for(path: str) -> str | None:
    """Robot grouping key of an env-scoped path: the path through ``/env_<N>/<RobotSeg>/``.

    Returns None for standalone bodies — paths without an env segment (scene-level bodies like
    ``/World/table``) and paths sitting directly under ``/env_<N>/`` — so they fall to the
    dynamics list instead of inventing a robot group.
    """
    match = _ENV_SEGMENT.search(path)
    if match is None:
        return None
    end = match.end()
    parts = path[end:].split("/")
    if len(parts) < 2:
        return None  # path sits directly under env_N: a standalone body, not a robot group
    return f"{path[:end]}{parts[0]}"


def group_scene_paths(pinned_paths: Sequence[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Split pinned paths into robot groups (robot name -> link paths) and standalone dynamics.

    Groups are keyed by the robot's full path prefix, not its bare name: two same-named robots
    (e.g. one per environment in unpinned input) must stay separate groups, or their merged link
    lists would collide in the canonical names ``robot:<name>:<link>`` and silently overwrite
    each other's prim-path bindings. The rename pass resolves such collisions deterministically —
    sorted prefix order, so the lowest scope keeps the clean name — with a numeric suffix.
    """
    grouped: dict[str, list[str]] = {}
    dynamics: list[str] = []
    for path in pinned_paths:
        prefix = _robot_prefix_for(path)
        if prefix is None:
            dynamics.append(path)
        else:
            grouped.setdefault(prefix, []).append(path)
    # Same-named robots would collide in canonical names; disambiguate by suffix.
    renamed: dict[str, list[str]] = {}
    for prefix in sorted(grouped):
        name = _last_segment(prefix)
        unique, counter = name, 1
        while unique in renamed:
            counter += 1
            unique = f"{name}_{counter}"
        renamed[unique] = grouped[prefix]
    return renamed, dynamics


TERRAIN_SLAB_THICKNESS = 0.2
"""Thickness of the auto-generated ground slab [m]."""

TERRAIN_TOP_Z_OFFSET = -0.005
"""Slab top sits 5 mm below ground level to avoid z-fighting with the O3DE default ground."""

DEFAULT_STATIC_SIZE = (0.5, 0.5, 0.5)
"""Placeholder size for scene entities whose extents are unknown [m]."""

TERRAIN_COLOR = (0.35, 0.30, 0.25)
"""Muted earth tone so the auto-generated slab reads as ground in the O3DE viewport."""

STATIC_OBJECT_COLOR = (0.6, 0.5, 0.4)
"""Warm tan that stands apart from the darker terrain slab while staying scene-neutral."""


def terrain_static_entry(terrain: object) -> dict | None:
    """One static-object entry approximating the scene's terrain as a ground slab.

    ``plane`` terrains have no authored extent, so the slab uses the default 60 m square;
    ``generator`` terrains size the slab from the sub-terrain grid — rows tile x and columns
    tile y in the real generator, so the footprint is size[0] × num_rows by size[1] × num_cols.
    ``usd`` terrains fall back to the default square and trimesh relief is approximated flat.
    A scene without terrain yields no entry — ``None`` is returned for a missing terrain or cfg.
    """
    cfg = getattr(terrain, "cfg", None)
    if cfg is None:
        return None
    extent_x = extent_y = 60.0
    terrain_type = getattr(cfg, "terrain_type", None)
    if terrain_type == "generator":
        generator = getattr(cfg, "terrain_generator", None)
        sub_size = getattr(generator, "size", None)
        if sub_size is not None and len(sub_size) >= 2 and min(sub_size) > 0.0:
            rows = int(getattr(generator, "num_rows", 0) or 0)
            cols = int(getattr(generator, "num_cols", 0) or 0)
            extent_x = float(sub_size[0]) * max(rows, 1)
            extent_y = float(sub_size[1]) * max(cols, 1)
        else:
            logger.info("terrain: generator size unusable; using the default 60 m slab")
    elif terrain_type == "usd":
        logger.info("terrain: usd terrain approximated as a flat %s m slab", extent_x)
    return {
        "name": "terrain",
        "shape": "box",
        "size": [extent_x, extent_y, TERRAIN_SLAB_THICKNESS],
        "color": list(TERRAIN_COLOR),
        "position": [0.0, 0.0, TERRAIN_TOP_Z_OFFSET - TERRAIN_SLAB_THICKNESS / 2.0],
    }


def scene_static_entries(scene: object, mirrored_shorts: set[str]) -> list[dict]:
    """Static entries for scene rigid objects that the backend does not already mirror.

    An entity is skipped when it would collide with a backend body: the last segment of
    its prim path, or its dict key, matches one of ``mirrored_shorts`` — the last segments
    of the backend's pinned paths, the same suffix vocabulary the resolver binds by. The
    match goes by short-name identity, not prim-path prefix, because prefix matching never
    fires at runtime: Isaac Lab leaves ``entity.cfg.prim_path`` as the template
    (``/World/envs/env_{}/table``, from ``{ENV_REGEX_NS}``), which cannot start with any
    concrete pinned prefix — yet the env_0 body it describes is already state-driven, so
    without the skip the same object would land in both lists and the schema would reject
    the bare-name overlap at parse time. Matching a scene-level body (``/World/table``)
    by prefix would instead put the bare ``/World`` in the set and over-skip every
    ``/World/...`` rigid object. The key-name check covers entities whose dict key differs
    from their path's last segment: the backend binds by path suffix while statics are
    named by key, so either match means the same object is already state-driven. Positions
    come from each entity's default root pose (env 0), falling back to the cfg's authored
    ``init_state.pos`` when the entity has no data yet. For sizes, shape-spawn authored
    extents (``spawn.size``, meters) win when present; file/mesh spawns fall back to a
    0.5 m base cube scaled by ``spawn.scale`` (multipliers); unknown spawns get the bare
    base cube.
    """
    entries: list[dict] = []
    objects = getattr(scene, "rigid_objects", None) or {}
    for name, entity in objects.items():
        cfg = getattr(entity, "cfg", None)
        prim_path = getattr(cfg, "prim_path", "") if cfg is not None else ""
        if not prim_path or _last_segment(prim_path) in mirrored_shorts:
            continue
        if str(name) in mirrored_shorts:
            # Key and path suffix disagree: the backend still binds this entity by its
            # path, so it is already state-driven even though the two names diverge.
            logger.debug("statics: skipped %r by key-name match (differs from its path suffix)", name)
            continue
        root_pose = getattr(getattr(entity, "data", None), "default_root_pose", None)
        position: list[float] = [0.0, 0.0, 0.0]
        if root_pose is not None and len(root_pose) > 0:
            position = [float(component) for component in root_pose[0][:3]]
        else:
            init_pos = getattr(getattr(cfg, "init_state", None), "pos", None)
            if init_pos is not None and len(init_pos) >= 3:
                position = [float(component) for component in init_pos[:3]]
        spawn = getattr(cfg, "spawn", None)
        spawn_size = getattr(spawn, "size", None)
        if spawn_size is not None and len(spawn_size) == 3:
            size = [float(component) for component in spawn_size]
        else:
            scale = getattr(spawn, "scale", None) or (1.0, 1.0, 1.0)
            size = [DEFAULT_STATIC_SIZE[axis] * float(scale[axis]) for axis in range(3)]
        entries.append(
            {
                "name": str(name),
                "shape": "box",
                "size": size,
                "color": list(STATIC_OBJECT_COLOR),
                "position": position,
            }
        )
    return entries


DEFAULT_LINK_SIZE = (0.1, 0.1, 0.1)
"""Placeholder size for bodies whose bounds are unavailable [m]."""

ROBOT_PALETTE = (
    (0.90, 0.20, 0.20),
    (0.20, 0.90, 0.20),
    (0.20, 0.20, 0.90),
    (0.95, 0.70, 0.10),
    (0.60, 0.20, 0.80),
    (0.20, 0.80, 0.80),
)
"""Per-robot placeholder colors, cycled; links of one robot share one color."""

DYNAMIC_OBJECT_COLOR = (0.8, 0.8, 0.8)
"""Neutral gray so standalone bodies read as generic physics props, distinct from scenery."""


def parse_mapping(data: dict) -> robot_mapping.RobotMapping:
    """Validate an auto-built dict through the shipped schema (single source of truth)."""
    return robot_mapping.parse(data)


def _size_for(path: str, bounds: dict[str, tuple[float, float, float]]) -> list[float]:
    """Body extent as a size 3-vector, falling back whole-entry when an axis is unusable.

    A missing entry, or ANY unusable axis (zero extent — Task 1's sentinel for bodies the
    backend could not measure), discards the whole entry to :data:`DEFAULT_LINK_SIZE`: a
    partial AABB is not trustworthy geometry, and mixing authored axes with per-axis
    defaults would fabricate anisotropy on what is a uniform placeholder cube. Axes that
    are known but degenerate get only the 0.02 m visibility floor — the smallest box that
    still reads as geometry in the O3DE viewport.
    """
    extent = bounds.get(path)
    if extent is None or min(extent) <= 1e-6:
        return list(DEFAULT_LINK_SIZE)
    return [max(float(component), 0.02) for component in extent]


def build_auto_mapping_dict(
    paths: Sequence[str],
    bounds: dict[str, tuple[float, float, float]],
    scene: object,
) -> tuple[dict, dict[str, str]]:
    """Build a schema-v1 mapping dict plus its canonical-name -> prim-path table.

    Args:
        paths: The backend's full transform path list (all environments).
        bounds: Per-path body extents (the caller aligns them with ``paths`` by index
            from ``backend.body_bounds``); missing or zero-extent entries (Task 1's
            sentinel for unmeasurable bodies) fall back whole-entry to
            :data:`DEFAULT_LINK_SIZE`, and known-but-degenerate axes are floored to
            0.02 m.
        scene: The interactive scene (terrain + visual-only spawns); ``None`` allowed.

    Returns:
        ``(mapping_dict, prim_paths)`` — the dict feeds :func:`parse_mapping`; the table
        binds canonical names to the exact pinned paths, so no suffix matching is needed.
    """
    pinned = pin_env_paths(paths)
    robots, dynamics = group_scene_paths(pinned)
    if not bounds:
        logger.info("auto mapping: body bounds unavailable; all objects fall back to default placeholder sizes")
    data: dict = {
        "mapping_version": robot_mapping.MAPPING_VERSION,
        "scene_id": "auto",
        "robots": [],
        "static_objects": [],
        "dynamic_objects": [],
        "camera_mounts": [],
    }
    prim_paths: dict[str, str] = {}
    for index, robot in enumerate(sorted(robots)):
        link_paths = robots[robot]
        color = list(ROBOT_PALETTE[index % len(ROBOT_PALETTE)])
        links = []
        for link_path in link_paths:
            link = _last_segment(link_path)
            links.append({"link": link, "size": _size_for(link_path, bounds), "color": color})
            prim_paths[robot_mapping.canonical_robot_link_name(robot, link)] = link_path
        data["robots"].append({"name": robot, "links": links})
    for dynamic_path in dynamics:
        name = _last_segment(dynamic_path)
        data["dynamic_objects"].append(
            {
                "name": name,
                "shape": "box",
                "size": _size_for(dynamic_path, bounds),
                "color": list(DYNAMIC_OBJECT_COLOR),
            }
        )
        prim_paths[robot_mapping.canonical_dynamic_object_name(name)] = dynamic_path
    terrain_entry = terrain_static_entry(getattr(scene, "terrain", None))
    if terrain_entry is not None:
        data["static_objects"].append(terrain_entry)
    mirrored_shorts = {_last_segment(path) for path in pinned}
    data["static_objects"].extend(scene_static_entries(scene, mirrored_shorts))
    return data, prim_paths


def _mapping_short_names(data: dict) -> set[str]:
    shorts: set[str] = set()
    robots = data.get("robots")
    for robot in robots if isinstance(robots, list) else ():
        links = robot.get("links") if isinstance(robot, dict) else None
        for link in links if isinstance(links, list) else ():
            if isinstance(link, dict) and "link" in link:
                shorts.add(link["link"])
    objects = data.get("dynamic_objects")
    for obj in objects if isinstance(objects, list) else ():
        if isinstance(obj, dict) and "name" in obj:
            shorts.add(obj["name"])
    return shorts


def match_existing_mapping(paths: Sequence[str], mappings_dir: str | os.PathLike[str]) -> str | None:
    """Pick the shipped mapping file whose state-object names the scene fully covers.

    A file matches when its short names are a subset of the scene's pinned path suffixes
    (the A1 file matches any A1 scene across task variants). The largest matching set
    wins; no partial matches are ever used — a file covering only half the scene would
    silently drop the other half. Ties break to the alphabetically first file name
    (sorted glob, strict size comparison). Corrupt files are skipped, not fatal.
    """
    scene_shorts = {_last_segment(path) for path in pin_env_paths(paths)}
    directory = Path(mappings_dir)
    if not directory.is_dir():
        return None
    best_name: str | None = None
    best_size = 0
    for file in sorted(directory.glob("*.json")):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        shorts = _mapping_short_names(data if isinstance(data, dict) else {})
        if shorts and shorts <= scene_shorts and len(shorts) > best_size:
            best_name, best_size = file.name, len(shorts)
    return best_name
