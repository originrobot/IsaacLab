# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assemble scene mappings v2 from USD->glTF kit asset manifests (the task book's "B-mode2" step).

The kit (``usd_to_gltf.py``, ``manifest_version`` 2, currently kit ``v2.1``) writes one **asset-level** manifest per USD
asset: unique ``mesh_assets`` (identical geometry merged under one content-hashed id),
``materials``, and a flat ``visual_prims[]`` list whose entries name their rigid-body ``link`` and
carry both ``local_to_link`` and ``local_to_world``. The bridge consumes the **scene-level**
mapping v2 layout instead (:mod:`isaaclab_o3de.scene_import.robot_mapping`); this module groups
the visual prims per link, places statics in the world, and derives each mesh's
``o3de_product`` — which the kit manifest does not carry — from the folder the glb files were
copied to inside the O3DE project.

Kit v2.2 adds **scene manifests** (``manifest_version`` 3, ``kind: "scene"``, written by the kit's
``scene_to_gltf.py`` / ``export_isaaclab_scene.py`` from a composed Isaac Lab stage): procedural
geometry (``CuboidCfg``, ``MeshCuboidCfg``, ``MultiAssetSpawnerCfg``, terrain, ground plane) whose
visual prims name their ``kind`` (``dynamic``: follows a rigid body; ``static``: placed in the
world), mapping ``object`` and environment ``env``. :func:`assemble_scene_mapping` turns them
into dynamic objects (with ``env_visuals`` when environments spawned different geometry) and
statics (one per environment for env-scoped props, carrying ``env``).

Kit v2.4 copies material textures into the export's ``textures/`` folder and lists them in a
``textures`` table; material texture values are export-relative (``textures/<name>``) and are
rewritten here to project-relative paths under the asset's ``product_root`` (the export folder,
``textures/`` included, is copied there whole).

``product_root`` is the project folder the **whole export folder** was copied to (kit README:
``meshes/`` and ``textures/`` into ``Assets/UsdRouteB/<export folder>/``), so a mesh's product
keeps its ``meshes/`` folder and a texture its ``textures/`` folder below it. ``--project`` checks
every model product and texture against the O3DE project (:mod:`.project_files`) and refuses to
write a mapping whose paths the project does not have; O3DE itself only logs such a miss.

Command line::

    python -m isaaclab_o3de.scene_import.kit_manifest --scene-id cartpole \\
        --robot cartpole=manifests/cartpole.json@assets/usdrouteb/cartpole --output cartpole.json
    python -m isaaclab_o3de.scene_import.kit_manifest --scene-id lift_franka \\
        --robot robot=franka/manifest.json --scene lift_franka/manifest.json --output lift_franka.json \\
        --project D:/GitRepo/IsaacLabO3DEProject

A robot named like a scene manifest articulation (``scene.articulations[].name``, e.g. ``robot``)
takes that articulation's ``spawn_scale`` as its root scale; ``--root-scale`` overrides it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import posixpath
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from isaaclab_o3de.scene_import import project_files, robot_mapping, visual_transforms

logger = logging.getLogger(__name__)

KIT_MANIFEST_VERSION = 2
"""``manifest_version`` of the kit asset manifests (one USD asset file) this module assembles."""

KIT_SCENE_MANIFEST_VERSION = 3
"""``manifest_version`` of kit v2.2 scene manifests (procedural geometry of a composed stage)."""

SUPPORTED_KIT_MANIFEST_VERSIONS = (KIT_MANIFEST_VERSION, KIT_SCENE_MANIFEST_VERSION)

SCENE_KIND = "scene"
"""``kind`` of a scene manifest."""

IDENTITY: visual_transforms.Mat4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class KitAsset:
    """One kit asset manifest placed into a scene under a mapping name.

    Args:
        name: Robot name (for robots) or bare object name (for static/dynamic objects).
        manifest: The parsed kit asset manifest.
        product_root: Project folder the asset's whole export folder (``meshes/``, ``textures/``)
            was copied to, e.g. ``assets/usdrouteb/cartpole``; model products are lowercased
            below it the way the AssetProcessor writes them under ``Cache/pc``.
        root_to_world: Statics only: placement of the asset root in the scene (column-vector
            4x4, meters); the visuals' ``local_to_world`` is composed onto it.
        root_scale: Robots and dynamic objects only: the spawn ``scale`` of the asset root
            (``UsdFileCfg.scale``), which the asset manifest cannot know. It scales every visual
            about its body frame; it must be uniform, because a non-uniform root scale does not
            stay a per-axis scale in rotated link frames. ``None`` (the default): a robot takes
            the ``spawn_scale`` of the scene manifest articulation of the same name when one is
            set (kit v2.2+ ``scene.articulations[]``), otherwise no scale.
    """

    name: str
    manifest: dict[str, Any]
    product_root: str
    root_to_world: visual_transforms.Mat4 = field(default=IDENTITY)
    root_scale: tuple[float, float, float] | None = None


def load_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read one kit asset manifest and check its version.

    Raises:
        robot_mapping.SceneError: If the file is not a JSON object of ``manifest_version`` 2.
    """
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as error:
            raise robot_mapping.SceneError(f"{os.fspath(path)}: not valid JSON: {error}.") from error
    if not isinstance(data, dict) or data.get("manifest_version") not in SUPPORTED_KIT_MANIFEST_VERSIONS:
        version = data.get("manifest_version") if isinstance(data, dict) else None
        raise robot_mapping.SceneError(
            f"{os.fspath(path)}: expected a kit manifest with manifest_version in"
            f" {list(SUPPORTED_KIT_MANIFEST_VERSIONS)}, got {version!r}."
        )
    is_scene = data.get("kind") == SCENE_KIND
    if is_scene != (data["manifest_version"] == KIT_SCENE_MANIFEST_VERSION):
        raise robot_mapping.SceneError(
            f"{os.fspath(path)}: kind {data.get('kind')!r} does not match manifest_version {data['manifest_version']}"
            f" (scene manifests are version {KIT_SCENE_MANIFEST_VERSION}, asset manifests {KIT_MANIFEST_VERSION})."
        )
    return data


def derive_o3de_product(product_root: str, glb_file: str) -> str:
    """Derive a mesh's AssetProcessor model product from where its glb sits in the project.

    The export folder is copied whole to ``product_root``, so the glb sits at
    ``<product_root>/<glb_file>`` (``.../meshes/<hash16>.glb``). The AssetProcessor builds it into
    ``<same path>.azmodel`` under ``Cache/pc`` with a lowercased path (the format PTC-15 measured).

    Args:
        product_root: Project-relative folder the asset's export folder was copied to.
        glb_file: The kit's export-relative POSIX ``mesh_assets[].file`` (``meshes/<hash16>.glb``).

    Returns:
        The product path relative to ``Cache/pc``.

    Raises:
        robot_mapping.SceneError: If ``glb_file`` is not a relative POSIX path inside the export folder.
    """
    parts = glb_file.split("/")
    if not glb_file or "\\" in glb_file or ":" in glb_file or glb_file.startswith("/") or ".." in parts:
        raise robot_mapping.SceneError(
            f"mesh_assets[].file {glb_file!r} is not a relative POSIX path inside the export folder."
        )
    root = product_root.replace("\\", "/").strip("/")
    return posixpath.join(root, glb_file + project_files.PRODUCT_SUFFIX).lower()


DEFAULT_PRODUCT_PARENT = "assets/usdrouteb"
"""Project folder (lowercased, relative to ``Cache/pc``) the kit README copies export folders into."""


def default_product_root(manifest: dict[str, Any], manifest_path: str | os.PathLike[str]) -> str:
    """Default ``product_root`` when the command line gives none: ``assets/usdrouteb/<export folder>``.

    The glb files are copied into the project under the kit **export folder's** name (README:
    ``usd_to_gltf.py <usd> %O%\\franka``), which is not the ``asset_id`` (``franka_panda``,
    ``table_instanceable``, ``dex_cube_instanceable``). The folder name is taken from, in order:

    1. ``export_name`` (kit v2.2 writes the export folder's basename);
    2. the parent folder of a manifest still named ``manifest.json`` (an export folder as-is);
    3. the file stem otherwise (the kit's ``box_baseline/manifests/<export folder>.json`` copies).
    """
    name = manifest.get("export_name")
    if not isinstance(name, str) or not name:
        path = Path(manifest_path)
        name = path.parent.name if path.name == "manifest.json" else path.stem
    return posixpath.join(DEFAULT_PRODUCT_PARENT, name).lower()


def assemble_scene_mapping(
    scene_id: str,
    *,
    robots: Sequence[KitAsset] = (),
    static_objects: Sequence[KitAsset] = (),
    dynamic_objects: Sequence[KitAsset] = (),
    scenes: Sequence[KitAsset] = (),
    camera_mounts: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build a scene mapping v2 document from kit asset manifests.

    Robots group their visual prims by ``link`` (``local_to_link``); dynamic objects use
    ``local_to_link`` when the prim names a link and ``local_to_world`` (the asset root is the
    body frame) otherwise; statics compose ``root_to_world · local_to_world``. Mesh assets and
    materials of all manifests merge into one table each — the same id or path from two
    manifests must describe the same thing.

    ``scenes`` are kit scene manifests (``KitAsset.name`` is unused): each ``dynamic`` object
    becomes a dynamic object whose ``visuals`` are its lowest environment's, plus
    ``env_visuals`` for every environment when they are not all identical; each ``static``
    object becomes one static per environment (``<object>`` for env 0 and scene-wide props,
    ``<object>@env_<k>`` otherwise, carrying ``env``).

    Returns:
        The mapping document; :func:`robot_mapping.parse` validates it.

    Raises:
        robot_mapping.SceneError: If the manifests disagree on ``gltf_axis_conversion``, a
            robot visual names no link, or two manifests declare conflicting mesh assets or
            materials under one key.
    """
    for asset in (*robots, *static_objects, *dynamic_objects):
        if asset.manifest.get("kind") == SCENE_KIND:
            raise robot_mapping.SceneError(f"{asset.name!r}: a scene manifest must be passed as a scene, not an asset.")
    for asset in scenes:
        if asset.manifest.get("kind") != SCENE_KIND:
            raise robot_mapping.SceneError(f"{asset.name!r}: expected a scene manifest (kind {SCENE_KIND!r}).")
    every_asset = [*robots, *static_objects, *dynamic_objects, *scenes]
    if not every_asset:
        raise robot_mapping.SceneError("a scene mapping needs at least one kit asset.")
    robots = _apply_spawn_scales(robots, scenes)
    axis_conversions = {asset.manifest.get("gltf_axis_conversion") for asset in every_asset}
    if len(axis_conversions) != 1:
        raise robot_mapping.SceneError(
            f"gltf_axis_conversion: the kit manifests disagree ({sorted(map(str, axis_conversions))}); re-export"
            " every asset with one kit version."
        )
    mesh_assets: dict[str, dict[str, Any]] = {}
    materials: dict[str, Any] = {}
    for asset in every_asset:
        _merge_tables(asset, mesh_assets, materials)

    def visual_entry(prim: dict[str, Any], transform_key: str, transform: Any) -> dict[str, Any]:
        return {
            "prim_path": prim.get("prim_path"),
            "mesh_asset_id": prim["mesh_asset_id"],
            transform_key: [list(row) for row in transform],
            "material": prim.get("material"),
            "subset_materials": prim.get("subset_materials"),
        }

    def scaled(asset: KitAsset, transform: Any) -> visual_transforms.Mat4:
        sx, sy, sz = asset.root_scale or (1.0, 1.0, 1.0)
        if not (math.isclose(sx, sy) and math.isclose(sy, sz)) or sx <= 0.0:
            raise robot_mapping.SceneError(
                f"{asset.name!r}: root_scale {list(asset.root_scale)} must be uniform and positive (it scales visuals"
                " about every link frame)."
            )
        matrix = visual_transforms.as_mat4(transform)
        if sx == 1.0:
            return matrix
        return visual_transforms.matmul(
            ((sx, 0.0, 0.0, 0.0), (0.0, sx, 0.0, 0.0), (0.0, 0.0, sx, 0.0), (0.0, 0.0, 0.0, 1.0)), matrix
        )

    robot_entries = []
    for asset in robots:
        links: dict[str, list[dict[str, Any]]] = {}
        for prim in asset.manifest["visual_prims"]:
            if prim.get("link") is None:
                raise robot_mapping.SceneError(
                    f"robot {asset.name!r}: visual prim {prim.get('prim_path')!r} names no link; it cannot follow"
                    " any rigid body."
                )
            links.setdefault(prim["link"], []).append(
                visual_entry(prim, "local_to_link", scaled(asset, prim["local_to_link"]))
            )
        robot_entries.append(
            {"name": asset.name, "links": [{"link": link, "visuals": links[link]} for link in sorted(links)]}
        )
    static_entries = [
        {
            "name": asset.name,
            "visuals": [
                visual_entry(
                    prim,
                    "local_to_world",
                    visual_transforms.matmul(asset.root_to_world, visual_transforms.as_mat4(prim["local_to_world"])),
                )
                for prim in asset.manifest["visual_prims"]
            ],
        }
        for asset in static_objects
    ]
    dynamic_entries = [
        {
            "name": asset.name,
            "visuals": [
                visual_entry(
                    prim,
                    "local_to_link",
                    scaled(asset, prim["local_to_link"] if prim.get("link") is not None else prim["local_to_world"]),
                )
                for prim in asset.manifest["visual_prims"]
            ],
        }
        for asset in dynamic_objects
    ]
    for asset in scenes:
        scene_dynamics, scene_statics = _scene_objects(asset, visual_entry)
        dynamic_entries.extend(scene_dynamics)
        static_entries.extend(scene_statics)
    return {
        "mapping_version": robot_mapping.MESH_MAPPING_VERSION,
        "scene_id": scene_id,
        "units": "meters",
        "up_axis": "Z",
        "quat_order": "xyzw",
        "gltf_axis_conversion": axis_conversions.pop(),
        "mesh_id_rule": every_asset[0].manifest.get("mesh_id_rule"),
        "source": {
            "generator": "isaaclab_o3de.scene_import.kit_manifest",
            "assets": sorted({str(asset.manifest.get("asset_id")) for asset in every_asset}),
        },
        "mesh_assets": [mesh_assets[mesh_id] for mesh_id in sorted(mesh_assets)],
        "materials": {path: materials[path] for path in sorted(materials)},
        "robots": robot_entries,
        "static_objects": static_entries,
        "dynamic_objects": dynamic_entries,
        "camera_mounts": [dict(mount) for mount in camera_mounts],
    }


def _scene_objects(asset: KitAsset, visual_entry: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group a scene manifest's visual prims into mapping dynamic objects and statics."""
    dynamics: dict[str, dict[int | None, list[dict[str, Any]]]] = {}
    statics: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    static_terrains: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    for prim in asset.manifest["visual_prims"]:
        kind, name, env = prim.get("kind"), prim.get("object"), prim.get("env")
        if kind == "dynamic":
            dynamics.setdefault(name, {}).setdefault(env, []).append(
                visual_entry(prim, "local_to_link", prim["local_to_link"])
            )
        elif kind == "static":
            statics.setdefault((name, env), []).append(visual_entry(prim, "local_to_world", prim["local_to_world"]))
            if prim.get("terrain") is not None:
                static_terrains.setdefault((name, env), []).append({**prim["terrain"], "prim_path": prim["prim_path"]})
        else:
            raise robot_mapping.SceneError(
                f"scene {asset.manifest.get('asset_id')!r}: visual prim {prim.get('prim_path')!r} has kind {kind!r};"
                " expected 'dynamic' or 'static'."
            )

    materials = asset.manifest.get("materials") or {}

    def appearance(visuals: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        # What O3DE shows: prim paths are per env, and per-env material copies name per-env paths.
        def material(path: Any) -> Any:
            return json.dumps(materials.get(path, path), sort_keys=True)

        return [
            (
                visual["mesh_asset_id"],
                visual["local_to_link"],
                material(visual.get("material")),
                json.dumps({slot: material(path) for slot, path in (visual.get("subset_materials") or {}).items()}),
            )
            for visual in visuals
        ]

    def env_order(env: int | None) -> int:
        return -1 if env is None else env

    dynamic_entries = []
    for name in sorted(dynamics):
        per_env = dynamics[name]
        envs = sorted(per_env, key=env_order)
        entry: dict[str, Any] = {"name": name, "visuals": per_env[envs[0]]}
        if any(appearance(per_env[env]) != appearance(per_env[envs[0]]) for env in envs[1:]):
            if None in per_env:
                raise robot_mapping.SceneError(f"dynamic object {name!r} mixes env-scoped and scene-wide visual prims.")
            entry["env_visuals"] = {str(env): per_env[env] for env in envs}
        dynamic_entries.append(entry)
    static_entries = []
    for (name, env), visuals in sorted(statics.items(), key=lambda item: (item[0][0], env_order(item[0][1]))):
        entry = {"name": name if env in (None, 0) else f"{name}@env_{env}", "visuals": visuals}
        if env is not None:
            entry["env"] = env
        terrains = static_terrains.get((name, env), [])
        if len(terrains) > 1:
            raise robot_mapping.SceneError(
                f"static {name!r}: more than one terrain mesh; export each as its own object."
            )
        if terrains:
            entry["terrain"] = terrains[0]
        static_entries.append(entry)
    return dynamic_entries, static_entries


def _apply_spawn_scales(robots: Sequence[KitAsset], scenes: Sequence[KitAsset]) -> list[KitAsset]:
    """Give each robot without an explicit ``root_scale`` its scene articulation's ``spawn_scale``.

    Raises:
        robot_mapping.SceneError: If an articulation's ``spawn_scale`` is malformed or non-uniform,
            two scene manifests disagree on it, or no robot is named after an articulation whose
            ``spawn_scale`` is set (its visuals would silently stay unscaled).
    """
    spawn_scales: dict[str, tuple[float, float, float]] = {}
    for scene in scenes:
        for articulation in (scene.manifest.get("scene") or {}).get("articulations") or []:
            name, value = articulation.get("name"), articulation.get("spawn_scale")
            if value is None:
                continue
            if (
                not isinstance(value, list)
                or len(value) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
            ):
                raise robot_mapping.SceneError(
                    f"scene articulation {name!r}: spawn_scale must be null or three numbers, got {value!r}."
                )
            scale = (float(value[0]), float(value[1]), float(value[2]))
            if not (math.isclose(scale[0], scale[1]) and math.isclose(scale[1], scale[2])) or scale[0] <= 0.0:
                raise robot_mapping.SceneError(
                    f"scene articulation {name!r}: spawn_scale {list(scale)} is not uniform and positive. A non-uniform"
                    " root scale does not stay a per-axis scale in rotated link frames, so the mapping cannot carry it;"
                    " spawn the robot with a uniform scale."
                )
            if spawn_scales.setdefault(name, scale) != scale:
                raise robot_mapping.SceneError(
                    f"scene articulation {name!r}: the scene manifests disagree on spawn_scale"
                    f" ({list(spawn_scales[name])} vs {list(scale)})."
                )
    names = {asset.name for asset in robots}
    unmatched = sorted(name for name in spawn_scales if name not in names)
    if unmatched:
        raise robot_mapping.SceneError(
            f"scene articulation(s) {unmatched} set spawn_scale but no robot of that name was given; name the robot"
            f" after the articulation (e.g. --robot {unmatched[0]}=<manifest>) so its visuals get the spawn scale."
        )
    resolved = []
    for asset in robots:
        spawn = spawn_scales.get(asset.name)
        if asset.root_scale is None and spawn is not None:
            asset = replace(asset, root_scale=spawn)
        elif asset.root_scale is not None and spawn is not None and asset.root_scale != spawn:
            logger.warning(
                "robot %r: root_scale %s overrides the scene articulation's spawn_scale %s.",
                asset.name,
                list(asset.root_scale),
                list(spawn),
            )
        resolved.append(asset)
    return resolved


def _merge_tables(asset: KitAsset, mesh_assets: dict[str, dict[str, Any]], materials: dict[str, Any]) -> None:
    """Merge one manifest's mesh assets (with derived products) and materials (with project texture paths)."""
    for entry in asset.manifest["mesh_assets"]:
        merged = dict(entry)
        merged.setdefault("o3de_product", derive_o3de_product(asset.product_root, entry["file"]))
        previous = mesh_assets.setdefault(entry["mesh_asset_id"], merged)
        if previous != merged:
            raise robot_mapping.SceneError(
                f"mesh_assets: {entry['mesh_asset_id']!r} is declared differently by two manifests (product"
                f" {previous.get('o3de_product')!r} vs {merged.get('o3de_product')!r})."
            )
    for path, material in _project_texture_paths(asset).items():
        previous = materials.setdefault(path, material)
        if previous != material:
            raise robot_mapping.SceneError(f"materials: {path!r} is declared differently by two manifests.")


TEXTURE_DIR = "textures"
"""Folder of an export (kit v2.4+) holding its texture files; ``textures[].file`` is ``textures/<name>``."""


def project_texture_path(product_root: str, texture_file: str) -> str:
    """Project-relative path of a kit texture once its export folder is copied to ``product_root``.

    Kit v2.4 copies every resolved material texture into ``<export>/textures/`` and writes the
    material value as that export-relative POSIX path; the README copies the export folder to
    ``product_root``, so the texture lands at ``<product_root>/textures/<name>``.
    """
    return posixpath.join(product_root.replace("\\", "/").strip("/"), texture_file)


def _project_texture_paths(asset: KitAsset) -> dict[str, Any]:
    """The manifest's materials with kit texture files rewritten to project-relative paths.

    Manifests without a ``textures`` table (kit v2.3 and older) are returned unchanged: their
    texture values are the paths USD authored, carried for auditing only.

    Raises:
        robot_mapping.SceneError: If a ``textures[].file`` is not a relative ``textures/<name>``
            path, or a material names an export-relative texture the table does not list.
    """
    materials: dict[str, Any] = asset.manifest["materials"]
    table = asset.manifest.get("textures")
    if table is None:
        return materials
    files: set[str] = set()
    for entry in table:
        file = entry.get("file") if isinstance(entry, dict) else None
        if (
            not isinstance(file, str)
            or posixpath.dirname(file) != TEXTURE_DIR
            or posixpath.basename(file) in ("", ".", "..")
            or "\\" in file
            or ":" in file
        ):
            raise robot_mapping.SceneError(
                f"{asset.name!r}: textures[].file {file!r} is not a relative {TEXTURE_DIR}/<name> path; re-export"
                " with kit v2.4 or later."
            )
        files.add(file)
    for unresolved in asset.manifest.get("textures_unresolved") or ():
        logger.warning(
            "%r: texture %r was not found at export time; its material slot stays untextured.", asset.name, unresolved
        )

    def rewrite(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, str) and value.startswith(TEXTURE_DIR + "/"):
            if value not in files:
                raise robot_mapping.SceneError(
                    f"{asset.name!r}: material texture {value!r} is not listed in the manifest's textures table."
                )
            return project_texture_path(asset.product_root, value)
        return value

    return {path: rewrite(material) for path, material in materials.items()}


def project_paths(asset: KitAsset) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(models, files)`` an asset needs in the O3DE project: its model products (relative to
    ``Cache/pc``) and texture files (relative to the project), each with a label for messages."""
    models = [
        (
            f"{asset.name} mesh {entry['mesh_asset_id']}",
            entry.get("o3de_product") or derive_o3de_product(asset.product_root, entry["file"]),
        )
        for entry in asset.manifest.get("mesh_assets", ())
    ]
    files = [
        (f"{asset.name} texture", project_texture_path(asset.product_root, entry["file"]))
        for entry in asset.manifest.get("textures") or ()
        if isinstance(entry, dict) and isinstance(entry.get("file"), str)
    ]
    return models, files


def check_project(assets: Sequence[KitAsset], project: str | os.PathLike[str]) -> None:
    """Refuse assets whose model products or textures the O3DE project does not have.

    Raises:
        robot_mapping.SceneError: Naming each missing path (and where a file of that name is instead).
    """
    models: list[tuple[str, str]] = []
    files: list[tuple[str, str]] = []
    for asset in assets:
        asset_models, asset_files = project_paths(asset)
        models += asset_models
        files += asset_files
    try:
        missing = project_files.missing_project_files(project, models, files)
    except FileNotFoundError as error:
        raise robot_mapping.SceneError(str(error)) from error
    if missing:
        raise robot_mapping.SceneError(project_files.format_missing(project, missing))


def _parse_asset_argument(text: str) -> tuple[str, Path, str | None]:
    """Split ``NAME=MANIFEST[@PRODUCT_ROOT]``."""
    name, separator, rest = text.partition("=")
    if not separator or not name or not rest:
        raise argparse.ArgumentTypeError(f"expected NAME=MANIFEST[@PRODUCT_ROOT], got {text!r}")
    manifest, _, product_root = rest.partition("@")
    return name, Path(manifest), product_root or None


def _parse_scene_argument(text: str) -> tuple[Path, str | None]:
    """Split ``MANIFEST[@PRODUCT_ROOT]``."""
    manifest, _, product_root = text.partition("@")
    if not manifest:
        raise argparse.ArgumentTypeError(f"expected MANIFEST[@PRODUCT_ROOT], got {text!r}")
    return Path(manifest), product_root or None


def _parse_scale_argument(text: str) -> tuple[str, tuple[float, float, float]]:
    """Split ``NAME=S`` (uniform scale)."""
    name, separator, value = text.partition("=")
    try:
        scale = float(value)
    except ValueError:
        scale = math.nan
    if not separator or not name or not math.isfinite(scale) or scale <= 0.0:
        raise argparse.ArgumentTypeError(f"expected NAME=S with a positive scale, got {text!r}")
    return name, (scale, scale, scale)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene-id", required=True)
    for kind in ("robot", "static", "dynamic"):
        parser.add_argument(
            f"--{kind}",
            action="append",
            default=[],
            type=_parse_asset_argument,
            metavar="NAME=MANIFEST[@PRODUCT_ROOT]",
            help=f"A {kind} asset; PRODUCT_ROOT defaults to assets/usdrouteb/<export folder name>.",
        )
    parser.add_argument(
        "--scene",
        action="append",
        default=[],
        type=_parse_scene_argument,
        metavar="MANIFEST[@PRODUCT_ROOT]",
        help="A kit v2.2 scene manifest (procedural geometry); PRODUCT_ROOT as for assets.",
    )
    parser.add_argument(
        "--root-scale",
        action="append",
        default=[],
        type=_parse_scale_argument,
        metavar="NAME=S",
        help=(
            "Uniform spawn scale of a robot or dynamic asset root (UsdFileCfg.scale). A robot named like a"
            " scene articulation takes its spawn_scale by default; this overrides it."
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--project",
        type=Path,
        help=(
            "The O3DE project folder: refuse to write the mapping unless every model product and texture"
            " is there (built in Cache/pc, or its source copied to where the product root says)."
        ),
    )
    args = parser.parse_args(argv)
    scales = dict(args.root_scale)

    def kit_assets(entries: list[tuple[str, Path, str | None]]) -> list[KitAsset]:
        assets = []
        for name, manifest_path, product_root in entries:
            manifest = load_manifest(manifest_path)
            root = product_root or default_product_root(manifest, manifest_path)
            assets.append(KitAsset(name=name, manifest=manifest, product_root=root, root_scale=scales.get(name)))
        return assets

    robots = kit_assets(args.robot)
    static_objects = kit_assets(args.static)
    dynamic_objects = kit_assets(args.dynamic)
    scenes = kit_assets([("scene", path, root) for path, root in args.scene])
    data = assemble_scene_mapping(
        args.scene_id, robots=robots, static_objects=static_objects, dynamic_objects=dynamic_objects, scenes=scenes
    )
    robot_mapping.parse(data)  # fail before writing anything invalid
    if args.project is not None:
        check_project([*robots, *static_objects, *dynamic_objects, *scenes], args.project)
    else:
        logger.warning(
            "No --project given: the model products and textures are not checked against the O3DE project;"
            " a wrong product root only shows in O3DE's log."
        )
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(data['mesh_assets'])} mesh asset(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
