# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene-mapping schemas (v1 placeholder boxes, v2 real meshes) shared by Isaac Lab and the O3DE bridge.

A mapping file describes one Isaac Lab scene in the shape the O3DE Gem can rebuild it: ``robots``
become per-link pose-driven objects, ``static_objects`` spawn once and never move, and
``dynamic_objects`` are rigid bodies driven by every state frame. The O3DE Editor is not built in
P1, so the Gem generates **placeholder box geometry** from the spawn parameters carried here
(``size``/``color``); real robot meshes are a later polish task. The mapping ships with the Python
package (``isaaclab_o3de/scene_import/mappings/``); at runtime Python loads it and sends it
**inline** inside the ``load_scene`` control message, so the O3DE project never needs a mirrored
asset directory.

This module is the validation authority for the schema — the JSON files are just carriers. Both
ends of the bridge must agree on every rule here, so, like ``bridge/protocol.py``, treat it as a
contract: loosen a rule only in sync with the Gem's C++ side, and only together with a
``mapping_version`` bump. There is no cross-version compatibility — an unknown version is
rejected before any other field is trusted.

Schema v1 field semantics (all values: meters, Z-up, quaternions in ``(x, y, z, w)`` order,
matching the bridge wire protocol):

- ``mapping_version``: must equal :data:`MAPPING_VERSION` (1) exactly.
- ``scene_id``: identifier of the mapped scene, e.g. ``"franka_table"``.
- ``robots[].name``: identifier of the robot within the mapping (P1 carries a single robot).
- ``robots[].links[].link``: rigid-body name exactly as it appears in the Isaac Lab USD — it must
  match the articulation's body name, or the state stream cannot correlate the poses.
- ``robots[].links[].size`` / ``color``: placeholder-box spawn parameters only (meters / RGB in
  [0, 1]); they never affect poses.
- ``static_objects[]``: objects spawned once at ``position`` and then never state-driven.
  ``position`` is mandatory for them — nothing else will ever place them in O3DE.
- ``dynamic_objects[]``: rigid bodies driven by every state frame. An initial ``position`` is
  optional (the state stream supersedes it). ``shape`` is currently restricted to ``"box"`` (see
  :data:`SUPPORTED_SHAPES`).
- ``camera_mounts[]``: P2 camera-extrinsics attach points. The schema carries them but the O3DE
  side does not consume them yet. ``link`` must name a link that some robot declares;
  ``offset_quat_xyzw`` only needs a non-zero length (weak normalization check).

Schema v2 (``mapping_version`` 2, the scene-level layout of the USD→O3DE task book §3.4) keeps
every v1 rule above — names, canonical names, ids, statics, camera mounts — and replaces the
placeholder boxes with real meshes exported by the USD→glTF kit (``manifest_version`` 2):

- ``gltf_axis_conversion`` (mandatory) names how the kit exported the glTF axes; see
  :data:`GLTF_AXIS_CONVERSIONS`. The v2 kit value ``"zup_to_gltf_negx_z_y__o3de_net_identity"``
  needs no correction (the O3DE glTF importer undoes the export matrix), the v1 kit value
  ``"zup_to_yup_rot_x_-90"`` needs ``Rz(180°)`` right-multiplied onto every visual, and any other
  value is rejected.
- ``mesh_assets[]``: one entry per unique geometry (``mesh_asset_id`` =
  ``<asset_id>/<content_hash[:16]>``; identical geometry is merged, so several visuals may share
  one entry) with its AssetProcessor product path ``o3de_product`` (relative to ``Cache/pc``) and
  the material slots of its primitives (``primitives[].material_slot``: ``"mesh"`` or
  ``"subset:<GeomSubset name>"``). Audit fields the kit writes are accepted and ignored.
- ``materials``: USD material path → parameters. ``base_color`` (premultiplied with
  ``base_color_tint``), ``roughness``, and ``metallic`` are applied. Authored
  ``base_color_texture`` and ``roughness_texture`` (project-relative paths) and ``uv_scale``
  (``[U, V]`` tiling constants) are stored and
  included in the visual payload; a declared path whose file is missing fails closed instead of
  emitting a color-only payload. Binding ``textureMap`` / ``useTexture`` is a later step. Every
  other key remains unparsed (kit v2.4 texture values are project-relative paths).
- ``robots[].links[]`` carry ``visuals[]`` instead of ``size``/``color``; ``dynamic_objects[]``
  and ``static_objects[]`` carry ``visuals[]`` instead of ``shape``/``size``/``color``. A visual
  names its ``mesh_asset_id``, a column-vector 4x4 ``local_to_link`` (links and dynamic objects:
  relative to the body frame) or ``local_to_world`` (statics), the ``material`` of its ``mesh``
  slot, and ``subset_materials`` (GeomSubset name → material) for ``subset:*`` slots. Transforms
  may carry non-uniform scale (``T·R·S``); shear and mirroring are rejected because the O3DE
  side composes an entity transform with a per-axis non-uniform scale.
- Per-environment variation (optional, still ``mapping_version`` 2; the ``load_scene`` payload is
  unchanged because every object already carries its own visuals): a dynamic object may carry
  ``env_visuals`` (environment index as a decimal string → that environment's ``visuals``) when
  environments spawned different geometry (``MultiAssetSpawnerCfg``); environments it does not
  list use ``visuals``. A static object may carry ``env`` (environment index): it is spawned only
  when that environment is mirrored.
- Generated terrain (optional, kit v2.3): a static object may carry ``terrain``
  (``seed``, ``prim_path``, ``points``, ``points_sha256``): the environment seed its terrain mesh was
  exported with and a fingerprint of the mesh-local float32 points of ``prim_path``. Isaac Lab draws
  generated terrain from NumPy's global random state, so the visualizer compares the live mesh with
  the fingerprint and refuses to mirror a terrain the robots do not walk on.

Deterministic id assignment — the rule both ends must reproduce exactly
(:meth:`RobotMapping.assign_ids`):

- State-driven objects get canonical names: robot links ``"robot:<robot-name>:<link-name>"`` and
  dynamic objects ``"dynamic:<object-name>"`` (built by :func:`canonical_robot_link_name` and
  :func:`canonical_dynamic_object_name`).
- Ids are **not** stored in the JSON. They are recomputed on every load: all canonical names are
  sorted by ascending Unicode code point (plain ``str`` comparison — Python's default sort, no
  locale, no case folding), then assigned consecutive integer ids starting at 1 in that order.
- The comparison domain must match on both sides. The C++ Gem holds the canonical names as UTF-8
  bytes and must order them with **unsigned byte comparison** (``std::string`` ``operator<`` /
  ``memcmp``); that order is exactly ascending code point order. It must **not** compare UTF-16
  code units or apply any locale collation key: surrogate pairs make UTF-16 order diverge from
  code point order for code points above U+FFFF, and locale orders disagree with both.
- Names are used **verbatim** — no trimming, no Unicode normalization — so both ends build
  byte-identical canonical names from the same JSON fields.
- The same file therefore always yields the same id table, across processes, machines, and
  runs. Static objects carry no id (they never appear in state frames); camera mounts ride on
  their link's id.
- Duplicate canonical names would break this contract, so they are a schema violation; so is a
  camera mount referencing a link nobody declares, or one declared by several robots.
- Name fields are structural, not free text. Robot names must be unique across ``robots[]``; a
  bare object name must not appear in both ``static_objects[]`` and ``dynamic_objects[]`` (both
  spawn an entity under that bare name, so a collision is ambiguous); and no name field (robot,
  link, static, dynamic) may contain ``:`` — canonical names join fields with it, so a name
  carrying the separator would make the join ambiguous.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

from isaaclab_o3de.scene_import import visual_transforms

MAPPING_VERSION = 1
"""Schema version of placeholder-box mappings (the auto builder and the shipped examples)."""

MESH_MAPPING_VERSION = 2
"""Schema version of real-mesh mappings (USD→glTF kit output, task book §3.4)."""

SUPPORTED_MAPPING_VERSIONS = (MAPPING_VERSION, MESH_MAPPING_VERSION)
"""Every ``mapping_version`` this module validates; anything else is rejected before parsing.

The O3DE side advertises the versions it can spawn in its handshake response, and the client
refuses to connect when the mapping's version is not among them."""

SUPPORTED_SHAPES = ("box",)
"""Shapes the O3DE Gem can generate in P1. Any other ``shape`` value is rejected at load time."""

GLTF_AXIS_NET_IDENTITY = "zup_to_gltf_negx_z_y__o3de_net_identity"
"""Kit v2 axis export: ``E = A`` (``(X,Y,Z)→(-X,Z,Y)``), which the O3DE glTF importer's ``A`` undoes."""

GLTF_AXIS_LEGACY_ROT_X_NEG90 = "zup_to_yup_rot_x_-90"
"""Kit v1 axis export: ``Rx(-90°)``; combined with the importer's ``A`` the products are ``Rz(180°)`` off."""

GLTF_AXIS_CONVERSIONS = {GLTF_AXIS_NET_IDENTITY: False, GLTF_AXIS_LEGACY_ROT_X_NEG90: True}
"""Known ``gltf_axis_conversion`` values → whether every visual needs ``Rz(180°)`` right-multiplied."""

MESH_MATERIAL_SLOT = "mesh"
"""Material slot of a primitive's faces that no GeomSubset claims; takes ``visuals[].material``."""

SUBSET_SLOT_PREFIX = "subset:"
"""Prefix of a GeomSubset's material slot; the rest is the key into ``visuals[].subset_materials``."""

# Exported texture keys that belong on MaterialSpec and on the visual payload.
# Other mapping keys stay unparsed. Binding textureMap / useTexture is a later step.
EXPORTED_TEXTURE_KEYS = ("base_color_texture", "roughness_texture")

DEFAULT_O3DE_PROJECT_ROOT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
"""Project root used to resolve mapping-relative exported texture paths."""


def resolve_exported_texture_path(
    authored: str, project_root: str | Path | None = None
) -> Path:
    """Resolve a mapping texture path: absolute as-is, otherwise under ``project_root``."""
    path = Path(authored)
    if path.is_absolute():
        return path
    root = Path(project_root) if project_root is not None else DEFAULT_O3DE_PROJECT_ROOT
    return root / path

_TOP_LEVEL_FIELDS = ("mapping_version", "scene_id", "robots", "static_objects", "dynamic_objects", "camera_mounts")
_ROBOT_FIELDS = ("name", "links")
_LINK_FIELDS = ("link", "size", "color")
_OBJECT_FIELDS = ("name", "shape", "size", "color", "position")
_MOUNT_FIELDS = ("link", "offset_position", "offset_quat_xyzw")

_MESH_TOP_LEVEL_FIELDS = (*_TOP_LEVEL_FIELDS, "gltf_axis_conversion", "mesh_assets", "materials")
_MESH_TOP_LEVEL_INFO_FIELDS = (
    "units",
    "up_axis",
    "quat_order",
    "gltf_export_matrix",
    "o3de_gltf_import_matrix",
    "o3de_net_transform",
    "mesh_id_rule",
    "source",
    "envs",
)
"""Informational v2 top-level fields: accepted (``units``/``up_axis``/``quat_order`` must match the
v1 conventions), never consumed."""
_MESH_LINK_FIELDS = ("link", "visuals")
_MESH_OBJECT_FIELDS = ("name", "visuals", "position")
_MESH_DYNAMIC_OBJECT_FIELDS = (*_MESH_OBJECT_FIELDS, "env_visuals")
_MESH_STATIC_OBJECT_FIELDS = (*_MESH_OBJECT_FIELDS, "env", "terrain")
_TERRAIN_FIELDS = ("seed", "prim_path", "points", "points_sha256")
_MESH_ASSET_FIELDS = ("mesh_asset_id", "file", "o3de_product", "primitives")
_MESH_ASSET_INFO_FIELDS = (
    "content_hash",
    "hash_rule",
    "usd_source",
    "usd_source_example",
    "tris",
    "has_uv",
    "uv_primvar",
    "uv_reason",
    "has_normals",
    "implicit",
    "bbox_min",
    "bbox_max",
    "src_points",
    "src_faces",
    "normals_repaired",  # kit v2.1: corner normals replaced by a face normal
    "normals_fallback_default",  # kit v2.1: face normals that fell back to (0, 0, 1)
    "uv_generated",  # kit v2.2: TEXCOORD_0 box-projected for a mesh without UVs (StandardPBR needs UV0)
)
_VISUAL_FIELDS = ("prim_path", "mesh_asset_id", "material", "subset_materials")
_TRANSFORM_TOLERANCE = 1e-4
"""Tolerance of the TRS checks on visual transforms (orthogonality, affine last row)."""


class SceneError(ValueError):
    """Raised when a scene mapping violates the schema.

    Subclasses :class:`ValueError` rather than the wire protocol's
    :class:`~isaaclab_o3de.bridge.protocol.ProtocolError` (:class:`RuntimeError`) because a
    mapping file is user-authored data: a bad mapping is a bad *value*, caught at load time before
    the bridge ever runs, while protocol errors are runtime failures of a peer. Every message
    starts with the offending field's path in the JSON document (e.g. ``robots[0].links[2].size``)
    so a mismatch can be pinpointed from logs on either machine. When the error is raised through
    :func:`load`, the message is additionally prefixed with the mapping file's path — the same
    style as the ``not valid JSON`` error — so logs identify the file as well as the field.
    """


def canonical_robot_link_name(robot_name: str, link_name: str) -> str:
    """Build the canonical state-stream name of a robot link: ``robot:<robot>:<link>``.

    The O3DE side must derive the identical string from the fields of the ``load_scene`` message.
    """
    return f"robot:{robot_name}:{link_name}"


def canonical_dynamic_object_name(object_name: str) -> str:
    """Build the canonical state-stream name of a dynamic object: ``dynamic:<name>``.

    The O3DE side must derive the identical string from the fields of the ``load_scene`` message.
    """
    return f"dynamic:{object_name}"


@dataclass(frozen=True)
class VisualSpec:
    """One mesh visual (schema v2): a shared mesh asset placed relative to its owner."""

    mesh_asset_id: str
    """Key into :attr:`RobotMapping.mesh_assets`; several visuals may share one mesh asset."""

    transform: visual_transforms.Mat4
    """Column-vector 4x4 in meters: ``local_to_link`` for links and dynamic objects (relative to
    the body frame), ``local_to_world`` for static objects. Kit axis correction not applied."""

    prim_path: str | None = None
    """USD prim the visual came from; audit only."""

    material: str | None = None
    """Material of the ``mesh`` slot (key into :attr:`RobotMapping.materials`), or ``None``."""

    subset_materials: tuple[tuple[str, str], ...] = ()
    """``(GeomSubset name, material)`` pairs for the mesh's ``subset:<name>`` slots, sorted."""

    def __post_init__(self) -> None:
        """Coerce nested inputs (lists from JSON) to tuples so specs stay hashable."""
        object.__setattr__(self, "transform", tuple(tuple(row) for row in self.transform))
        object.__setattr__(self, "subset_materials", tuple(sorted(tuple(pair) for pair in self.subset_materials)))


@dataclass(frozen=True)
class MeshAssetSpec:
    """One unique geometry of schema v2: a glb the AssetProcessor built into an O3DE model."""

    mesh_asset_id: str
    """``<asset_id>/<content_hash[:16]>`` — identical geometry always gets the same id."""

    file: str
    """Kit-relative POSIX path of the glb (``meshes/<content_hash[:16]>.glb``)."""

    o3de_product: str
    """Model product path relative to the project's ``Cache/pc`` (``….glb.azmodel``)."""

    material_slots: tuple[str, ...]
    """Material slot names of the glb primitives in primitive order (``mesh``/``subset:<name>``)."""

    def __post_init__(self) -> None:
        """Coerce ``material_slots`` to a tuple so specs stay hashable."""
        object.__setattr__(self, "material_slots", tuple(self.material_slots))


@dataclass(frozen=True)
class MaterialSpec:
    """The material parameters schema v2 applies to Atom StandardPBR (task book §3.5)."""

    path: str
    """USD material path, the key visuals reference it by."""

    base_color: tuple[float, float, float] | None = None
    """``baseColor.color`` before the tint, linear RGB; ``None`` keeps the mesh default."""

    base_color_tint: tuple[float, float, float] | None = None
    """OmniPBR ``diffuse_tint``; multiplied into :attr:`base_color` (Atom has no per-channel tint)."""

    roughness: float | None = None
    """``roughness.factor`` in [0, 1]; ``None`` keeps the mesh default."""

    metallic: float | None = None
    """``metallic.factor`` in [0, 1]; ``None`` keeps the mesh default."""

    base_color_texture: str | None = None
    """Exported ``base_color_texture`` path as authored in the mapping, or ``None`` if omitted."""

    roughness_texture: str | None = None
    """Exported ``roughness_texture`` path as authored in the mapping, or ``None`` if omitted."""

    uv_scale: tuple[float, float] | None = None
    """Exported ``uv_scale`` ``[U, V]`` tiling constants, or ``None`` if the mapping omitted them.

    Written to Atom ``uv.tileU`` / ``uv.tileV``. Materials without this key must not receive
    invented defaults. ``project_uvw`` is intentionally not modeled: its equivalence with
    Atom UV generation is unverified, so the payload ignores it rather than pretending
    equivalence.
    """

    def __post_init__(self) -> None:
        """Coerce vector inputs (lists from JSON) to tuples so specs stay hashable."""
        for field_name in ("base_color", "base_color_tint", "uv_scale"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, tuple(value))

    @property
    def effective_base_color(self) -> tuple[float, float, float] | None:
        """:attr:`base_color` premultiplied with :attr:`base_color_tint` (``None`` without a color).

        A tint without a base color tints OmniPBR's default diffuse ``(0.2, 0.2, 0.2)``.
        """
        if self.base_color is None and self.base_color_tint is None:
            return None
        base = self.base_color if self.base_color is not None else (0.2, 0.2, 0.2)
        tint = self.base_color_tint if self.base_color_tint is not None else (1.0, 1.0, 1.0)
        return (base[0] * tint[0], base[1] * tint[1], base[2] * tint[2])


@dataclass(frozen=True)
class LinkSpec:
    """Spawn parameters of one robot link: a state-driven pose object.

    Schema v1 renders it as a placeholder box (``size``/``color``); schema v2 as its mesh
    ``visuals`` (and ``size``/``color`` stay ``None``).
    """

    link: str
    """Rigid-body name as it appears in the Isaac Lab USD articulation."""

    size: tuple[float, float, float] | None = None
    """Placeholder-box dimensions in meters (x, y, z); affects visuals only, never poses. v1 only."""

    color: tuple[float, float, float] | None = None
    """Placeholder-box color as linear RGB floats in [0, 1]. v1 only."""

    visuals: tuple[VisualSpec, ...] = ()
    """Mesh visuals relative to the link frame. v2 only; may be empty (a link without geometry)."""

    def __post_init__(self) -> None:
        """Coerce vector inputs (lists from JSON) to tuples so specs stay hashable."""
        for field_name in ("size", "color"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, tuple(value))
        object.__setattr__(self, "visuals", tuple(self.visuals))


@dataclass(frozen=True)
class ObjectSpec:
    """Spawn parameters of one scene object (static or dynamic).

    Schema v1 renders it as a placeholder ``shape``; schema v2 as its mesh ``visuals`` (and
    ``shape``/``size``/``color`` stay ``None``).
    """

    name: str
    """Object identifier, unique within its list."""

    shape: str | None = None
    """Geometry to generate; see :data:`SUPPORTED_SHAPES`. v1 only."""

    size: tuple[float, float, float] | None = None
    """Box dimensions in meters (x, y, z). v1 only."""

    color: tuple[float, float, float] | None = None
    """Box color as linear RGB floats in [0, 1]. v1 only."""

    position: tuple[float, float, float] | None = None
    """World-space position in meters (Z-up). Mandatory for v1 static objects, optional for
    dynamic ones, which the state stream repositions every frame. v2 statics are placed by their
    visuals' ``local_to_world`` and must not carry it."""

    visuals: tuple[VisualSpec, ...] = ()
    """Mesh visuals (v2 only): relative to the body frame for dynamic objects, in world space
    for static objects."""

    env_visuals: tuple[tuple[int, tuple[VisualSpec, ...]], ...] = ()
    """Dynamic v2 objects only: ``(env index, visuals)`` for environments that spawned different
    geometry than :attr:`visuals` describes (``MultiAssetSpawnerCfg``), ascending env index."""

    env: int | None = None
    """Static v2 objects only: the environment this static belongs to (spawned only when that
    environment is mirrored); ``None`` for scene-wide statics."""

    terrain: TerrainSpec | None = None
    """Static v2 objects only: the identity of a generated terrain mesh; ``None`` otherwise."""

    def __post_init__(self) -> None:
        """Coerce vector inputs (lists from JSON) to tuples so specs stay hashable."""
        for field_name in ("size", "color", "position"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, tuple(value))
        object.__setattr__(self, "visuals", tuple(self.visuals))
        object.__setattr__(
            self, "env_visuals", tuple(sorted((int(env), tuple(visuals)) for env, visuals in self.env_visuals))
        )

    def visuals_for_env(self, env_id: int) -> tuple[VisualSpec, ...] | None:
        """This environment's own visuals from :attr:`env_visuals`, or ``None`` when it has none."""
        for env, visuals in self.env_visuals:
            if env == env_id:
                return visuals
        return None


@dataclass(frozen=True)
class TerrainSpec:
    """Identity of an exported generated-terrain mesh (kit v2.3 ``terrain`` on a static object)."""

    seed: int
    """Environment seed (``env_cfg.seed``) the terrain was generated with."""

    prim_path: str
    """USD path of the terrain mesh in the live stage (env-0 layout, e.g. ``/World/ground/terrain/mesh``)."""

    points: int
    """Number of mesh points."""

    points_sha256: str
    """SHA-256 of the mesh-local points as little-endian float32 ``(points, 3)``."""


@dataclass(frozen=True)
class CameraMountSpec:
    """A P2 camera-extrinsics attach point riding on a robot link."""

    link: str
    """Link name the camera is mounted on; must be declared by a robot in the same mapping."""

    offset_position: tuple[float, float, float]
    """Camera position relative to the link frame, in meters."""

    offset_quat_xyzw: tuple[float, float, float, float]
    """Camera orientation relative to the link frame, as a quaternion in ``(x, y, z, w)`` order."""

    def __post_init__(self) -> None:
        """Coerce vector inputs (lists from JSON) to tuples so specs stay hashable."""
        object.__setattr__(self, "offset_position", tuple(self.offset_position))
        object.__setattr__(self, "offset_quat_xyzw", tuple(self.offset_quat_xyzw))


@dataclass(frozen=True)
class RobotSpec:
    """One robot: a name plus one spawn spec per state-driven link."""

    name: str
    """Robot identifier within the mapping."""

    links: tuple[LinkSpec, ...]
    """Spawn specs of the robot's links, at least one."""

    def __post_init__(self) -> None:
        """Coerce ``links`` to a tuple, in place, despite the frozen dataclass."""
        object.__setattr__(self, "links", tuple(self.links))


@dataclass(frozen=True)
class RobotMapping:
    """One validated scene mapping: the payload Python sends inline in the ``load_scene`` message.

    Construct instances through :func:`load`, which parses and validates the JSON carrier. Direct
    construction is allowed, but call :meth:`validate` before trusting the result.
    """

    mapping_version: int
    """Schema version; must equal :data:`MAPPING_VERSION`."""

    scene_id: str
    """Identifier of the mapped scene."""

    robots: tuple[RobotSpec, ...]
    """State-driven robots, one spawn spec per link."""

    static_objects: tuple[ObjectSpec, ...]
    """Objects spawned once at their authored position and never state-driven afterwards."""

    dynamic_objects: tuple[ObjectSpec, ...]
    """Rigid bodies whose pose arrives with every state frame."""

    camera_mounts: tuple[CameraMountSpec, ...]
    """P2 camera attach points; carried by the schema, not yet consumed by the O3DE side."""

    gltf_axis_conversion: str | None = None
    """How the kit exported the glTF axes (v2 only); see :data:`GLTF_AXIS_CONVERSIONS`."""

    mesh_assets: tuple[MeshAssetSpec, ...] = ()
    """Unique geometries the visuals reference (v2 only)."""

    materials: tuple[MaterialSpec, ...] = ()
    """Materials the visuals reference (v2 only)."""

    def __post_init__(self) -> None:
        """Coerce the spec collections to tuples, in place, despite the frozen dataclass."""
        for field_name in ("robots", "static_objects", "dynamic_objects", "camera_mounts", "mesh_assets", "materials"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))

    @property
    def is_mesh_mapping(self) -> bool:
        """Whether this mapping renders real meshes (schema v2) rather than placeholder boxes."""
        return self.mapping_version == MESH_MAPPING_VERSION

    @property
    def needs_legacy_axis_fix(self) -> bool:
        """Whether every visual needs ``Rz(180°)`` right-multiplied (kit v1 glTF products).

        Raises:
            SceneError: If :attr:`gltf_axis_conversion` is not a known value.
        """
        _check_axis_conversion(self.gltf_axis_conversion, "gltf_axis_conversion")
        return GLTF_AXIS_CONVERSIONS[self.gltf_axis_conversion]  # type: ignore[index]

    def mesh_asset_table(self) -> dict[str, MeshAssetSpec]:
        """Mesh assets keyed by ``mesh_asset_id``."""
        return {asset.mesh_asset_id: asset for asset in self.mesh_assets}

    def material_table(self) -> dict[str, MaterialSpec]:
        """Materials keyed by their USD path."""
        return {material.path: material for material in self.materials}

    def assign_ids(self) -> dict[str, int]:
        """Compute the deterministic id table mapping canonical names to state-frame ids.

        The rule: collect the canonical name of every robot link (``robot:<robot>:<link>``) and
        dynamic object (``dynamic:<name>``), sort the names by ascending Unicode code point (plain
        ``str`` comparison — unsigned UTF-8 byte order on the C++ side, see the module docstring),
        and assign consecutive ids starting at 1 in that order. The rule is documented in the
        module docstring and must be mirrored by the O3DE Gem; ids are never stored in the JSON.
        Static objects carry no id, and camera mounts ride on their link's id.

        Returns:
            Canonical name to id, for every state-driven object in the mapping.

        Raises:
            SceneError: If the mapping violates the schema, since ids are only meaningful for a
                valid mapping (the check also guarantees the canonical names are unique).
        """
        self.validate()
        canonical_names = [
            canonical_robot_link_name(robot.name, link.link) for robot in self.robots for link in robot.links
        ]
        canonical_names.extend(
            canonical_dynamic_object_name(scene_object.name) for scene_object in self.dynamic_objects
        )
        return {name: object_id for object_id, name in enumerate(sorted(canonical_names), start=1)}

    def iter_state_objects(self) -> Iterator[tuple[LinkSpec | ObjectSpec, str, int]]:
        """Iterate every state-driven object as ``(spec, canonical_name, object_id)`` triples.

        The participating set is exactly the objects that appear in the state stream: every robot
        link (spec is a :class:`LinkSpec`) and every dynamic object (spec is an
        :class:`ObjectSpec`). Static objects are excluded — they carry no id and no state frame
        ever names them. This is the single consumption entry for the mapping's state-stream
        consumers (the state extractor of task 1.2 and the ``O3DEVisualizer`` of task 1.4);
        downstream code must not re-derive canonical names or ids by hand.

        Yields:
            ``(spec, canonical_name, object_id)`` in ascending id order — the same order
            :meth:`assign_ids` ranks the names, so ids arrive as ``1, 2, 3, ...`` without gaps.

        Raises:
            SceneError: If the mapping violates the schema, since ids are only meaningful for a
                valid mapping; the check runs before the first yield.
        """
        ids = self.assign_ids()
        entries: list[tuple[LinkSpec | ObjectSpec, str]] = [
            (link, canonical_robot_link_name(robot.name, link.link)) for robot in self.robots for link in robot.links
        ]
        entries.extend(
            (scene_object, canonical_dynamic_object_name(scene_object.name)) for scene_object in self.dynamic_objects
        )
        for spec, canonical_name in sorted(entries, key=lambda entry: entry[1]):
            yield spec, canonical_name, ids[canonical_name]

    def validate(self) -> None:
        """Re-check every schema rule on the assembled mapping, with field paths in the errors.

        Runs the cohesive validation: version gate, non-empty names, sizes positive, colors within
        [0, 1], supported shapes, static positions present, camera mounts attached to exactly one
        declared link, quaternions non-zero, and canonical names unique. Schema v2 replaces the
        box checks with the mesh checks: a known ``gltf_axis_conversion``, unique mesh assets
        with ``.azmodel`` products and well-formed material slots, valid materials, and visuals
        that reference existing mesh assets/materials/slots through ``T · R · S`` transforms.
        :func:`load` calls this before returning; calling it again on an already validated
        mapping is a no-op.

        Raises:
            SceneError: On the first violated rule, with the offending field's path in the JSON
                document (e.g. ``camera_mounts[0].link``) at the start of the message.
        """
        _check_version(self.mapping_version, "mapping_version")
        _check_non_empty_str(self.scene_id, "scene_id")
        visuals: _VisualContext | None = None
        if self.is_mesh_mapping:
            _check_axis_conversion(self.gltf_axis_conversion, "gltf_axis_conversion")
            visuals = _VisualContext(
                mesh_assets=_validate_mesh_assets(self.mesh_assets), materials=_validate_materials(self.materials)
            )
        elif self.gltf_axis_conversion is not None or self.mesh_assets or self.materials:
            raise SceneError(
                f"mapping_version: gltf_axis_conversion, mesh_assets, and materials need mapping_version"
                f" {MESH_MAPPING_VERSION}; this mapping declares {self.mapping_version}."
            )
        link_owners: dict[str, list[str]] = {}
        canonical_names: set[str] = set()
        _validate_robots(self.robots, link_owners, canonical_names, visuals)
        static_name_paths = _validate_static_objects(self.static_objects, visuals)
        dynamic_name_paths = _validate_dynamic_objects(self.dynamic_objects, canonical_names, visuals)
        _check_no_bare_name_overlap(static_name_paths, dynamic_name_paths)
        _validate_camera_mounts(self.camera_mounts, link_owners)


def load(path: str | os.PathLike[str]) -> RobotMapping:
    """Load a mapping JSON file, validate it, and return the assembled :class:`RobotMapping`.

    Args:
        path: Path of the mapping file, e.g. the shipped ``mappings/franka_table.json`` (found
            next to this module both in the source tree and in an installed wheel).

    Returns:
        The parsed and validated mapping.

    Raises:
        SceneError: If the file is not valid JSON, is not a JSON object, or violates the schema;
            the message carries the mapping file's path followed by the offending field's path
            in the document.
        OSError: If the file cannot be read.
    """
    with open(path, encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as error:
            raise SceneError(f"{os.fspath(path)}: not valid JSON: {error}.") from error
    if not isinstance(data, dict):
        raise SceneError(f"{os.fspath(path)}: mapping file must contain a JSON object.")
    try:
        if "mapping_version" in data:
            # Gate on the declared version before parsing any other field: a file from a future
            # schema must fail with "unsupported version", not with a stream of field errors.
            _check_version(data["mapping_version"], "mapping_version")
        mapping = parse(data)
    except SceneError as error:
        # Schema errors carry the field's path but not the file it lives in; load() adds the file
        # prefix so every error names both, in the same style as the "not valid JSON" error.
        raise SceneError(f"{os.fspath(path)}: {error}") from error
    return mapping


def parse(data: dict[str, Any]) -> RobotMapping:
    """Validate and build a mapping from an in-memory schema dict (the auto builder's entry point).

    The same rules as :func:`load` apply, minus the file read: ``data`` must already be a
    parsed JSON document of a schema version in :data:`SUPPORTED_MAPPING_VERSIONS`. Runtime-built mappings
    enter through here so file and auto mappings share one validation authority.
    """
    mapping = _parse_mapping(data)
    mapping.validate()
    return mapping


##
# Parsing helpers — JSON to dataclasses. Structural errors (missing fields, wrong JSON types)
# carry the same field-path messages as the semantic checks in ``validate``.
##


def _parse_mapping(data: dict[str, Any]) -> RobotMapping:
    """Build a :class:`RobotMapping` from the parsed JSON object, checking structure only."""
    if data.get("mapping_version") == MESH_MAPPING_VERSION:
        return _parse_mesh_mapping(data)
    _reject_unknown_keys(data, _TOP_LEVEL_FIELDS, "")
    _require_keys(data, _TOP_LEVEL_FIELDS, "")
    return RobotMapping(
        mapping_version=data["mapping_version"],
        scene_id=_parse_str(data["scene_id"], "scene_id"),
        robots=tuple(
            _parse_robot(entry, f"robots[{index}]") for index, entry in enumerate(_parse_list(data["robots"], "robots"))
        ),
        static_objects=tuple(
            _parse_object_spec(entry, f"static_objects[{index}]")
            for index, entry in enumerate(_parse_list(data["static_objects"], "static_objects"))
        ),
        dynamic_objects=tuple(
            _parse_object_spec(entry, f"dynamic_objects[{index}]")
            for index, entry in enumerate(_parse_list(data["dynamic_objects"], "dynamic_objects"))
        ),
        camera_mounts=tuple(
            _parse_camera_mount(entry, f"camera_mounts[{index}]")
            for index, entry in enumerate(_parse_list(data["camera_mounts"], "camera_mounts"))
        ),
    )


def _parse_robot(data: Any, path: str) -> RobotSpec:
    """Build a :class:`RobotSpec` from one ``robots[]`` entry."""
    robot = _parse_object(data, path)
    _reject_unknown_keys(robot, _ROBOT_FIELDS, path)
    _require_keys(robot, _ROBOT_FIELDS, path)
    links = _parse_list(robot["links"], f"{path}.links")
    return RobotSpec(
        name=_parse_str(robot["name"], f"{path}.name"),
        links=tuple(_parse_link(entry, f"{path}.links[{index}]") for index, entry in enumerate(links)),
    )


def _parse_link(data: Any, path: str) -> LinkSpec:
    """Build a :class:`LinkSpec` from one ``robots[].links[]`` entry."""
    link = _parse_object(data, path)
    _reject_unknown_keys(link, _LINK_FIELDS, path)
    _require_keys(link, _LINK_FIELDS, path)
    return LinkSpec(
        link=_parse_str(link["link"], f"{path}.link"),
        size=_parse_vec(link["size"], f"{path}.size", length=3),
        color=_parse_vec(link["color"], f"{path}.color", length=3),
    )


def _parse_object_spec(data: Any, path: str) -> ObjectSpec:
    """Build an :class:`ObjectSpec` from one ``static_objects[]``/``dynamic_objects[]`` entry."""
    scene_object = _parse_object(data, path)
    _reject_unknown_keys(scene_object, _OBJECT_FIELDS, path)
    _require_keys(scene_object, _OBJECT_FIELDS[:4], path)  # ``position`` is optional
    position = None if "position" not in scene_object else _parse_vec(scene_object["position"], f"{path}.position", 3)
    return ObjectSpec(
        name=_parse_str(scene_object["name"], f"{path}.name"),
        shape=_parse_str(scene_object["shape"], f"{path}.shape"),
        size=_parse_vec(scene_object["size"], f"{path}.size", length=3),
        color=_parse_vec(scene_object["color"], f"{path}.color", length=3),
        position=position,
    )


def _parse_camera_mount(data: Any, path: str) -> CameraMountSpec:
    """Build a :class:`CameraMountSpec` from one ``camera_mounts[]`` entry."""
    mount = _parse_object(data, path)
    _reject_unknown_keys(mount, _MOUNT_FIELDS, path)
    _require_keys(mount, _MOUNT_FIELDS, path)
    return CameraMountSpec(
        link=_parse_str(mount["link"], f"{path}.link"),
        offset_position=_parse_vec(mount["offset_position"], f"{path}.offset_position", length=3),
        offset_quat_xyzw=_parse_vec(mount["offset_quat_xyzw"], f"{path}.offset_quat_xyzw", length=4),
    )


def _parse_mesh_mapping(data: dict[str, Any]) -> RobotMapping:
    """Build a schema v2 :class:`RobotMapping` (mesh visuals) from the parsed JSON object."""
    _reject_unknown_keys(data, _MESH_TOP_LEVEL_FIELDS + _MESH_TOP_LEVEL_INFO_FIELDS, "")
    _require_keys(data, _MESH_TOP_LEVEL_FIELDS, "")
    for key, expected in (("units", "meters"), ("up_axis", "Z"), ("quat_order", "xyzw")):
        if key in data and data[key] != expected:
            raise SceneError(f"{key}: must be {expected!r} (the bridge conventions), got {data[key]!r}.")
    materials = data["materials"]
    if not isinstance(materials, dict):
        raise SceneError(f"materials: expected a JSON object keyed by material path, got {materials!r}.")
    return RobotMapping(
        mapping_version=data["mapping_version"],
        scene_id=_parse_str(data["scene_id"], "scene_id"),
        robots=tuple(
            _parse_mesh_robot(entry, f"robots[{index}]")
            for index, entry in enumerate(_parse_list(data["robots"], "robots"))
        ),
        static_objects=tuple(
            _parse_mesh_object(entry, f"static_objects[{index}]", "local_to_world", _MESH_STATIC_OBJECT_FIELDS)
            for index, entry in enumerate(_parse_list(data["static_objects"], "static_objects"))
        ),
        dynamic_objects=tuple(
            _parse_mesh_object(entry, f"dynamic_objects[{index}]", "local_to_link", _MESH_DYNAMIC_OBJECT_FIELDS)
            for index, entry in enumerate(_parse_list(data["dynamic_objects"], "dynamic_objects"))
        ),
        camera_mounts=tuple(
            _parse_camera_mount(entry, f"camera_mounts[{index}]")
            for index, entry in enumerate(_parse_list(data["camera_mounts"], "camera_mounts"))
        ),
        gltf_axis_conversion=_parse_str(data["gltf_axis_conversion"], "gltf_axis_conversion"),
        mesh_assets=tuple(
            _parse_mesh_asset(entry, f"mesh_assets[{index}]")
            for index, entry in enumerate(_parse_list(data["mesh_assets"], "mesh_assets"))
        ),
        materials=tuple(_parse_material(key, entry, f"materials[{key!r}]") for key, entry in sorted(materials.items())),
    )


def _parse_mesh_robot(data: Any, path: str) -> RobotSpec:
    """Build a schema v2 :class:`RobotSpec` from one ``robots[]`` entry."""
    robot = _parse_object(data, path)
    _reject_unknown_keys(robot, _ROBOT_FIELDS, path)
    _require_keys(robot, _ROBOT_FIELDS, path)
    links = _parse_list(robot["links"], f"{path}.links")
    return RobotSpec(
        name=_parse_str(robot["name"], f"{path}.name"),
        links=tuple(_parse_mesh_link(entry, f"{path}.links[{index}]") for index, entry in enumerate(links)),
    )


def _parse_mesh_link(data: Any, path: str) -> LinkSpec:
    """Build a schema v2 :class:`LinkSpec` from one ``robots[].links[]`` entry."""
    link = _parse_object(data, path)
    _reject_unknown_keys(link, _MESH_LINK_FIELDS, path)
    _require_keys(link, _MESH_LINK_FIELDS, path)
    return LinkSpec(link=_parse_str(link["link"], f"{path}.link"), visuals=_parse_visuals(link, path, "local_to_link"))


def _parse_mesh_object(data: Any, path: str, transform_key: str, fields: tuple[str, ...]) -> ObjectSpec:
    """Build a schema v2 :class:`ObjectSpec` from one ``static_objects[]``/``dynamic_objects[]`` entry.

    ``fields`` is the list's allowlist: dynamic objects may carry ``env_visuals``, statics ``env``.
    """
    scene_object = _parse_object(data, path)
    _reject_unknown_keys(scene_object, fields, path)
    _require_keys(scene_object, _MESH_OBJECT_FIELDS[:2], path)  # ``position`` is optional
    position = None if "position" not in scene_object else _parse_vec(scene_object["position"], f"{path}.position", 3)
    env_visuals = []
    raw_env_visuals = scene_object.get("env_visuals")
    if raw_env_visuals is not None:
        if not isinstance(raw_env_visuals, dict):
            raise SceneError(
                f"{path}.env_visuals: expected a JSON object keyed by environment index, got {raw_env_visuals!r}."
            )
        for key, visuals in raw_env_visuals.items():
            env_id = _parse_env_index(key, f"{path}.env_visuals[{key!r}]")
            env_visuals.append(
                (env_id, _parse_visuals({"visuals": visuals}, f"{path}.env_visuals[{key!r}]", transform_key))
            )
    env = scene_object.get("env")
    terrain = scene_object.get("terrain")
    return ObjectSpec(
        name=_parse_str(scene_object["name"], f"{path}.name"),
        position=position,
        visuals=_parse_visuals(scene_object, path, transform_key),
        env_visuals=tuple(env_visuals),
        env=None if env is None else _parse_env_index(env, f"{path}.env"),
        terrain=None if terrain is None else _parse_terrain(terrain, f"{path}.terrain"),
    )


def _parse_terrain(data: Any, path: str) -> TerrainSpec:
    """Parse a static object's ``terrain`` block (kit v2.3)."""
    terrain = _parse_object(data, path)
    _reject_unknown_keys(terrain, _TERRAIN_FIELDS, path)
    _require_keys(terrain, _TERRAIN_FIELDS, path)
    for key in ("seed", "points"):
        if not isinstance(terrain[key], int) or isinstance(terrain[key], bool):
            raise SceneError(f"{path}.{key}: expected an integer, got {terrain[key]!r}.")
    digest = _parse_str(terrain["points_sha256"], f"{path}.points_sha256")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise SceneError(f"{path}.points_sha256: expected 64 lowercase hex digits, got {digest!r}.")
    return TerrainSpec(
        seed=terrain["seed"],
        prim_path=_parse_str(terrain["prim_path"], f"{path}.prim_path"),
        points=terrain["points"],
        points_sha256=digest,
    )


def _parse_env_index(value: Any, path: str) -> int:
    """Parse an environment index: a non-negative int, or its decimal string (a JSON object key)."""
    if isinstance(value, str) and value.isdigit() and str(int(value)) == value:
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise SceneError(f"{path}: expected a non-negative environment index, got {value!r}.")


def _parse_visuals(owner: dict[str, Any], path: str, transform_key: str) -> tuple[VisualSpec, ...]:
    """Parse ``owner["visuals"]``; each visual's transform lives under ``transform_key``.

    The kit writes both ``local_to_link`` and ``local_to_world`` on every visual prim, so the
    other transform key is accepted (and ignored) rather than rejected as unknown.
    """
    visuals = []
    for index, entry in enumerate(_parse_list(owner["visuals"], f"{path}.visuals")):
        visual_path = f"{path}.visuals[{index}]"
        visual = _parse_object(entry, visual_path)
        _reject_unknown_keys(visual, (*_VISUAL_FIELDS, "local_to_link", "local_to_world", "link"), visual_path)
        _require_keys(visual, ("mesh_asset_id", transform_key), visual_path)
        subset_materials = visual.get("subset_materials")
        if subset_materials is None:
            subset_materials = {}
        if not isinstance(subset_materials, dict):
            raise SceneError(
                f"{visual_path}.subset_materials: expected a JSON object or null, got {subset_materials!r}."
            )
        material = visual.get("material")
        prim_path = visual.get("prim_path")
        visuals.append(
            VisualSpec(
                mesh_asset_id=_parse_str(visual["mesh_asset_id"], f"{visual_path}.mesh_asset_id"),
                transform=_parse_matrix(visual[transform_key], f"{visual_path}.{transform_key}"),
                prim_path=None if prim_path is None else _parse_str(prim_path, f"{visual_path}.prim_path"),
                material=None if material is None else _parse_str(material, f"{visual_path}.material"),
                subset_materials=tuple(
                    (
                        _parse_str(subset, f"{visual_path}.subset_materials"),
                        _parse_str(subset_material, f"{visual_path}.subset_materials[{subset!r}]"),
                    )
                    for subset, subset_material in subset_materials.items()
                ),
            )
        )
    return tuple(visuals)


def _parse_mesh_asset(data: Any, path: str) -> MeshAssetSpec:
    """Build a :class:`MeshAssetSpec` from one ``mesh_assets[]`` entry (audit fields ignored)."""
    asset = _parse_object(data, path)
    _reject_unknown_keys(asset, _MESH_ASSET_FIELDS + _MESH_ASSET_INFO_FIELDS, path)
    _require_keys(asset, _MESH_ASSET_FIELDS, path)
    slots = []
    for index, entry in enumerate(_parse_list(asset["primitives"], f"{path}.primitives")):
        primitive = _parse_object(entry, f"{path}.primitives[{index}]")
        _require_keys(primitive, ("material_slot",), f"{path}.primitives[{index}]")
        slots.append(_parse_str(primitive["material_slot"], f"{path}.primitives[{index}].material_slot"))
    return MeshAssetSpec(
        mesh_asset_id=_parse_str(asset["mesh_asset_id"], f"{path}.mesh_asset_id"),
        file=_parse_str(asset["file"], f"{path}.file"),
        o3de_product=_parse_str(asset["o3de_product"], f"{path}.o3de_product"),
        material_slots=tuple(slots),
    )


def _parse_material(key: Any, data: Any, path: str) -> MaterialSpec:
    """Build a :class:`MaterialSpec` from one ``materials`` entry; unmapped keys are audit-only."""
    material = _parse_object(data, path)

    def optional_vec(name: str) -> tuple[float, float, float] | None:
        value = material.get(name)
        return None if value is None else _parse_vec(value, f"{path}.{name}", length=3)

    def optional_number(name: str) -> float | None:
        value = material.get(name)
        return None if value is None else _parse_number(value, f"{path}.{name}")

    def optional_texture(name: str) -> str | None:
        value = material.get(name)
        return None if value is None else _parse_str(value, f"{path}.{name}")

    return MaterialSpec(
        path=_parse_str(key, path),
        base_color=optional_vec("base_color"),
        base_color_tint=optional_vec("base_color_tint"),
        roughness=optional_number("roughness"),
        metallic=optional_number("metallic"),
        base_color_texture=optional_texture("base_color_texture"),
        roughness_texture=optional_texture("roughness_texture"),
        uv_scale=(
            None
            if material.get("uv_scale") is None
            else tuple(_parse_vec(material.get("uv_scale"), f"{path}.uv_scale", length=2))  # type: ignore[arg-type]
        ),
    )


def _parse_matrix(data: Any, path: str) -> visual_transforms.Mat4:
    """Check that ``data`` is a 4x4 numeric matrix (four rows of four numbers) and return it."""
    rows = _parse_list(data, path)
    if len(rows) != 4:
        raise SceneError(f"{path}: expected a 4x4 matrix (4 rows), got {len(rows)} rows.")
    return tuple(_parse_vec(row, f"{path}[{index}]", length=4) for index, row in enumerate(rows))  # type: ignore[return-value]


def _parse_object(data: Any, path: str) -> dict[str, Any]:
    """Check that ``data`` is a JSON object and return it."""
    if not isinstance(data, dict):
        raise SceneError(f"{path}: expected a JSON object, got {data!r}.")
    return data


def _parse_list(data: Any, path: str) -> list[Any]:
    """Check that ``data`` is a JSON array and return it."""
    if not isinstance(data, list):
        raise SceneError(f"{path}: expected a JSON array, got {data!r}.")
    return data


def _parse_str(data: Any, path: str) -> str:
    """Check that ``data`` is a non-empty string and return it."""
    if not isinstance(data, str) or not data:
        raise SceneError(f"{path}: expected a non-empty string, got {data!r}.")
    return data


@overload
def _parse_vec(data: Any, path: str, length: Literal[3]) -> tuple[float, float, float]: ...


@overload
def _parse_vec(data: Any, path: str, length: Literal[4]) -> tuple[float, float, float, float]: ...


def _parse_vec(data: Any, path: str, length: int) -> tuple[float, ...]:
    """Check that ``data`` is a numeric array of exactly ``length`` entries and return it.

    The overloads give each call site the exact tuple length it asked for: positions, sizes, and
    colors parse as ``tuple[float, float, float]`` and quaternions as
    ``tuple[float, float, float, float]`` — the dataclass fields they feed declare those exact
    shapes, and pyright flags a mismatch.
    """
    _check_arity(data, length, path)
    return tuple(_parse_number(component, f"{path}[{index}]") for index, component in enumerate(data))


def _parse_number(data: Any, path: str) -> float:
    """Check that ``data`` is a JSON number (not a bool) and return it as ``float``."""
    return float(_check_number(data, path))


##
# Field-path message helpers shared by the parser and the validator.
##


def _field(path: str, key: str) -> str:
    """Join a field path and a key the way error messages show them."""
    return f"{path}.{key}" if path else key


def _require_keys(entry: dict[str, Any], keys: tuple[str, ...], path: str) -> None:
    """Raise unless every key in ``keys`` is present in ``entry``."""
    for key in keys:
        if key not in entry:
            raise SceneError(f"{_field(path, key)}: missing required field.")


def _reject_unknown_keys(entry: dict[str, Any], known: tuple[str, ...], path: str) -> None:
    """Raise if ``entry`` carries a key outside ``known``, so typos fail loudly at load time."""
    for key in entry:
        if key not in known:
            raise SceneError(f"{_field(path, key)}: unknown field (known fields: {', '.join(known)}).")


##
# Cohesive semantic validation — operates on assembled dataclasses, so it also covers mappings
# built directly in code, not only those that arrived through :func:`load`.
##


@dataclass(frozen=True)
class _VisualContext:
    """What schema v2 visuals are validated against: the mapping's mesh assets and materials."""

    mesh_assets: dict[str, MeshAssetSpec]
    materials: frozenset[str]


def _validate_mesh_assets(assets: tuple[MeshAssetSpec, ...]) -> dict[str, MeshAssetSpec]:
    """Validate the v2 mesh-asset table and return it keyed by ``mesh_asset_id``."""
    table: dict[str, MeshAssetSpec] = {}
    for index, asset in enumerate(assets):
        path = f"mesh_assets[{index}]"
        _check_non_empty_str(asset.mesh_asset_id, f"{path}.mesh_asset_id")
        if asset.mesh_asset_id in table:
            raise SceneError(
                f"{path}.mesh_asset_id: duplicate mesh asset {asset.mesh_asset_id!r}; identical geometry must be"
                " declared once and shared by id."
            )
        _check_non_empty_str(asset.file, f"{path}.file")
        _check_non_empty_str(asset.o3de_product, f"{path}.o3de_product")
        if "\\" in asset.o3de_product or not asset.o3de_product.endswith(".azmodel"):
            raise SceneError(
                f"{path}.o3de_product: expected a POSIX product path ending in '.azmodel' (relative to"
                f" Cache/pc), got {asset.o3de_product!r}."
            )
        if not asset.material_slots:
            raise SceneError(f"{path}.primitives: a mesh asset needs at least one primitive.")
        for slot_index, slot in enumerate(asset.material_slots):
            slot_path = f"{path}.primitives[{slot_index}].material_slot"
            if slot != MESH_MATERIAL_SLOT and not (
                slot.startswith(SUBSET_SLOT_PREFIX) and len(slot) > len(SUBSET_SLOT_PREFIX)
            ):
                raise SceneError(
                    f"{slot_path}: material slot must be {MESH_MATERIAL_SLOT!r} or"
                    f" '{SUBSET_SLOT_PREFIX}<name>', got {slot!r}."
                )
            if slot in asset.material_slots[:slot_index]:
                raise SceneError(f"{slot_path}: duplicate material slot {slot!r}.")
        table[asset.mesh_asset_id] = asset
    return table


def _validate_materials(materials: tuple[MaterialSpec, ...]) -> frozenset[str]:
    """Validate the v2 material table and return the set of material paths."""
    paths: set[str] = set()
    for material in materials:
        path = f"materials[{material.path!r}]"
        _check_non_empty_str(material.path, path)
        if material.path in paths:
            raise SceneError(f"{path}: duplicate material path.")
        paths.add(material.path)
        for field_name in ("base_color", "base_color_tint"):
            value = getattr(material, field_name)
            if value is not None:
                _check_arity(value, 3, f"{path}.{field_name}")
                for component_index, component in enumerate(value):
                    number = _check_number(component, f"{path}.{field_name}[{component_index}]")
                    if not (math.isfinite(number) and number >= 0.0):
                        raise SceneError(
                            f"{path}.{field_name}[{component_index}]: color components must be finite and"
                            f" non-negative, got {number!r}."
                        )
        for field_name in ("roughness", "metallic"):
            value = getattr(material, field_name)
            if value is not None:
                number = _check_number(value, f"{path}.{field_name}")
                if not (math.isfinite(number) and 0.0 <= number <= 1.0):
                    raise SceneError(f"{path}.{field_name}: must be a finite number in [0, 1], got {number!r}.")
    return frozenset(paths)


def _validate_visuals(visuals: tuple[VisualSpec, ...], path: str, context: _VisualContext) -> None:
    """Validate the v2 visuals of one link or object against the mesh-asset and material tables."""
    for index, visual in enumerate(visuals):
        visual_path = f"{path}.visuals[{index}]"
        asset = context.mesh_assets.get(visual.mesh_asset_id)
        if asset is None:
            raise SceneError(
                f"{visual_path}.mesh_asset_id: references mesh asset {visual.mesh_asset_id!r}, which mesh_assets"
                " does not declare."
            )
        try:
            visual_transforms.decompose_trs(visual_transforms.as_mat4(visual.transform), _TRANSFORM_TOLERANCE)
        except visual_transforms.TransformError as error:
            raise SceneError(f"{visual_path}: {error}") from error
        if visual.material is not None and visual.material not in context.materials:
            raise SceneError(
                f"{visual_path}.material: references material {visual.material!r}, which materials does not declare."
            )
        for subset, material in visual.subset_materials:
            if f"{SUBSET_SLOT_PREFIX}{subset}" not in asset.material_slots:
                raise SceneError(
                    f"{visual_path}.subset_materials[{subset!r}]: mesh asset {asset.mesh_asset_id!r} has no material"
                    f" slot '{SUBSET_SLOT_PREFIX}{subset}' (its slots: {', '.join(asset.material_slots)})."
                )
            if material not in context.materials:
                raise SceneError(
                    f"{visual_path}.subset_materials[{subset!r}]: references material {material!r}, which materials"
                    " does not declare."
                )


def _validate_robots(
    robots: tuple[RobotSpec, ...],
    link_owners: dict[str, list[str]],
    canonical: set[str],
    visuals: _VisualContext | None = None,
) -> None:
    """Validate every robot and its links, recording link ownership and canonical names.

    Robot names must be unique across ``robots[]``: canonical names embed the robot name, so a
    duplicate makes it impossible to tell which robot a link belongs to — and collides outright
    when the two robots also share a link name.
    """
    robot_names: set[str] = set()
    for robot_index, robot in enumerate(robots):
        robot_path = f"robots[{robot_index}]"
        _check_name(robot.name, f"{robot_path}.name")
        if robot.name in robot_names:
            raise SceneError(f"{robot_path}.name: duplicate robot name {robot.name!r}; robot names must be unique.")
        robot_names.add(robot.name)
        if not robot.links:
            raise SceneError(f"{robot_path}.links: a robot must declare at least one link.")
        for link_index, link in enumerate(robot.links):
            link_path = f"{robot_path}.links[{link_index}]"
            _check_name(link.link, f"{link_path}.link")
            if visuals is None:
                _check_size(link.size, f"{link_path}.size")
                _check_color(link.color, f"{link_path}.color")
                _check_no_visuals(link.visuals, link_path)
            else:
                _check_no_box_fields(link, ("size", "color"), link_path)
                _validate_visuals(link.visuals, link_path, visuals)
            name = canonical_robot_link_name(robot.name, link.link)
            if name in canonical:
                raise SceneError(
                    f"{link_path}.link: duplicate canonical name {name!r}; canonical names must be unique for"
                    " deterministic id assignment."
                )
            canonical.add(name)
            link_owners.setdefault(link.link, []).append(robot.name)


def _validate_static_objects(objects: tuple[ObjectSpec, ...], visuals: _VisualContext | None = None) -> dict[str, str]:
    """Validate every static object; nothing but the mapping places them, since no state frame does.

    v1 statics need an explicit ``position``; v2 statics are placed by their visuals'
    ``local_to_world`` and must not carry one (two placements would be ambiguous).

    Returns:
        Bare object name to its field path (e.g. ``static_objects[0]``), for the cross-list name
        check in :func:`_check_no_bare_name_overlap`.
    """
    name_paths: dict[str, str] = {}
    for object_index, scene_object in enumerate(objects):
        object_path = f"static_objects[{object_index}]"
        _check_name(scene_object.name, f"{object_path}.name")
        if visuals is None:
            _check_box_object(scene_object, object_path)
            if scene_object.position is None:
                raise SceneError(
                    f"{object_path}.position: static objects require an explicit position (no state frame will"
                    " ever place them)."
                )
            _check_position(scene_object.position, f"{object_path}.position")
        else:
            _check_no_box_fields(scene_object, ("shape", "size", "color"), object_path)
            if scene_object.position is not None:
                raise SceneError(
                    f"{object_path}.position: mesh statics are placed by their visuals' local_to_world; drop"
                    " the position."
                )
            if not scene_object.visuals:
                raise SceneError(f"{object_path}.visuals: a static object needs at least one visual.")
            _validate_visuals(scene_object.visuals, object_path, visuals)
        if scene_object.env_visuals:
            raise SceneError(f"{object_path}.env_visuals: static objects are placed per env with env instead.")
        if scene_object.name in name_paths:
            raise SceneError(f"{object_path}.name: duplicate static object name {scene_object.name!r}.")
        name_paths[scene_object.name] = object_path
    return name_paths


def _validate_dynamic_objects(
    objects: tuple[ObjectSpec, ...], canonical: set[str], visuals: _VisualContext | None = None
) -> dict[str, str]:
    """Validate every dynamic object and register its canonical name.

    Returns:
        Bare object name to its field path (e.g. ``dynamic_objects[0]``), for the cross-list name
        check in :func:`_check_no_bare_name_overlap`.
    """
    name_paths: dict[str, str] = {}
    for object_index, scene_object in enumerate(objects):
        object_path = f"dynamic_objects[{object_index}]"
        _check_name(scene_object.name, f"{object_path}.name")
        if visuals is None:
            _check_box_object(scene_object, object_path)
        else:
            _check_no_box_fields(scene_object, ("shape", "size", "color"), object_path)
            _validate_visuals(scene_object.visuals, object_path, visuals)
            for env_id, env_visuals in scene_object.env_visuals:
                _validate_visuals(env_visuals, f"{object_path}.env_visuals[{str(env_id)!r}]", visuals)
        if scene_object.env is not None:
            raise SceneError(f"{object_path}.env: only static objects carry env; use env_visuals.")
        if scene_object.position is not None:
            _check_position(scene_object.position, f"{object_path}.position")
        name = canonical_dynamic_object_name(scene_object.name)
        if name in canonical:
            raise SceneError(
                f"{object_path}.name: duplicate canonical name {name!r}; canonical names must be unique for"
                " deterministic id assignment."
            )
        canonical.add(name)
        name_paths[scene_object.name] = object_path
    return name_paths


def _check_no_bare_name_overlap(static_name_paths: dict[str, str], dynamic_name_paths: dict[str, str]) -> None:
    """Reject bare names shared between statics and dynamics: both spawn an entity under the name.

    Static and dynamic objects both generate an O3DE entity under their bare name (no canonical
    prefix distinguishes them), so a name appearing in both lists is ambiguous rather than merely
    unusual. Each list is already duplicate-free by its own validator, so any intersection is a
    genuine cross-list collision.
    """
    for name in sorted(set(static_name_paths) & set(dynamic_name_paths)):
        raise SceneError(
            f"{dynamic_name_paths[name]}.name: object name {name!r} is already used by the static object at"
            f" {static_name_paths[name]}; static and dynamic objects both spawn an entity under the bare"
            " name, so the two lists must not overlap."
        )


def _validate_camera_mounts(mounts: tuple[CameraMountSpec, ...], link_owners: dict[str, list[str]]) -> None:
    """Validate every camera mount; its link must resolve to exactly one declared robot link."""
    for mount_index, mount in enumerate(mounts):
        mount_path = f"camera_mounts[{mount_index}]"
        _check_non_empty_str(mount.link, f"{mount_path}.link")
        _check_position(mount.offset_position, f"{mount_path}.offset_position")
        _check_quat(mount.offset_quat_xyzw, f"{mount_path}.offset_quat_xyzw")
        owners = link_owners.get(mount.link, [])
        if not owners:
            raise SceneError(f"{mount_path}.link: references link {mount.link!r}, which no robot declares.")
        if len(owners) > 1:
            raise SceneError(
                f"{mount_path}.link: ambiguous link name {mount.link!r} (declared by robots: {', '.join(owners)});"
                " it must resolve to exactly one link."
            )


##
# Scalar and vector rule checks — the leaf validators. Every message starts with the field path.
##


def _check_number(data: Any, path: str) -> int | float:
    """Check that ``data`` is a number (bools are not numbers in the schema) and return it."""
    if isinstance(data, bool) or not isinstance(data, (int, float)):
        raise SceneError(f"{path}: expected a number, got {data!r}.")
    return data


def _check_arity(data: Any, length: int, path: str) -> None:
    """Check that ``data`` is an array of exactly ``length`` entries."""
    if isinstance(data, (str, bytes)) or not isinstance(data, (list, tuple)):
        raise SceneError(f"{path}: expected a list of {length} numbers, got {data!r}.")
    if len(data) != length:
        raise SceneError(f"{path}: must have exactly {length} components, got {len(data)}: {list(data)!r}.")


def _check_version(data: Any, path: str) -> None:
    """Check that ``data`` is one of the supported mapping schema versions, exactly."""
    if isinstance(data, bool) or not isinstance(data, int):
        raise SceneError(f"{path}: expected an integer, got {data!r}.")
    if data not in SUPPORTED_MAPPING_VERSIONS:
        supported = ", ".join(str(version) for version in SUPPORTED_MAPPING_VERSIONS)
        raise SceneError(f"{path}: unsupported mapping schema version {data} (this build supports {supported}).")


def _check_axis_conversion(data: Any, path: str) -> None:
    """Check that ``data`` is a known glTF axis-conversion name; an unknown value is never guessed."""
    if data not in GLTF_AXIS_CONVERSIONS:
        raise SceneError(
            f"{path}: unknown glTF axis conversion {data!r} (known: {', '.join(GLTF_AXIS_CONVERSIONS)});"
            " refusing to guess the mesh orientation."
        )


def _check_box_object(scene_object: ObjectSpec, path: str) -> None:
    """Check the v1 placeholder-box fields of one object and that it carries no v2 visuals."""
    _check_shape(scene_object.shape, f"{path}.shape")
    _check_size(scene_object.size, f"{path}.size")
    _check_color(scene_object.color, f"{path}.color")
    _check_no_visuals(scene_object.visuals, path)


def _check_no_visuals(visuals: tuple[VisualSpec, ...], path: str) -> None:
    """Reject v2 visuals on a v1 (placeholder-box) mapping entry."""
    if visuals:
        raise SceneError(f"{path}.visuals: mesh visuals need mapping_version {MESH_MAPPING_VERSION}.")


def _check_no_box_fields(spec: LinkSpec | ObjectSpec, fields: tuple[str, ...], path: str) -> None:
    """Reject v1 placeholder-box fields on a v2 (mesh) mapping entry."""
    for field_name in fields:
        if getattr(spec, field_name) is not None:
            raise SceneError(
                f"{path}.{field_name}: placeholder-box fields need mapping_version {MAPPING_VERSION}; mesh"
                " mappings render visuals."
            )


def _check_non_empty_str(data: Any, path: str) -> None:
    """Check that ``data`` is a non-empty string."""
    if not isinstance(data, str) or not data:
        raise SceneError(f"{path}: expected a non-empty string, got {data!r}.")


def _check_name(data: Any, path: str) -> None:
    """Check that ``data`` is a valid name field: a non-empty string without the ``:`` separator.

    Applies to every name field — robot names, link names, and static/dynamic object names.
    Canonical names join fields with ``:`` (``robot:<robot>:<link>``, ``dynamic:<name>``), so a
    name carrying the separator would make the joined name structurally ambiguous — ``"a:b"``
    on robot ``"r"`` would read the same as ``"b"`` on robot ``"r:a"`` — and is rejected outright.
    """
    _check_non_empty_str(data, path)
    if ":" in data:
        raise SceneError(
            f"{path}: name {data!r} must not contain ':' (canonical names join fields with ':' and would"
            " become ambiguous)."
        )


def _check_shape(data: Any, path: str) -> None:
    """Check that ``data`` is one of the shapes the O3DE Gem can generate."""
    if data not in SUPPORTED_SHAPES:
        raise SceneError(f"{path}: unsupported shape {data!r} (supported shapes: {', '.join(SUPPORTED_SHAPES)}).")


def _check_size(data: Any, path: str) -> None:
    """Check that ``data`` is three positive finite sizes in meters."""
    _check_arity(data, 3, path)
    for index, component in enumerate(data):
        value = _check_number(component, f"{path}[{index}]")
        if not (math.isfinite(value) and value > 0.0):
            raise SceneError(
                f"{path}[{index}]: size components must be positive finite numbers (meters), got {value!r}."
            )


def _check_color(data: Any, path: str) -> None:
    """Check that ``data`` is three finite RGB components in [0, 1]."""
    _check_arity(data, 3, path)
    for index, component in enumerate(data):
        value = _check_number(component, f"{path}[{index}]")
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise SceneError(f"{path}[{index}]: color components must be finite numbers in [0, 1], got {value!r}.")


def _check_position(data: Any, path: str) -> None:
    """Check that ``data`` is three finite coordinates in meters (any sign is valid)."""
    _check_arity(data, 3, path)
    for index, component in enumerate(data):
        value = _check_number(component, f"{path}[{index}]")
        if not math.isfinite(value):
            raise SceneError(f"{path}[{index}]: position components must be finite numbers (meters), got {value!r}.")


def _check_quat(data: Any, path: str) -> None:
    """Check that ``data`` is a quaternion with a non-zero length (weak normalization check)."""
    _check_arity(data, 4, path)
    components = [_check_number(component, f"{path}[{index}]") for index, component in enumerate(data)]
    norm_squared = math.fsum(component * component for component in components)
    if not math.isfinite(norm_squared) or norm_squared <= 0.0:
        raise SceneError(f"{path}: quaternion must be a non-zero 4-vector (x, y, z, w), got {components!r}.")
