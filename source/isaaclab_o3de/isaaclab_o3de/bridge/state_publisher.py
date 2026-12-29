# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene-state publisher and ``load_scene`` message constructor for the O3DE bridge.

The publisher is the pose half of the bridge: each step it pulls the bound objects' transforms
from the scene-data provider, converts them into one binary
:class:`~isaaclab_o3de.bridge.protocol.SceneStateFrame`, and ships the frame over a
:class:`~isaaclab_o3de.bridge.transport.StateChannel`. The mapping decides *what* is published
(via :meth:`~isaaclab_o3de.scene_import.robot_mapping.RobotMapping.iter_state_objects`, the
single consumption entry for state-stream consumers), the provider decides *where the poses
come from*, and this module fixes the order (ascending object id) and the numbering.

Design contracts pinned by the P1 plan:

- **Kitless by construction.** This module never imports :mod:`isaaclab` at module level: Isaac
  Lab types appear only under ``TYPE_CHECKING``, and :meth:`StatePublisher.step` imports
  ``SceneDataFormat`` lazily so a caller that always supplies ``output`` can run the publisher —
  and its unit tests — without Isaac Sim. The provider is consumed duck-typed.
- **The publication device is assumed to be the CPU.** Transforms are read through ``warp``'s
  ``array.numpy()``, which is zero-copy there. On a CUDA publication device the same call
  synchronizes the device once per frame; P1 accepts that cost rather than staging pinned
  copies.
- **``load_scene`` carries the pre-resolved object table.** :func:`build_load_scene_message`
  inlines the id assignment, the placeholder-box spawn parameters, the static objects, and
  the shared-memory layout into one control message, so the O3DE side applies **zero** name
  sorting and zero id logic of its own — it consumes ids exactly as Python computed them. The
  id ordering rules stay a Python-side contract
  (see :mod:`isaaclab_o3de.scene_import.robot_mapping`).
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from isaaclab_o3de.bridge import protocol, transport
from isaaclab_o3de.scene_import import robot_mapping, visual_transforms

if TYPE_CHECKING:
    import warp as wp

    from isaaclab.scene_data import SceneDataFormat
    from isaaclab.scene_data.scene_data_provider import SceneDataProvider

logger = logging.getLogger(__name__)

StateBinding = tuple[robot_mapping.LinkSpec | robot_mapping.ObjectSpec, str, int]
"""One published object as ``(spec, name, object_id)``: the shape the mapping's
:meth:`~isaaclab_o3de.scene_import.robot_mapping.RobotMapping.iter_state_objects` yields."""

ENV_SEGMENT_PATTERN = re.compile(r"/env_\d+/")
"""The ``{ENV_REGEX_NS}`` path segment that tells one environment's copy of an object from another's."""

ROBOT_LINK_KIND = "robot-link"
"""``kind`` of a state-driven robot link in the ``load_scene`` object table."""

DYNAMIC_OBJECT_KIND = "dynamic"
"""``kind`` of a state-driven dynamic object in the ``load_scene`` object table."""

PLACEHOLDER_BOX_SHAPE = "box"
"""``shape`` the O3DE Gem generates for every state-driven robot link (links carry no shape)."""

MAX_AVAILABLE_PATHS_IN_BIND_ERROR = 20
"""Backend transform paths listed in bind()'s absent-path error before truncating.

The listing exists so the caller can see what the backend actually publishes without a
debugger; past this many entries the error names the overflow count instead of every path."""


def expand_bindings_for_envs(
    mapping: robot_mapping.RobotMapping,
    prim_paths: dict[str, str],
    env_ids: Sequence[int],
    available_paths: Iterable[str],
) -> tuple[tuple[StateBinding, ...], dict[str, str], tuple[int, ...]]:
    """Replicate the mapping's env-scoped objects once per visible environment.

    The mapping describes one environment: its prim paths are resolved for a single env (the
    resolver pins ``/env_0/``). An object whose path carries an ``/env_<N>/`` segment exists once
    per environment, so each visible env ``k`` gets its own copy, bound to the same path with the
    segment swapped for ``/env_<k>/``. Objects without the segment (shared scene props) are
    published once.

    Names and ids stay deterministic and collision-free: environment slot ``s`` (the position of
    the env in ``env_ids``) adds ``s * stride`` to every base id, where ``stride`` spans the
    mapping's id range, and the copy's name is ``"<canonical name>@env_<k>"``. When the only
    visible environment is env 0 nothing changes: the original names, ids, and paths are
    returned, so the single-env ``load_scene`` payload is unchanged.

    An environment whose swapped paths the backend does not publish is skipped with a warning
    rather than half-mirrored.

    A dynamic object whose environments spawned different geometry (``env_visuals``,
    ``MultiAssetSpawnerCfg``) gets that environment's own visuals in its copy; an environment it
    does not list keeps the object's default ``visuals`` and is reported once in a warning (the
    mapping was exported for fewer environments than are mirrored).

    Args:
        mapping: The validated scene mapping (one environment's objects).
        prim_paths: Canonical object name to the resolved single-env prim path.
        env_ids: The environments to mirror, in display order; duplicates are dropped.
        available_paths: The backend's transform paths, used to confirm every swapped path exists.

    Returns:
        ``(bindings, prim_paths, env_ids)``: the published objects in ascending id order, their
        name-to-path table (the :meth:`StatePublisher.bind` input), and the environments
        actually mirrored.

    Raises:
        ValueError: If no requested environment can be mirrored.
    """
    base = tuple(mapping.iter_state_objects())
    requested = tuple(dict.fromkeys(int(env_id) for env_id in env_ids))
    env_scoped = {name for _spec, name, _object_id in base if ENV_SEGMENT_PATTERN.search(prim_paths[name])}
    unlisted: dict[str, list[int]] = {}

    def spec_for_env(spec: Any, name: str, env_id: int) -> Any:
        if not isinstance(spec, robot_mapping.ObjectSpec) or not spec.env_visuals:
            return spec
        visuals = spec.visuals_for_env(env_id)
        if visuals is None:
            unlisted.setdefault(name, []).append(env_id)
            return spec
        return dataclasses.replace(spec, visuals=visuals)

    def warn_unlisted() -> None:
        for name, missing_envs in sorted(unlisted.items()):
            logger.warning(
                "%s has per-env visuals but none for env(s) %s; they show its default visuals. Re-export the scene"
                " with at least as many environments as are mirrored.",
                name,
                missing_envs,
            )

    if requested in ((), (0,)) or not env_scoped or not base:
        bindings0 = tuple(
            (spec_for_env(spec, name, 0) if name in env_scoped else spec, name, object_id)
            for spec, name, object_id in base
        )
        warn_unlisted()
        return bindings0, {name: prim_paths[name] for _spec, name, _object_id in base}, (0,)
    available = set(available_paths)
    ids = [object_id for _spec, _name, object_id in base]
    stride = max(ids) - min(ids) + 1
    bindings: list[StateBinding] = []
    paths: dict[str, str] = {}
    mirrored: list[int] = []
    for env_id in requested:
        env_paths = {name: ENV_SEGMENT_PATTERN.sub(f"/env_{env_id}/", prim_paths[name], count=1) for name in env_scoped}
        missing = sorted(path for path in env_paths.values() if path not in available)
        if missing:
            logger.warning(
                "Skipping env %d in the O3DE mirror: the scene data backend publishes no %d of its paths (e.g. %r).",
                env_id,
                len(missing),
                missing[0],
            )
            continue
        slot = len(mirrored)
        mirrored.append(env_id)
        for spec, name, object_id in base:
            if name in env_scoped:
                copy_name = f"{name}@env_{env_id}"
                bindings.append((spec_for_env(spec, name, env_id), copy_name, object_id + slot * stride))
                paths[copy_name] = env_paths[name]
            elif slot == 0:
                bindings.append((spec, name, object_id))
                paths[name] = prim_paths[name]
    if not mirrored:
        raise ValueError(f"none of the visible environments {list(requested)} can be mirrored to O3DE.")
    warn_unlisted()
    bindings.sort(key=lambda binding: binding[2])
    return tuple(bindings), paths, tuple(mirrored)


class StatePublisher:
    """Converts one scene-data transform pull into one numbered state frame, in id order.

    The publisher owns the frame plumbing only: which objects (the mapping's, in ascending id
    order), which poses (the provider's, through the transform mapping created at bind time),
    and which sequence number (an internal counter starting at 1; a failed pull consumes none).

    Lifecycle: construct with a mapping, :meth:`bind` a provider and prim paths once, then call
    :meth:`publish` (or :meth:`step`) per simulation step.

    Args:
        mapping: The validated scene mapping whose state objects will be published.
        bindings: The published objects, when they differ from the mapping's own state objects
            (the per-env copies from :func:`expand_bindings_for_envs`). ``None`` publishes
            :meth:`~isaaclab_o3de.scene_import.robot_mapping.RobotMapping.iter_state_objects`.

    Raises:
        robot_mapping.SceneError: If the mapping violates the schema — bindings are only
            meaningful for a valid mapping, and the check runs before anything is stored.
    """

    def __init__(self, mapping: robot_mapping.RobotMapping, bindings: Sequence[StateBinding] | None = None) -> None:
        self._bindings: tuple[StateBinding, ...] = tuple(mapping.iter_state_objects() if bindings is None else bindings)
        """The bound objects as ``(spec, canonical_name, object_id)`` triples, ascending id."""
        self._sequence = 0
        self._provider: SceneDataProvider | None = None
        self._gather: wp.array | None = None

    def bind(self, provider: SceneDataProvider, prim_paths: dict[str, str]) -> None:
        """Bind the publisher to a scene-data provider through canonical-name-to-prim paths.

        The paths must cover the mapping's state objects exactly — every bound object resolved
        to one existing prim path, and no path left over — and every path must have a native
        publication in the provider's backend. On success the provider's transform mapping is
        created once and reused for every later :meth:`step`.

        The backend's transform layout is frozen for the binding's lifetime: the mapping
        created here is reused by every later step against the layout as it was at bind time.
        If the backend's publication set or order changes at runtime, bind again — a stale
        mapping silently scatters transforms into the wrong slots.

        Args:
            provider: The scene-data provider the transforms are pulled from.
            prim_paths: Canonical object name to prim path.

        Raises:
            ValueError: If the paths do not cover the mapping's state objects exactly (the
                message lists both set differences), if two objects bind the same prim path
                (the pre-check names both canonical names and the path — a native transform
                cannot feed two output slots), or if a bound path has no native publication in
                the backend (the message lists the canonical name, the missing path, and the
                backend's available transform paths, truncated to
                :data:`MAX_AVAILABLE_PATHS_IN_BIND_ERROR`).
        """
        canonical_names = [canonical_name for _spec, canonical_name, _object_id in self._bindings]
        expected = set(canonical_names)
        if set(prim_paths) != expected:
            missing = sorted(expected - set(prim_paths))
            unexpected = sorted(set(prim_paths) - expected)
            raise ValueError(
                "prim_paths must cover the mapping's state objects exactly:"
                f" missing canonical names: {missing}; unexpected canonical names: {unexpected}."
            )
        path_owners: dict[str, str] = {}
        for canonical_name in canonical_names:
            path = prim_paths[canonical_name]
            if path in path_owners:
                raise ValueError(
                    f"two state objects bind the same prim path: {path_owners[path]!r} and"
                    f" {canonical_name!r} both map to {path!r}; a native transform cannot feed"
                    " two output slots."
                )
            path_owners[path] = canonical_name
        available = tuple(provider.backend.transform_paths)
        absent = [
            (canonical_name, prim_paths[canonical_name])
            for canonical_name in canonical_names
            if prim_paths[canonical_name] not in available
        ]
        if absent:
            details = "; ".join(f"{canonical_name!r} -> {path!r}" for canonical_name, path in absent)
            listing = ", ".join(repr(path) for path in available[:MAX_AVAILABLE_PATHS_IN_BIND_ERROR])
            overflow = len(available) - MAX_AVAILABLE_PATHS_IN_BIND_ERROR
            suffix = f" (+{overflow} more)" if overflow > 0 else ""
            raise ValueError(
                "bound prim paths have no native publication in the scene data backend:"
                f" {details}. The backend publishes {len(available)} transform path(s):"
                f" {listing}{suffix}."
            )
        desired_order = [prim_paths[canonical_name] for canonical_name in canonical_names]
        # create_mapping returns a source-indexed index array (native transform i lands at
        # mapping[i], -1 drops it), or None when the backend already publishes in the desired
        # order — both are passed straight back to get_transforms on every step.
        self._gather = provider.create_mapping(desired_order)
        self._provider = provider

    def step(self, sim_time: float, output: SceneDataFormat.Vec3_Quat | None = None) -> protocol.SceneStateFrame | None:
        """Pull the transforms once and assemble one state frame.

        Args:
            sim_time: Simulation time stamp to stamp the frame with, in seconds.
            output: The destination format instance the provider fills. ``None`` (the default)
                lazily constructs a ``SceneDataFormat.Vec3_Quat()`` — the one import of
                :mod:`isaaclab` this module ever performs, and only on this path.

        Every record carries :data:`~isaaclab_o3de.bridge.protocol.FLAG_VISIBLE`: the publisher only
        ships objects the visualizer shows, and the scene data provider exposes no per-body
        visibility of its own, so a published object is a visible one. The O3DE side hides an
        entity whose record clears the bit.

        The frame is stamped with :func:`~isaaclab_o3de.bridge.protocol.wall_clock_ms` so the O3DE
        side can measure publish-to-apply latency.

        Returns:
            The assembled frame, with the objects in ascending id order and the next internal
            sequence number, or ``None`` when the provider has no transforms published yet.

        Raises:
            RuntimeError: If called before :meth:`bind`.
        """
        if self._provider is None:
            raise RuntimeError("StatePublisher.step() called before bind(); bind a provider and prim paths first.")
        if output is None:
            from isaaclab.scene_data import (
                SceneDataFormat,  # noqa: PLC0415 - lazy: keeps this module kitless-importable
            )

            output = SceneDataFormat.Vec3_Quat()
        if not self._provider.get_transforms(output, mapping=self._gather):
            return None  # pre-publication state: nothing to ship, and the sequence is not consumed
        positions = output.positions.numpy()
        orientations = output.orientations.numpy()
        objects = tuple(
            protocol.ObjectState(
                object_id=object_id,
                position=(float(positions[index][0]), float(positions[index][1]), float(positions[index][2])),
                quat_xyzw=(
                    float(orientations[index][0]),
                    float(orientations[index][1]),
                    float(orientations[index][2]),
                    float(orientations[index][3]),
                ),
                flags=protocol.FLAG_VISIBLE,
            )
            for index, (_spec, _canonical_name, object_id) in enumerate(self._bindings)
        )
        self._sequence += 1
        return protocol.SceneStateFrame(
            sequence=self._sequence, sim_time=sim_time, objects=objects, publish_time_ms=protocol.wall_clock_ms()
        )

    def publish(
        self, channel: transport.StateChannel, sim_time: float, output: SceneDataFormat.Vec3_Quat | None = None
    ) -> bool:
        """Assemble one frame with :meth:`step` and ship it over the channel.

        Args:
            channel: The state channel the frame is written to.
            sim_time: Simulation time stamp to stamp the frame with, in seconds.
            output: Optional pre-built destination for :meth:`step`.

        Returns:
            ``True`` if a frame was assembled and written, ``False`` if the provider had no
            transforms published yet (nothing was written; the sequence is not consumed).
        """
        frame = self.step(sim_time, output=output)
        if frame is None:
            return False
        channel.write(frame)
        return True

    def reset(self) -> None:
        """Restart the frame sequence: the next successful step publishes sequence 1 again.

        The caller must send a ``scene_reset`` control message before the next publish. The
        O3DE side caches the newest sequence it has applied and discards every frame whose
        sequence does not advance past it, and only the control message clears that cache —
        there is no cross-transport ordering guarantee between the shared-memory data channel
        and the TCP control channel that could do it implicitly. Skipping the control message
        means O3DE discards every new frame forever: each restart publishes from 1, below the
        cached sequence.

        Bindings, the provider, and the transform mapping are kept after a reset, by design:
        only the counter restarts.
        """
        self._sequence = 0


def build_load_scene_message(
    mapping: robot_mapping.RobotMapping,
    shm: dict[str, Any],
    bindings: Sequence[StateBinding] | None = None,
    env_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build the complete ``load_scene`` control message: the pre-resolved scene table.

    Everything the O3DE side needs to rebuild the scene rides inline: ``mapping_version``
    (which payload layout follows), the state-driven ``objects`` with their final ids (in
    ascending id order), the spawn-once ``statics``, and the ``shm`` block describing the
    shared-memory state channel (as produced by
    :meth:`~isaaclab_o3de.bridge.transport.SharedMemoryStateChannel.describe`). The O3DE side
    performs no name sorting and no id assignment of its own — the ids here are the ids in
    every state frame.

    Mapping version 1 objects and statics carry placeholder-box spawn parameters
    (``shape``/``size``/``color``; statics also ``position``). Mapping version 2 adds the
    ``mesh_assets`` table (``mesh_asset_id``, ``o3de_product``, ``material_slots``; one entry per
    unique geometry, shared by every visual that uses it) and gives every object and static a
    ``visuals`` list instead (see :func:`build_visual_payload`): everything is resolved here —
    the kit axis correction, the ``T · R · S`` split, and the per-slot material values — so the
    O3DE side only spawns what it is told.

    ``load_scene`` currently supports the shared-memory state channel only: the fallback
    channel has no ``describe()`` and exists for CI smoke tests, so there is no ``load_scene``
    payload to construct for it.

    Args:
        mapping: The validated scene mapping to send.
        shm: The shared-memory layout block, carried verbatim into the message.
        bindings: The published objects when they differ from the mapping's state objects (the
            per-env copies from :func:`expand_bindings_for_envs`); ``None`` uses the mapping's.
        env_ids: The mirrored environments: a static that names an ``env`` outside them is not
            spawned. ``None`` spawns every static.

    Returns:
        The ``load_scene`` control message, ready for
        :meth:`~isaaclab_o3de.bridge.transport.ControlChannel.send`.

    Raises:
        robot_mapping.SceneError: If the mapping violates the schema — the message is only
            meaningful for a valid mapping.
    """
    state_objects = mapping.iter_state_objects() if bindings is None else bindings
    if not mapping.is_mesh_mapping:
        objects = [
            {
                "name": canonical_name,
                "id": object_id,
                "kind": ROBOT_LINK_KIND if isinstance(spec, robot_mapping.LinkSpec) else DYNAMIC_OBJECT_KIND,
                "shape": spec.shape if isinstance(spec, robot_mapping.ObjectSpec) else PLACEHOLDER_BOX_SHAPE,
                "size": list(spec.size),
                "color": list(spec.color),
            }
            for spec, canonical_name, object_id in state_objects
        ]
        statics = [
            {
                "name": scene_object.name,
                "shape": scene_object.shape,
                "size": list(scene_object.size),
                "color": list(scene_object.color),
                "position": list(scene_object.position),
            }
            for scene_object in mapping.static_objects
        ]
        return {
            "type": "load_scene",
            "mapping_version": mapping.mapping_version,
            "scene_id": mapping.scene_id,
            "objects": objects,
            "statics": statics,
            "shm": dict(shm),
        }

    mapping.validate()
    legacy_axis = mapping.needs_legacy_axis_fix
    mesh_assets = mapping.mesh_asset_table()
    materials = mapping.material_table()

    def visuals_of(spec: robot_mapping.LinkSpec | robot_mapping.ObjectSpec) -> list[dict[str, Any]]:
        return [build_visual_payload(visual, mesh_assets, materials, legacy_axis) for visual in spec.visuals]

    return {
        "type": "load_scene",
        "mapping_version": mapping.mapping_version,
        "scene_id": mapping.scene_id,
        "mesh_assets": [
            {
                "mesh_asset_id": asset.mesh_asset_id,
                "o3de_product": asset.o3de_product,
                "material_slots": list(asset.material_slots),
            }
            for asset in sorted(mapping.mesh_assets, key=lambda asset: asset.mesh_asset_id)
        ],
        "objects": [
            {
                "name": canonical_name,
                "id": object_id,
                "kind": ROBOT_LINK_KIND if isinstance(spec, robot_mapping.LinkSpec) else DYNAMIC_OBJECT_KIND,
                "visuals": visuals_of(spec),
            }
            for spec, canonical_name, object_id in state_objects
        ],
        "statics": [
            {"name": scene_object.name, "visuals": visuals_of(scene_object)}
            for scene_object in mapping.static_objects
            if env_ids is None or scene_object.env is None or scene_object.env in env_ids
        ],
        "shm": dict(shm),
    }


def build_visual_payload(
    visual: robot_mapping.VisualSpec,
    mesh_assets: dict[str, robot_mapping.MeshAssetSpec],
    materials: dict[str, robot_mapping.MaterialSpec],
    legacy_axis: bool,
    *,
    project_root: str | None = None,
) -> dict[str, Any]:
    """Resolve one mesh visual into its ``load_scene`` entry.

    The entry carries the visual's ``mesh_asset_id`` (looked up in the message's ``mesh_assets``
    table, so shared geometry is named once), its transform split into ``position``,
    ``rotation_xyzw``, and per-axis ``scale`` (``T · R · S``, relative to the owning link or body
    for objects and in world space for statics), and ``materials``: one entry per material slot
    of the mesh that has a material, with the Atom StandardPBR values to apply (``base_color``
    premultiplied with the OmniPBR tint and clamped to [0, 1], ``roughness``, ``metallic``, and
    authored ``base_color_texture`` / ``roughness_texture`` paths, and authored ``uv_scale``;
    a value the material does not author is omitted, keeping the mesh default). A declared
    texture whose file is not on disk
    raises :class:`~isaaclab_o3de.scene_import.robot_mapping.SceneError` instead of emitting a
    color-only entry. Presence of a texture does not omit ``base_color``.

    Args:
        visual: The validated visual.
        mesh_assets: The mapping's mesh assets by id.
        materials: The mapping's materials by path.
        legacy_axis: Right-multiply ``Rz(180°)`` first — the kit v1 axis correction
            (:attr:`~isaaclab_o3de.scene_import.robot_mapping.RobotMapping.needs_legacy_axis_fix`).
        project_root: Directory used to resolve relative exported texture paths; defaults to
            :data:`~isaaclab_o3de.scene_import.robot_mapping.DEFAULT_O3DE_PROJECT_ROOT`.

    Returns:
        The visual's ``load_scene`` entry.
    """
    matrix = visual_transforms.as_mat4(visual.transform)
    if legacy_axis:
        matrix = visual_transforms.matmul(matrix, visual_transforms.RZ_180)
    position, rotation, scale = visual_transforms.decompose_trs(matrix)
    subset_materials = dict(visual.subset_materials)
    slot_materials = []
    for slot in mesh_assets[visual.mesh_asset_id].material_slots:
        if slot == robot_mapping.MESH_MATERIAL_SLOT:
            material_path = visual.material
        else:
            material_path = subset_materials.get(slot[len(robot_mapping.SUBSET_SLOT_PREFIX) :])
        if material_path is None:
            continue
        material = materials[material_path]
        entry: dict[str, Any] = {"slot": slot}
        base_color = material.effective_base_color
        if base_color is not None:
            entry["base_color"] = [min(1.0, component) for component in base_color]
        if material.roughness is not None:
            entry["roughness"] = material.roughness
        if material.metallic is not None:
            entry["metallic"] = material.metallic
        for texture_key in robot_mapping.EXPORTED_TEXTURE_KEYS:
            authored = getattr(material, texture_key)
            if authored is None:
                continue
            resolved = robot_mapping.resolve_exported_texture_path(authored, project_root)
            if not resolved.is_file():
                raise robot_mapping.SceneError(
                    f"materials[{material.path!r}].{texture_key}: mapping declared texture "
                    f"{authored!r} but the file is not at {resolved}."
                )
            entry[texture_key] = authored
        if material.uv_scale is not None:
            # Mapping-authored tiling only. Do not invent uv_scale for materials that omit it.
            entry["uv_scale"] = [float(material.uv_scale[0]), float(material.uv_scale[1])]
        if len(entry) > 1:
            slot_materials.append(entry)
    return {
        "mesh_asset_id": visual.mesh_asset_id,
        "position": list(position),
        "rotation_xyzw": list(rotation),
        "scale": list(scale),
        "materials": slot_materials,
    }
