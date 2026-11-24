# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""O3DE out-of-process visualizer backend.

This module is the assembly point of the O3DE bridge stack: it binds the official
:class:`~isaaclab.visualizers.base_visualizer.BaseVisualizer` lifecycle to the handshake
client (:mod:`isaaclab_o3de.bridge.client`), the shared-memory state channel
(:mod:`isaaclab_o3de.bridge.transport`), the state publisher
(:mod:`isaaclab_o3de.bridge.state_publisher`), and the scene mapping
(:mod:`isaaclab_o3de.scene_import.robot_mapping`). Isaac Lab stays the sole state authority;
the O3DE process consumes state frames and hosts the interactive viewport.

P1 contracts this backend pins:

- **Connect-only.** The O3DE project must already be listening; the visualizer never launches
  or manages the O3DE process. A dropped bridge is reported through
  :meth:`O3DEVisualizer.is_running` and is never auto-reconnected.
- **Mapped scope, every visible env.** The mapping describes one environment; its paths are
  resolved for env 0 (a binding that resolves to no backend transform path fails initialization
  loudly rather than half-syncing), then every env-scoped object is replicated for each visible
  environment the base class's selection (``visible_env_indices``, ``max_visible_envs``) picks —
  see :func:`~isaaclab_o3de.bridge.state_publisher.expand_bindings_for_envs`. The selection is
  fixed at initialization; there is no runtime env switching.
- **Reset ordering.** :meth:`O3DEVisualizer.reset` sends the ``scene_reset`` control message
  *before* restarting the publisher's sequence: the O3DE side caches the newest applied
  sequence and discards every frame that does not advance past it, and only the control
  message clears that gate (there is no cross-transport ordering guarantee to do it
  implicitly). Skipping the message wedges the viewport forever.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab.sim import SimulationContext
from isaaclab.visualizers import VisualizerCfg
from isaaclab.visualizers.base_visualizer import BaseVisualizer
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg

from isaaclab_o3de.bridge import protocol, state_publisher, transport
from isaaclab_o3de.bridge.client import O3DEBridgeClient
from isaaclab_o3de.scene_import import auto_mapping, project_files, robot_mapping

from .o3de_visualizer_cfg import O3DE_PROJECT_CHECK_ENV_VAR, O3DE_PROJECT_PATH_ENV_VAR, O3DEBackendCfg

if TYPE_CHECKING:
    from isaaclab.scene_data import SceneDataProvider
    from isaaclab.sensors.camera import Camera

    from isaaclab_o3de.bridge.client import O3DESession

logger = logging.getLogger(__name__)

DEFAULT_SHM_FILE_NAME = "isaaclab_o3de_state.bin"
"""Legacy default shared-memory file name under the system temp directory.

Superseded by per-mapping derivation (see :func:`_default_shm_path`) so two mappings of
different slot capacities never collide on one machine; kept as the base of the derived names."""

SHM_FRAME_BYTES_ALIGNMENT = 512
"""Slot-capacity alignment: the 13-object example frame is 32 + 13 * 36 = 500 bytes, padded to 512."""


def _default_shm_path(mapping_label: str, mapping: robot_mapping.RobotMapping, object_count: int | None = None) -> Path:
    """Per-mapping default state-file path; the stem isolates slot capacities.

    A shared default file makes a second mapping reject the first one's file (the
    channel validates slot capacity on open, and a still-running O3DE process holds
    the old file mapped, so unlinking it is a silent no-op on Windows). File-sourced
    mappings keep their historical stems. Auto-built scenes partition by object count:
    capacity is a pure function of the count, so ``auto_<count>`` guarantees the
    invariant "same path, same capacity" — same-count scenes share a file safely,
    different-count scenes never collide.

    ``object_count`` is the number of published objects when it differs from the mapping's own
    (multi-env mirroring replicates objects); a file-sourced stem then gains the count as a
    suffix so the invariant holds there too.
    """
    base_count = sum(1 for _ in mapping.iter_state_objects())
    count = base_count if object_count is None else object_count
    if mapping_label == "auto":
        stem = f"auto_{count}"
    else:
        stem = Path(mapping_label).stem or "scene"
        if count != base_count:
            stem = f"{stem}_{count}"
    return Path(tempfile.gettempdir()) / f"isaaclab_o3de_state_{stem}.bin"


CONTROL_POLL_TIMEOUT_S = 0.0
"""Recv budget of the per-step control poll, in seconds: ``0`` is a non-blocking check.

Any positive budget is a sleep on quiet steps (the common case), and Windows rounds even 1 ms
up to a whole ~15.6 ms scheduler tick — which made the poll the dominant cost of every
:meth:`O3DEVisualizer.step`. The transport's recv polls the socket once for a zero budget."""

RECV_TIMEOUT_MARKER = "timed out after"
"""Prefix that marks a recv failure as a quiet channel rather than a dead peer.

The transport raises one exception type,
:class:`~isaaclab_o3de.bridge.transport.O3DEConnectionError`, for both a recv that ran out of
budget and a peer that went away, and the only distinguishing signal is the message. A spent
budget surfaces as ``"Timed out after ... s waiting for a control message from O3DE"`` (the
readability wait raises bare ``TimeoutError``, and on the package's Python >= 3.10 a
``socket.timeout`` *is* ``TimeoutError`` and lands in the same handler) — so the poll matches
that text as a **prefix**, never as a substring: Linux spells a non-local connection death
``"[Errno 110] Connection timed out"``, whose tail carries the same words but must classify as
a disconnect. The poll treats the prefix as silence and re-raises everything else, so
:meth:`O3DEVisualizer.step` can absorb exactly the genuine disconnects."""

AUTO_FRAME_EYE_OFFSET = (2.5, -2.5, 1.5)
"""Eye offset from the look-at [m] of the auto-framed 3/4 view (Z-up world)."""

CAMERA_FOLLOW_DEADBAND_M = 0.005
"""Smallest look-at move [m, per axis] that re-sends the view in follow mode.

Keeps a robot standing still from producing one ``set_camera_view`` per step."""

MAX_PATHS_IN_RESOLVE_ERROR = 20
"""Backend transform paths listed in a resolution error before truncating, as bind() does."""


def _frame_bytes_for(mapping: robot_mapping.RobotMapping, object_count: int | None = None) -> int:
    """Compute the shared-memory slot capacity a mapping's frames need, 512-byte aligned.

    The capacity is the wire size of the largest frame this mapping can publish — the
    32-byte state-frame header plus one 36-byte record per state object — rounded up to
    :data:`SHM_FRAME_BYTES_ALIGNMENT` (the 13-object example: 32 + 13 * 36 = 500, padded to
    512). Sizing from the mapping keeps the channel reusable for any valid scene.

    Args:
        mapping: The mapping whose state frames the channel must carry.
        object_count: The number of published objects when it differs from the mapping's own
            (multi-env mirroring); ``None`` counts the mapping's state objects.

    Returns:
        The slot capacity in bytes.
    """
    if object_count is None:
        object_count = sum(1 for _ in mapping.iter_state_objects())
    wire_bytes = protocol.STATE_HEADER_STRUCT.size + object_count * protocol.OBJECT_RECORD_STRUCT.size
    alignment = SHM_FRAME_BYTES_ALIGNMENT
    return (wire_bytes + alignment - 1) // alignment * alignment


def _env_pin(matches: Sequence[str]) -> str | None:
    """Collapse a multi-env candidate set to the env-0 path, or None when not env variants.

    The ``{ENV_REGEX_NS}`` expansion publishes one path per environment differing only in the
    ``/env_<N>/`` segment (e.g. ``/World/envs/env_0/Robot/trunk`` .. ``env_15/...``). When
    every candidate normalizes to the same string after the segment is masked, they are all
    the same object in different environments: the visualizer pins env 0 (the standard
    single-view convention) instead of reporting ambiguity the user cannot act on.
    """
    masked = [re.sub(r"/env_\d+/", "/env_{E}/", path) for path in matches]
    if len(set(masked)) == 1:
        for path in matches:
            if "/env_0/" in path:
                return path
        return sorted(matches)[0]
    return None


def _live_stage() -> Any:
    """The simulation's USD stage, or ``None`` when there is no simulation context or stage."""
    import isaaclab.sim as sim_utils

    sim = sim_utils.SimulationContext.instance()
    return getattr(sim, "stage", None) if sim is not None else None


def terrain_points_fingerprint(stage: Any, prim_path: str) -> tuple[int, str] | None:
    """``(points, sha256)`` of a USD mesh's mesh-local points as little-endian float32 ``(n, 3)``.

    The same fingerprint the kit's ``scene_to_gltf.points_fingerprint`` records. ``None`` when the
    stage has no such prim or it carries no points.
    """
    import numpy as np

    prim = stage.GetPrimAtPath(prim_path) if stage is not None else None
    if prim is None or not prim.IsValid():
        return None
    attribute = prim.GetAttribute("points")
    value = attribute.Get() if attribute else None
    if value is None:
        return None
    points = np.ascontiguousarray(np.asarray(value, dtype="<f4").reshape(-1, 3))
    return int(points.shape[0]), hashlib.sha256(points.tobytes()).hexdigest()


def check_project_products(
    mapping: robot_mapping.RobotMapping, project: str | os.PathLike[str] | None, found_by: str = ""
) -> None:
    """Refuse a mapping whose model products the O3DE project does not have (no-op when ``project`` is ``None``).

    ``found_by`` says where ``project`` came from (:attr:`ProjectLocation.how`); errors quote it.

    Raises:
        ValueError: If ``project`` is not a folder or a ``mesh_assets[].o3de_product`` is neither
            built in its ``Cache/pc`` nor has its glb source where the product path says
            (:mod:`isaaclab_o3de.scene_import.project_files`).
    """
    if project is None:
        return
    models = [(f"mesh {asset.mesh_asset_id}", asset.o3de_product) for asset in mapping.mesh_assets]
    try:
        missing = project_files.missing_project_files(project, models)
    except FileNotFoundError as error:
        raise ValueError(f"{error} (O3DEBackendCfg.o3de_project_path)") from error
    if missing:
        raise ValueError(
            f"{project_files.format_missing(project, missing)}\n"
            + (f"Project taken from {found_by}.\n" if found_by else "")
            + f"To mirror without this check set {O3DE_PROJECT_CHECK_ENV_VAR}=0."
        )


def project_to_check(
    cfg: O3DEBackendCfg, mapping: robot_mapping.RobotMapping
) -> project_files.ProjectLocation | None:
    """The O3DE project :func:`check_project_products` checks ``mapping`` against, or ``None`` for no check.

    ``None`` when :attr:`O3DEBackendCfg.check_o3de_project` is off or the mapping has no model
    products; :attr:`O3DEBackendCfg.o3de_project_path` when set; otherwise the project
    :func:`~isaaclab_o3de.scene_import.project_files.locate_project` finds. Finding none logs a
    warning (the scene is then mirrored unchecked).

    Raises:
        ValueError: If several candidate projects exist and no running O3DE picks one
            (:class:`~isaaclab_o3de.scene_import.project_files.ProjectLookupError`).
    """
    if not cfg.check_o3de_project:
        logger.info("[O3DEVisualizer] Project check off (check_o3de_project / %s).", O3DE_PROJECT_CHECK_ENV_VAR)
        return None
    if not mapping.mesh_assets:
        return None
    if cfg.o3de_project_path:
        how = f"{O3DE_PROJECT_PATH_ENV_VAR} / O3DEBackendCfg.o3de_project_path"
        logger.info("[O3DEVisualizer] Checking the scene's model products against %s (%s).", cfg.o3de_project_path, how)
        return project_files.ProjectLocation(Path(cfg.o3de_project_path), how)
    try:
        location = project_files.locate_project(cfg.host, cfg.port)
    except project_files.ProjectLookupError as error:
        raise ValueError(
            f"{error} Set {O3DE_PROJECT_PATH_ENV_VAR} (or O3DEBackendCfg.o3de_project_path) to the project,"
            f" or {O3DE_PROJECT_CHECK_ENV_VAR}=0 to mirror without checking the model products."
        ) from error
    if location.path is None:
        logger.warning(
            "[O3DEVisualizer] Model products NOT checked: no O3DE project found (%s). O3DE spawns a visual whose"
            " product is missing without geometry and does not report it here. Set %s to the project folder, or"
            " %s=0 to silence this.",
            location.how,
            O3DE_PROJECT_PATH_ENV_VAR,
            O3DE_PROJECT_CHECK_ENV_VAR,
        )
        return None
    logger.info("[O3DEVisualizer] Checking the scene's model products against %s (%s).", location.path, location.how)
    return location


def check_terrains(mapping: robot_mapping.RobotMapping, stage: Any, *, strict: bool = True) -> None:
    """Refuse to mirror a generated terrain mesh that is not the terrain of this run.

    Isaac Lab's sub-terrain functions draw from NumPy's global random state, so a generated terrain
    is reproducible only under the same environment seed (``env_cfg.seed``); the kit export fixes
    that seed and records a fingerprint of the terrain mesh (:class:`robot_mapping.TerrainSpec`).
    The live mesh at ``terrain.prim_path`` must match it exactly.

    A terrain that cannot be compared (no live stage, or no mesh points at ``terrain.prim_path``)
    is an error by default: O3DE could show a terrain the robots do not walk on, and nothing would
    say so. ``strict=False`` (:attr:`O3DEBackendCfg.strict_terrain_check`) downgrades exactly
    those two cases to warnings; a mesh that differs from the fingerprint is always an error.

    Args:
        mapping: The validated scene mapping.
        stage: The live USD stage, or ``None`` when there is none.
        strict: Whether a terrain that cannot be compared is an error (default) or a warning.

    Raises:
        ValueError: If a terrain static's live mesh differs from its fingerprint (the message names
            the seed to run with), or, with ``strict``, if there is no stage or no mesh at the
            terrain's prim path.
    """
    terrains = [(spec.name, spec.terrain) for spec in mapping.static_objects if spec.terrain is not None]
    if not terrains:
        return
    relax = "set O3DEBackendCfg.strict_terrain_check=False to mirror it unchecked"

    def uncheckable(message: str) -> None:
        if strict:
            raise ValueError(f"scene mapping {mapping.scene_id!r}: {message}; {relax}.")
        logger.warning("%s; not checked (strict_terrain_check is off).", message)

    if stage is None:
        names = ", ".join(repr(name) for name, _terrain in terrains)
        uncheckable(f"there is no USD stage to compare the generated terrain static(s) {names} with")
        return
    for name, terrain in terrains:
        live = terrain_points_fingerprint(stage, terrain.prim_path)
        if live is None:
            uncheckable(
                f"static {name!r} is a generated terrain (seed {terrain.seed}), but the live stage has no mesh"
                f" points at {terrain.prim_path}"
            )
            continue
        if live != (terrain.points, terrain.points_sha256):
            raise ValueError(
                f"scene mapping {mapping.scene_id!r}: static {name!r} is a generated terrain exported with seed"
                f" {terrain.seed} ({terrain.points} points), but this run's terrain at {terrain.prim_path} differs"
                f" ({live[0]} points); O3DE would show a different terrain than the robots walk on. Run the task with"
                f" --seed {terrain.seed} (or the hydra override env.seed={terrain.seed}), or re-export the scene with"
                " export_isaaclab_scene.py --seed matching this run."
            )


def _resolve_prim_paths(
    mapping: robot_mapping.RobotMapping,
    backend_paths: Sequence[str],
    overrides: dict[str, str] | None,
) -> dict[str, str]:
    """Resolve every state object's prim path against the backend's transform paths.

    Each binding matches the unique backend path ending with ``/{short name}``, where the
    short name is the canonical name's last segment (``panda_link0`` for
    ``robot:franka:panda_link0``). ``overrides`` entries (canonical name -> full path) bypass
    the match for their object. Nothing is guessed per asset: an ambiguous or missing match is
    a configuration error, and the failure lists every broken binding together with the
    backend's available paths so the mismatch is diagnosable in place.

    Multi-environment backends are the one sanctioned exception: candidates that differ only
    in the ``/env_<N>/`` segment are the same object per environment, and the env-0 path is
    pinned automatically (see :func:`_env_pin`), so a task run with many environments still
    visualizes its first environment without manual overrides.

    Args:
        mapping: The validated scene mapping whose state objects need prim paths.
        backend_paths: The scene data backend's native transform paths, in publication order.
        overrides: Optional canonical name to full prim path pins from the visualizer cfg.

    Returns:
        Canonical object name to prim path, covering the mapping's state objects exactly.

    Raises:
        ValueError: If an override names a canonical object the mapping does not carry, or if
            any binding has no unique suffix match — the message names every failing object,
            its candidates or the backend's path listing, and the override escape hatch.
    """
    canonical_names = [canonical_name for _spec, canonical_name, _object_id in mapping.iter_state_objects()]
    if overrides:
        unknown = sorted(set(overrides) - set(canonical_names))
        if unknown:
            raise ValueError(
                f"prim_path_overrides names canonical objects the mapping does not carry: {unknown}."
                f" The mapping's state objects are: {sorted(canonical_names)}."
            )
    resolved: dict[str, str] = {}
    failures: list[str] = []
    for canonical_name in canonical_names:
        if overrides and canonical_name in overrides:
            resolved[canonical_name] = overrides[canonical_name]
            continue
        short_name = canonical_name.rsplit(":", 1)[-1]
        suffix = f"/{short_name}"
        matches = sorted(path for path in backend_paths if path.endswith(suffix))
        if not matches:
            failures.append(f"{canonical_name!r} (short name {short_name!r}): no transform path ends with {suffix!r}")
            continue
        if len(matches) > 1:
            pinned = _env_pin(matches)
            if pinned is None:
                failures.append(
                    f"{canonical_name!r} (short name {short_name!r}): {len(matches)} transform paths end with"
                    f" {suffix!r}: {matches}"
                )
                continue
            matches = [pinned]
        resolved[canonical_name] = matches[0]
    if failures:
        listing = ", ".join(repr(path) for path in backend_paths[:MAX_PATHS_IN_RESOLVE_ERROR])
        overflow = len(backend_paths) - MAX_PATHS_IN_RESOLVE_ERROR
        overflow_note = f" (+{overflow} more)" if overflow > 0 else ""
        raise ValueError(
            f"could not resolve prim paths for the scene mapping {mapping.scene_id!r}: {'; '.join(failures)}."
            " Pin exact paths with cfg.prim_path_overrides (canonical name -> full prim path)."
            f" The scene data backend publishes {len(backend_paths)} transform path(s): {listing}{overflow_note}."
        )
    return resolved


def resolve_mapping_for_scene(
    mapping_resource: str,
    prim_path_overrides: dict[str, str] | None,
    provider: Any,
    mappings_dir: str | os.PathLike[str],
) -> tuple[robot_mapping.RobotMapping, dict[str, str], str]:
    """Resolve the mapping to mirror: explicit file, best matching file, or auto-built.

    Returns ``(mapping, canonical_name -> prim_path, label)`` where *label* names the
    provenance for logging: the mapping file's name when a file was used, else "auto".

    Raises:
        ValueError: If the scene data backend publishes no transform paths, or if a prim path
            cannot be resolved uniquely for a state object of a file-sourced mapping.
        robot_mapping.SceneError: If a used mapping file violates the schema, or
            :class:`OSError` if it cannot be read — both propagate from the schema loader
            (:func:`robot_mapping.load`).
    """
    paths = tuple(provider.backend.transform_paths)
    if not paths:
        raise ValueError("the scene data backend publishes no transform paths; nothing can be mirrored to O3DE.")
    file_name: str | None = mapping_resource
    if mapping_resource == "auto":
        file_name = auto_mapping.match_existing_mapping(paths, mappings_dir)
    if file_name is not None:
        mapping = robot_mapping.load(Path(mappings_dir) / file_name)
        return mapping, _resolve_prim_paths(mapping, paths, prim_path_overrides), file_name
    bounds = getattr(provider.backend, "body_bounds", None)
    bounds_dict = dict(zip(paths, bounds, strict=True)) if bounds is not None else {}
    data, prim_paths = auto_mapping.build_auto_mapping_dict(paths, bounds_dict, provider.get_interactive_scene())
    return auto_mapping.parse_mapping(data), prim_paths, "auto"


def _dump_mapping(mapping: robot_mapping.RobotMapping, dump_dir: Path, label: str) -> None:
    """Serialize the resolved mapping as an editable, schema-valid JSON for hand-tuning.

    Dynamic objects with no authored position omit the key entirely (the schema rejects
    ``null`` positions, so omitting is what keeps the dump reloadable). Mesh mappings (schema
    v2) only ever come from a file, which is already the editable form, so they are not dumped.
    """
    if mapping.is_mesh_mapping:
        logger.info("Not dumping the %s mapping: mesh mappings are edited in their source file", label)
        return

    def _object_entry(obj: robot_mapping.ObjectSpec) -> dict:
        entry = {"name": obj.name, "shape": obj.shape, "size": list(obj.size), "color": list(obj.color)}
        if obj.position is not None:
            entry["position"] = list(obj.position)
        return entry

    dump_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "mapping_version": robot_mapping.MAPPING_VERSION,
        "scene_id": mapping.scene_id,
        "robots": [
            {
                "name": robot.name,
                "links": [
                    {"link": link.link, "size": list(link.size), "color": list(link.color)} for link in robot.links
                ],
            }
            for robot in mapping.robots
        ],
        "static_objects": [_object_entry(obj) for obj in mapping.static_objects],
        "dynamic_objects": [_object_entry(obj) for obj in mapping.dynamic_objects],
        "camera_mounts": [
            {
                "link": mount.link,
                "offset_position": list(mount.offset_position),
                "offset_quat_xyzw": list(mount.offset_quat_xyzw),
            }
            for mount in mapping.camera_mounts
        ],
    }
    file_name = label if label.endswith(".json") else f"{label}.json"
    target = dump_dir / file_name
    target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    logger.info("Dumped the %s mapping to %s", label, target)


def _format_env_ids(env_ids: Sequence[int]) -> str:
    """Render the mirrored env ids compactly for the initialization table."""
    if len(env_ids) > 1 and list(env_ids) == list(range(env_ids[0], env_ids[0] + len(env_ids))):
        return f"{len(env_ids)} (env_{env_ids[0]}..env_{env_ids[-1]})"
    return f"{len(env_ids)} ({', '.join(f'env_{env_id}' for env_id in env_ids)})"


def _is_vec3(value: Any) -> bool:
    """Check that ``value`` is a 3-vector of JSON numbers (bools are not numbers)."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(isinstance(component, (int, float)) and not isinstance(component, bool) for component in value)
    )


class O3DEVisualizer(BaseVisualizer):
    """Visualizer backend that mirrors the scene state into an O3DE process's viewport.

    Lifecycle: the framework constructs the backend from
    :class:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEBackendCfg`, calls
    :meth:`initialize` once, drives :meth:`step` per render step, and finally calls
    :meth:`close` (registered with ``atexit`` as a safety net, as the sibling backends do).

    ``initialize`` binds the scene data provider and the base class's environment selection, then
    builds the bridge: it resolves the scene mapping (an explicit file, the best matching
    shipped file, or a run-time auto build), resolves every state object's prim path (unique
    suffix match, ``cfg.prim_path_overrides`` pins), opens the shared-memory state channel
    sized for the mapping, connects the handshake client, ships the fully pre-resolved
    ``load_scene`` table, and binds the state publisher.

    ``step`` accumulates the backend's ``_sim_time``, drains at most one control message
    from the O3DE side, and publishes one numbered state frame over the shared-memory
    channel. Incoming control vocabulary: ``pause`` (``value`` bool) sets the flag both pause
    queries answer (P1 has one pause button; viewport-only freeze lands in P1.5),
    ``reset_request`` arms the inherited consume-once reset flag, and ``set_camera_view``
    (``eye``/``target``) applies through this backend's own camera API. Anything a live
    control channel raises during a step other than a quiet-channel timeout logs a warning
    and stops the bridge — no auto-reconnect; a training loop that polls
    :meth:`is_running` exits cleanly.

    The O3DE process is external and must already be listening (connect-only; there is no
    launcher in P1). Scene scope is one mapped scene, replicated for every visible environment
    (``max_visible_envs`` caps the count); markers and live plots are not supported.
    """

    def _backend(self) -> O3DEBackendCfg:
        """Return the O3DE backend config attached to the shared visualizer cfg."""
        backend = self.cfg.backend
        if not isinstance(backend, O3DEBackendCfg):
            raise TypeError(
                "O3DEVisualizer requires VisualizerCfg.backend to be O3DEBackendCfg, "
                f"got {type(backend)!r}."
            )
        return backend

    def __init__(self, cfg: VisualizerCfg) -> None:
        """Initialize the backend's bridge state.

        Args:
            cfg: Shared visualizer configuration whose ``backend`` is an ``O3DEBackendCfg``.
        """
        super().__init__(cfg)
        if self.cfg.backend.mode != "legacy":
            raise ValueError("O3DEVisualizer is legacy-only; select mode=legacy explicitly")

        self._client: O3DEBridgeClient | None = None
        self._session: O3DESession | None = None
        self._channel: transport.SharedMemoryStateChannel | None = None
        self._publisher: state_publisher.StatePublisher | None = None
        self._mapping: robot_mapping.RobotMapping | None = None
        self._mirrored_env_ids: tuple[int, ...] = ()
        self._focus_ids: frozenset[int] = frozenset()
        """Ids of the first mirrored environment's objects (plus shared ones): the camera's subject."""
        """The environments mirrored to O3DE, in slot order (slot 0 keeps the mapping's own ids)."""
        self._bridge_alive = False
        self._paused = False
        self._camera_view: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self._followed_target: tuple[float, ...] | None = None
        """The look-at the camera was last aimed at by auto-framing (the follow-mode deadband reference)."""
        self._sim_time = 0.0
        """Accumulated simulation time [s] stamped on every published frame."""

    def initialize(self, sim: SimulationContext, *, cameras: list[PerspectiveCameraCfg | Camera]) -> None:
        """Bind the simulation, then connect the bridge and load the mapped scene.

        Implements the abstract :meth:`BaseVisualizer.initialize`: the base class stores the
        simulation and applies its environment selection, then this backend performs the
        bridge half: resolve the scene mapping (an explicit file, the best matching shipped
        file, or a run-time auto build), resolve prim paths (fail fast on ambiguity or missing
        bindings — no silent half-sync), open the shared-memory state channel, connect the
        handshake client, send the pre-resolved ``load_scene`` table, and bind the publisher.
        The O3DE process must already be listening. This visualizer is not a camera renderer.

        Args:
            sim: Simulation owner used to resolve the scene data provider.
            cameras: Resolved perspective settings and borrowed scene sensors, in display order.

        Raises:
            RuntimeError: If ``scene_data_provider`` is ``None``.
            ValueError: If the scene data backend publishes no transform paths, if a prim path
                cannot be resolved uniquely for every state object, or if
                ``cfg.prim_path_overrides`` names an object the mapping does not carry, or if a
                terrain static's live mesh differs from the exported one or cannot be compared
                (:func:`check_terrains`, :attr:`O3DEBackendCfg.strict_terrain_check`), or if
                a model product is not in the O3DE project (:func:`project_to_check`,
                :func:`check_project_products`; on by default, :attr:`O3DEBackendCfg.check_o3de_project`),
                or several candidate projects exist and none is running.
            transport.O3DEConnectionError: If the connect or the handshake fails, or the
                shared-memory state file at the configured path is unusable.
        """
        if self._is_initialized:
            return
        provider = None if sim is None else sim.get_scene_data_provider()
        if provider is None:
            raise RuntimeError(
                "O3DE visualizer requires a scene_data_provider from sim.get_scene_data_provider()."
            )
        super().initialize(sim, cameras=cameras)
        provider = self._sim.get_scene_data_provider()
        backend = self._backend()
        mappings_dir = Path(robot_mapping.__file__).parent / "mappings"
        mapping, prim_paths, mapping_label = resolve_mapping_for_scene(
            backend.mapping_resource, backend.prim_path_overrides, provider, mappings_dir
        )
        check_terrains(mapping, _live_stage(), strict=backend.strict_terrain_check)
        project = project_to_check(backend, mapping)
        if project is not None:
            check_project_products(mapping, project.path, project.how)
        dump_dir = os.environ.get("O3DE_MAPPING_DUMP_DIR")
        if dump_dir:
            _dump_mapping(mapping, Path(dump_dir), mapping_label)
        bindings, prim_paths, mirrored_env_ids = state_publisher.expand_bindings_for_envs(
            mapping, prim_paths, self._visible_env_ids(provider), provider.backend.transform_paths
        )
        object_count = len(bindings)
        channel_path = (
            Path(backend.shm_path)
            if backend.shm_path is not None
            else _default_shm_path(mapping_label, mapping, object_count)
        )
        channel = transport.SharedMemoryStateChannel(channel_path, frame_bytes=_frame_bytes_for(mapping, object_count))
        session: O3DESession | None = None
        try:
            client = O3DEBridgeClient(backend.host, backend.port)
            session = client.connect(timeout_s=backend.connect_timeout_s, mapping_version=mapping.mapping_version)
            session.send_control(
                state_publisher.build_load_scene_message(mapping, channel.describe(), bindings, mirrored_env_ids)
            )
            publisher = state_publisher.StatePublisher(mapping, bindings)
            publisher.bind(provider, prim_paths)
        except BaseException:
            if session is not None:
                session.close()
            channel.close()  # unmap only; the file stays reusable (its layout validates on reopen)
            raise
        self._mapping = mapping
        self._mirrored_env_ids = mirrored_env_ids
        # Slot 0 keeps the mapping's own ids (see expand_bindings_for_envs): the camera frames
        # that environment, not the centroid of the whole env grid.
        base_ids = {object_id for _spec, _name, object_id in mapping.iter_state_objects()}
        self._focus_ids = frozenset(object_id for _spec, _name, object_id in bindings if object_id in base_ids)
        self._client = client
        self._session = session
        self._channel = channel
        self._publisher = publisher
        self._bridge_alive = True
        self._is_initialized = True
        self._auto_frame_pending = bool(backend.auto_frame_camera)
        atexit.register(self.close)
        self._log_initialization_table(
            logger=logger,
            title="O3DEVisualizer Configuration",
            rows=[
                ("host", backend.host),
                ("port", backend.port),
                ("connect_timeout_s", backend.connect_timeout_s),
                ("mapping_resource", backend.mapping_resource),
                ("mapping_source", mapping_label),
                ("scene_id", mapping.scene_id),
                ("visible_envs", _format_env_ids(mirrored_env_ids)),
                ("state_objects", len(prim_paths)),
                ("static_objects", len(mapping.static_objects)),
                ("shm_path", str(channel_path)),
                ("slot_bytes", channel.describe()["slot_bytes"]),
                ("prim_path_overrides", len(backend.prim_path_overrides or {})),
                ("camera_follow", backend.camera_follow),
            ],
        )

    def _visible_env_ids(self, provider: Any) -> list[int]:
        """Resolve the environments to mirror from the base selection and ``max_visible_envs``.

        Follows the same rules as the Newton-based visualizers' contiguous resolver: the base
        class's selection (an explicit ``visible_env_indices`` list, or a random sample when
        ``randomly_sample_visible_envs`` is set) is deduplicated and capped at
        ``max_visible_envs``; with no selection the first ``max_visible_envs`` environments
        are mirrored (all of them when the cap is ``None``). A provider without environments,
        or a selection that comes out empty, mirrors env 0 only.
        """
        num_envs = int(getattr(provider, "num_envs", 0) or 0)
        cap = self.cfg.max_visible_envs
        if self._env_ids is not None:
            env_ids = list(dict.fromkeys(self._env_ids))
            if cap is not None:
                env_ids = env_ids[: max(0, int(cap))]
        elif num_envs > 0:
            env_ids = list(range(num_envs if cap is None else min(int(cap), num_envs)))
        else:
            env_ids = []
        if not env_ids:
            env_ids = [0]
        return env_ids

    def step(self, dt: float) -> None:
        """Advance the mirror by one step: accumulate time, poll controls, publish a frame.

        A dead or closed bridge steps quietly: no exception, no reconnect attempt, no publish.
        The only transport failure absorbed as silence is the control poll's quiet-channel
        timeout; every other :class:`~isaaclab_o3de.bridge.transport.O3DEConnectionError`
        logs a warning and marks the bridge dead, which :meth:`is_running` reports.

        Args:
            dt: Time step in seconds, accumulated into ``_sim_time`` and stamped on every
                published frame.
        """
        if not self._is_initialized or self._is_closed:
            return
        self._sim_time += dt
        if not self._bridge_alive:
            return
        publisher, channel, session = self._publisher, self._channel, self._session
        if publisher is None or channel is None or session is None:
            return  # defensive: initialize() sets all three before flipping _is_initialized
        try:
            self._poll_control_message(session)
            published = publisher.publish(channel, sim_time=self._sim_time)
            if published and (self._auto_frame_pending or self._backend().camera_follow):
                self._auto_frame_camera(channel)
        except transport.O3DEConnectionError as error:
            logger.warning("O3DE bridge disconnected; the visualizer stops publishing: %s", error)
            self._bridge_alive = False

    def _auto_frame_camera(self, channel: Any) -> None:
        """Aim the O3DE viewport at the scene, using the frame just published.

        Reads the newest frame back through the channel (the writer is this process, so the
        read is coherent), centers on the mean position of the first mirrored environment's
        objects, and applies a fixed 3/4 view offset. By default this runs once: the user owns
        the camera afterwards, so later messages can never fight manual fly-camera input.

        With :attr:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEBackendCfg.camera_follow`
        it runs after every published frame and re-sends the view whenever the look-at moved by
        more than :data:`CAMERA_FOLLOW_DEADBAND_M`, keeping the eye-to-target offset of the
        current view (so a view set through :meth:`set_camera_view` keeps its angle and distance).
        """
        self._auto_frame_pending = False
        read_latest = getattr(channel, "read_latest", None)
        if read_latest is None:
            return
        try:
            frame = read_latest()
        except transport.O3DEConnectionError:
            return
        if frame is None or not frame.objects:
            return
        subjects = [obj for obj in frame.objects if obj.object_id in self._focus_ids] or list(frame.objects)
        count = len(subjects)
        mean = [0.0, 0.0, 0.0]
        for obj in subjects:
            for axis in range(3):
                mean[axis] += obj.position[axis]
        lookat = tuple(value / count for value in mean)
        offset = AUTO_FRAME_EYE_OFFSET
        if self._camera_view is not None and self._followed_target is not None:
            if all(abs(lookat[axis] - self._followed_target[axis]) <= CAMERA_FOLLOW_DEADBAND_M for axis in range(3)):
                return
            view_eye, view_target = self._camera_view
            offset = tuple(view_eye[axis] - view_target[axis] for axis in range(3))
        eye = tuple(lookat[axis] + offset[axis] for axis in range(3))
        self.set_camera_view(eye=eye, target=lookat)
        self._followed_target = lookat
        self._auto_frame_pending = False

    def close(self) -> None:
        """Shut the bridge down. Idempotent, and never raises.

        The first call sends exactly one ``shutdown`` message (the session skips it only when
        the heartbeat already reported the peer dead — an undeliverable send) and closes the
        session, then unmaps the shared-memory state channel. The backing file is kept: the
        O3DE process may still hold a mapping of it, and a later construction validates and
        reuses the file's layout.
        """
        if self._is_closed:
            return
        session, channel = self._session, self._channel
        try:
            if session is not None:
                session.close()
            if channel is not None:
                channel.close()
            self._session = None
            self._client = None
            self._channel = None
            self._publisher = None
            self._mapping = None
            self._bridge_alive = False
        finally:
            # 45 BaseVisualizer.close() releases _sim and marks the visualizer closed.
            super().close()

    def reset(self, soft: bool = False) -> None:
        """Reset the stream: clear the O3DE sequence gate, then restart the publisher.

        The ordering is the contract: the ``scene_reset`` control message must be on the wire
        before the publisher's next sequence-1 frame, because the O3DE side caches the newest
        applied sequence and would otherwise discard the restarted stream forever. ``soft`` is
        accepted for the base class's signature but does not change P1 behavior — both reset
        paths restart the stream, so both need the gate cleared. A dead bridge skips the send
        (it could not be delivered) but still restarts the local publisher, keeping the
        sequence aligned with what a reconnect would need.

        Args:
            soft: Whether to perform a soft reset (no effect in P1).
        """
        super().reset(soft)
        if not self._is_initialized or self._is_closed:
            return
        if self._bridge_alive:
            session = self._session
            if session is not None:
                try:
                    session.send_control({"type": "scene_reset"})
                except transport.O3DEConnectionError as error:
                    logger.warning("O3DE bridge disconnected while sending scene_reset: %s", error)
                    self._bridge_alive = False
        if self._publisher is not None:
            self._publisher.reset()

    def is_running(self) -> bool:
        """Check whether the O3DE bridge session is still worth stepping.

        Returns:
            ``True`` only while the backend is initialized, not closed, not marked dead by a
            transport failure, and the session's heartbeat still reaches the peer.
        """
        if not self._is_initialized or self._is_closed or not self._bridge_alive:
            return False
        session = self._session
        return session is not None and session.heartbeat_alive

    def is_training_paused(self) -> bool:
        """Check whether the O3DE side's pause button is holding the physics back.

        Returns:
            ``True`` while the latest ``pause`` control message asked to pause.
        """
        return self._paused

    def is_rendering_paused(self) -> bool:
        """Check whether rendering is paused by viewer controls.

        P1 has one pause button and both pause queries answer it; freezing the viewport
        without pausing physics is a P1.5 refinement.

        Returns:
            ``True`` while the latest ``pause`` control message asked to pause.
        """
        return self._paused

    def set_camera_view(
        self, eye: tuple[float, float, float] | list[float], target: tuple[float, float, float] | list[float]
    ) -> None:
        """Set the O3DE viewport camera's eye and target.

        This is the official camera API the framework drives (e.g.
        :meth:`~isaaclab.sim.SimulationContext.set_camera_view`): the backend stores the view
        and forwards it to the O3DE viewport as a ``set_camera_view`` control message. An
        incoming ``set_camera_view`` from the O3DE side dispatches here too, so both
        directions share one code path and one stored view. A dead bridge stores the view
        and skips the forward; a failing forward marks the bridge dead instead of raising.

        Args:
            eye: Camera eye position.
            target: Camera look-at target.
        """
        eye_tuple = (float(eye[0]), float(eye[1]), float(eye[2]))
        target_tuple = (float(target[0]), float(target[1]), float(target[2]))
        self._camera_view = (eye_tuple, target_tuple)
        session = self._session
        if not self._bridge_alive or session is None:
            return
        try:
            session.send_control({"type": "set_camera_view", "eye": list(eye_tuple), "target": list(target_tuple)})
        except transport.O3DEConnectionError as error:
            logger.warning("O3DE bridge disconnected while sending set_camera_view: %s", error)
            self._bridge_alive = False

    def supports_markers(self) -> bool:
        """Check if the visualizer supports VisualizationMarkers.

        Returns:
            ``False`` — the O3DE Gem generates placeholder-box geometry from the scene mapping
            in P1; marker support is a post-P1 evaluation.
        """
        return False

    def _poll_control_message(self, session: O3DESession) -> None:
        """Drain at most one incoming control message; a quiet channel is silence, not death.

        The transport raises the same exception type for a recv that ran out of budget and
        for a peer that went away, and only the message text separates them (see
        :data:`RECV_TIMEOUT_MARKER`): the timeout is the routine no-message case — its
        message *starts with* the marker — and returns silently, everything else propagates
        so :meth:`step` can absorb it as a disconnect.

        Args:
            session: The live bridge session to poll.
        """
        try:
            message = session.recv_control(timeout_s=CONTROL_POLL_TIMEOUT_S)
        except transport.O3DEConnectionError as error:
            if str(error).lower().startswith(RECV_TIMEOUT_MARKER):
                return
            raise
        self._apply_control_message(message)

    def _apply_control_message(self, message: dict[str, Any]) -> None:
        """Apply one control message from the O3DE side; unknown types are logged and ignored.

        Args:
            message: The decoded control message; ``type`` selects the handler.
        """
        message_type = message.get("type")
        if message_type == "pause":
            # A bare "pause" (no value) means pause: the button was pressed, not released.
            self._paused = bool(message.get("value", True))
        elif message_type == "reset_request":
            self._reset_requested = True
        elif message_type == "set_camera_view":
            eye, target = message.get("eye"), message.get("target")
            if not _is_vec3(eye) or not _is_vec3(target):
                logger.warning("Ignoring a malformed set_camera_view message from O3DE: %r", message)
                return
            self.set_camera_view(eye, target)
        else:
            logger.debug("Ignoring an unknown control message from O3DE: %r", message)
