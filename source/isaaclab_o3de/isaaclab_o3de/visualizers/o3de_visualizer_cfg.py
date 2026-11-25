# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the O3DE visualizer."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal

from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg

if TYPE_CHECKING:
    from .o3de_visualizer import O3DEVisualizer

MAPPING_RESOURCE_ENV_VAR = "O3DE_MAPPING_RESOURCE"
"""Environment variable overriding :attr:`O3DEBackendCfg.mapping_resource` at construction.

Lets launchers (e.g. the interactive menu) select the scene mapping without a Hydra override
path into the visualizer config; set it before this package is imported, since task presets
construct their default config instance at import time."""

O3DE_PROJECT_PATH_ENV_VAR = "ISAACLAB_O3DE_PROJECT_PATH"
"""Environment variable setting :attr:`O3DEBackendCfg.o3de_project_path` at construction (when non-empty)."""

O3DE_PROJECT_CHECK_ENV_VAR = "ISAACLAB_O3DE_PROJECT_CHECK"
"""Environment variable setting :attr:`O3DEBackendCfg.check_o3de_project` at construction.

``0`` / ``false`` / ``no`` / ``off`` turn the project check off, ``1`` / ``true`` / ``yes`` / ``on`` on."""

CAMERA_FOLLOW_ENV_VAR = "O3DE_CAMERA_FOLLOW"
"""Environment variable enabling :attr:`O3DEBackendCfg.camera_follow` at construction.

``1``/``true``/``yes``/``on`` (any case) enable it and ``0``/``false``/``no``/``off`` disable it;
the launch menu's camera-follow switch sets it, like :data:`MAPPING_RESOURCE_ENV_VAR`."""

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})
_FALSY = frozenset({"0", "false", "no", "off"})


@configclass
class O3DEBackendCfg(VisualizerBackendCfg):
    """Configuration for the native host or explicitly selected legacy visualizer.

    The backend runs in **connect-only mode** in P1: the O3DE project (with the
    ``IsaacLabBridge`` Gem) must already be running and listening on the control channel
    before :meth:`~isaaclab_o3de.visualizers.o3de_visualizer.O3DEVisualizer.initialize` is
    called — launching the O3DE process from Python is out of P1's scope, so there is no
    launcher command field here.

    The scene the backend mirrors is defined by a mapping file shipped inside the Python
    package (see :attr:`mapping_resource`) or built at run time. The mapping describes one
    environment; every visible environment (see :attr:`max_visible_envs`) gets its own copy
    of the env-scoped objects in the O3DE scene.
    """

    mode: Literal["native", "legacy"] = "legacy"
    """Select native explicitly. The legacy default preserves existing presets; neither mode falls back."""

    native_objects: list[dict] = []
    """Explicit provider paths and cached visual products; see NativeSceneBinding."""

    native_auto_mapping: bool = False
    """Opt-in complete provider/clone-source binding through existing export resources."""

    native_mapping_path: str | None = None
    """Existing Lift clone-source manifest; exclusive with explicit ``native_objects``."""

    native_disable_remote_console: bool = False
    """Disable and verify RemoteConsole immediately after creating this owned native host."""

    native_log_path: str = ""
    """Optional host log directory. Does not change environment variables or DLL dependencies."""

    class_type: type[O3DEVisualizer] | str = "{DIR}.o3de_visualizer:O3DEVisualizer"
    """Visualizer implementation class."""

    visualizer_type: str = "o3de"
    """Type identifier for the O3DE visualizer."""

    host: str = "127.0.0.1"
    """Host the O3DE bridge control channel listens on."""

    port: int = 7432
    """Port the O3DE bridge control channel listens on (the bridge transport's default port)."""

    mapping_resource: str = "auto"
    """Mapping source, resolved inside ``isaaclab_o3de/scene_import/mappings/``.

    ``"auto"`` (default) first picks the best shipped mapping file whose state objects
    the running scene fully covers; when none matches, the mapping is built at run time
    from the scene data backend's transform paths plus the interactive scene (terrain
    slab, visual-only spawns). An explicit file name keeps the fail-fast file behavior
    of P1 and bypasses matching."""

    prim_path_overrides: dict[str, str] | None = None
    """Canonical name to full prim path pins, bypassing the suffix match.

    By default each state object binds the unique backend transform path ending with its
    canonical short name (the last ``:``-separated segment, e.g. ``panda_link0`` for
    ``robot:franka:panda_link0``); an ambiguous or missing match fails initialization with
    the candidates or the backend's paths listed. Pin exact paths here to resolve ambiguity
    (e.g. a multi-environment backend publishing one path per env). Overrides apply to
    file-based mappings only; auto-built bindings are exact and ignore them."""

    shm_path: str | None = None
    """Backing file of the shared-memory state channel.

    ``None`` derives the file from the resolved mapping's identity under the system temp
    directory: ``isaaclab_o3de_state_<file stem>.bin`` for a file-sourced mapping and
    ``isaaclab_o3de_state_auto_<object count>.bin`` for an auto-built one, so two mappings
    whose slot capacities differ never collide on one file. An existing file of the same
    layout is validated and reused across runs; one sized for a different mapping (another
    slot capacity) is rejected loudly — point this field at a per-scene file when switching
    mappings on one machine."""


    connect_timeout_s: float = 5.0
    """Timeout for the TCP connect and the handshake response, in seconds."""

    auto_frame_camera: bool = True
    """After the first published frame, aim the O3DE viewport camera at the scene.

    Task scenes spawn far from the DefaultLevel camera (e.g. the A1 velocity task puts
    env_0 80 m out on the terrain), so without this the robot is off-screen. The frame's
    mean position of the first mirrored environment's objects becomes the look-at, with the
    eye offset by a fixed 3/4 view."""

    camera_follow: bool = False
    """Keep the O3DE viewport camera on the first mirrored environment as it moves.

    Off by default: the camera is framed once (see :attr:`auto_frame_camera`) and then left to
    the user's fly-camera input. When on, every published frame re-aims the camera at the
    first mirrored environment's objects whenever their mean position moved, keeping the
    current view's eye-to-target offset; manual camera moves in O3DE are overridden while the
    robot moves. :data:`CAMERA_FOLLOW_ENV_VAR` overrides it at construction."""

    strict_terrain_check: bool = True
    """Fail initialization when a generated terrain in the mapping cannot be checked.

    A mapping's generated terrain carries the seed and mesh fingerprint it was exported with, and
    initialization compares it with the live mesh. With this on (default), a missing USD stage or no
    mesh at the terrain's prim path is an error, like a mismatch. Turn it off only to mirror such a
    terrain unchecked (for example a replay without a stage); those two cases then only warn. A
    mismatching mesh is always an error."""

    o3de_project_path: str | None = None
    """O3DE project folder the scene is loaded into, whose model products initialization checks.

    Every ``mesh_assets[].o3de_product`` must be built (``<project>/Cache/pc/<product>``) or have its
    glb source where the product path says. O3DE itself only logs a missing product and spawns
    the visual without geometry, so a wrong product root (for example an export copied in another
    layout than the kit README's) would otherwise pass unnoticed. ``None`` (default) finds the
    project (:func:`~isaaclab_o3de.scene_import.project_files.locate_project`): the one the O3DE
    process listening on :attr:`port` runs from, else the only ``IsaacLabO3DEProject*`` folder next
    to this checkout; finding none is a warning, several without a running O3DE an error.
    :data:`O3DE_PROJECT_PATH_ENV_VAR` sets it at construction."""

    check_o3de_project: bool = True
    """Check the mapping's model products against the O3DE project at initialization (default on).

    Turn it off (or set :data:`O3DE_PROJECT_CHECK_ENV_VAR` to ``0``) to mirror without the check,
    e.g. for an O3DE host whose project folder this machine cannot read."""

    def __post_init__(self):
        if self.mode not in ("native", "legacy"):
            raise ValueError("O3DE mode must be native or legacy; automatic fallback is not supported")
        self.class_type = (
            "{DIR}.native_visualizer:NativeO3DEVisualizer" if self.mode == "native"
            else "{DIR}.o3de_visualizer:O3DEVisualizer"
        )
        # The launch menu (and any wrapper) selects the scene mapping through the
        # O3DE_MAPPING_RESOURCE environment variable; a cfg built after import still honors
        # it, and the field itself stays explicit for library callers.
        env_mapping = os.environ.get(MAPPING_RESOURCE_ENV_VAR)
        if env_mapping:
            self.mapping_resource = env_mapping
        env_project = os.environ.get(O3DE_PROJECT_PATH_ENV_VAR, "").strip()
        if env_project:
            self.o3de_project_path = env_project
        env_check = os.environ.get(O3DE_PROJECT_CHECK_ENV_VAR, "").strip().lower()
        if env_check in _FALSY:
            self.check_o3de_project = False
        elif env_check in _TRUTHY:
            self.check_o3de_project = True
        elif env_check:
            raise ValueError(f"{O3DE_PROJECT_CHECK_ENV_VAR}={env_check!r}: use 0/false/no/off or 1/true/yes/on.")
        env_follow = os.environ.get(CAMERA_FOLLOW_ENV_VAR, "").strip().lower()
        if env_follow in _TRUTHY:
            self.camera_follow = True
        elif env_follow in _FALSY:
            self.camera_follow = False
