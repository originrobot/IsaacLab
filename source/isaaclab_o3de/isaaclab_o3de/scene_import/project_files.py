# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check a scene mapping's file paths against the O3DE project they will be loaded into.

O3DE only reports a model product it cannot find as an error in its own log ("not found in the
asset catalog") and spawns the visual without geometry; nothing reaches Isaac Lab. These checks
find such a path mismatch on the Python side, before the scene is sent.

A model product ``<folder>/<name>.glb.azmodel`` (relative to ``Cache/pc``, lowercased) is
present when the AssetProcessor already built it (``<project>/Cache/pc/<product>``) or when its
source ``<project>/<folder>/<name>.glb`` exists (it is built once the AssetProcessor runs).
Project folders keep their case while product paths are lowercased, so paths are matched
without regard to case, as on Windows.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PRODUCT_SUFFIX = ".azmodel"
"""Suffix the AssetProcessor appends to a glb source to name its model product."""

CACHE_DIR = ("Cache", "pc")
"""Folder of the project holding the built products (``Cache/pc``)."""

MAX_LISTED = 5
"""Number of missing paths an error message lists before summarizing the rest."""

PROJECT_FILE = "project.json"
"""File that marks an O3DE project folder."""

PROJECT_FOLDER_GLOB = "IsaacLabO3DEProject*"
"""Project folders looked for next to this Isaac Lab checkout (menu default: ``D:/GitRepo/IsaacLabO3DEProject``)."""

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0", ""})
"""Bridge hosts that mean this machine, where the listening O3DE process can be looked up."""


def find_in_project(project: Path, relative: str) -> Path | None:
    """The file at the project-relative POSIX path ``relative``, matched without regard to case; ``None`` if absent."""
    path = project
    for part in PurePosixPath(relative).parts:
        exact = path / part
        if exact.exists():
            path = exact
            continue
        try:
            matches = [child for child in path.iterdir() if child.name.lower() == part.lower()]
        except OSError:
            return None
        if not matches:
            return None
        path = matches[0]
    return path if path.is_file() else None


def model_product_present(project: Path, product: str) -> bool:
    """Whether the AssetProcessor built ``product`` or its glb source sits where the product says."""
    if find_in_project(project.joinpath(*CACHE_DIR), product) is not None:
        return True
    return product.endswith(PRODUCT_SUFFIX) and find_in_project(project, product[: -len(PRODUCT_SUFFIX)]) is not None


def _found_elsewhere(project: Path, relative: str, index: dict[str, list[str]]) -> list[str]:
    name = PurePosixPath(relative).name.lower()
    if name.endswith(PRODUCT_SUFFIX):
        name = name[: -len(PRODUCT_SUFFIX)]
    return index.get(name, [])


def _index_assets(project: Path) -> dict[str, list[str]]:
    """Project-relative POSIX paths of the files under ``<project>/Assets``, keyed by lowercased file name."""
    index: dict[str, list[str]] = {}
    assets = project / "Assets"
    if assets.is_dir():
        for root, _dirs, files in os.walk(assets):
            for file in files:
                index.setdefault(file.lower(), []).append(Path(root, file).relative_to(project).as_posix())
    return index


def missing_project_files(
    project: str | os.PathLike[str], models: Iterable[tuple[str, str]], files: Iterable[tuple[str, str]] = ()
) -> list[str]:
    """Describe every model product and plain file the project does not have.

    Args:
        project: The O3DE project folder (the one holding ``project.json``).
        models: ``(label, product)`` pairs: model products relative to ``Cache/pc``.
        files: ``(label, path)`` pairs: other files (textures) relative to the project folder.

    Returns:
        One line per missing path, naming where a file of the same name was found instead when
        the project has one under ``Assets/`` (the usual cause: the export copied in another layout).

    Raises:
        FileNotFoundError: If ``project`` is not a folder.
    """
    root = Path(project)
    if not root.is_dir():
        raise FileNotFoundError(f"O3DE project folder {os.fspath(project)!r} does not exist.")
    missing = []
    index: dict[str, list[str]] | None = None
    checks = [(label, path, True) for label, path in models] + [(label, path, False) for label, path in files]
    for label, path, is_model in checks:
        present = model_product_present(root, path) if is_model else find_in_project(root, path) is not None
        if present:
            continue
        if index is None:
            index = _index_assets(root)
        line = f"{label}: {path}"
        elsewhere = _found_elsewhere(root, path, index)
        if elsewhere:
            line += f" (a file of that name is at {', '.join(sorted(elsewhere)[:2])})"
        missing.append(line)
    return missing


def format_missing(project: str | os.PathLike[str], missing: list[str]) -> str:
    """The error message for :func:`missing_project_files` results."""
    listed = "\n  ".join(missing[:MAX_LISTED])
    more = f"\n  ... and {len(missing) - MAX_LISTED} more" if len(missing) > MAX_LISTED else ""
    return (
        f"{len(missing)} path(s) of the scene mapping are not in the O3DE project {os.fspath(project)!r}"
        f" (O3DE would spawn those visuals without geometry):\n  {listed}{more}\n"
        "Copy each kit export folder whole (meshes/ and textures/) to the product root, e.g."
        " Assets/UsdRouteB/<export folder>/, and give that folder as the product root."
    )


class ProjectLookupError(ValueError):
    """The O3DE project to check against cannot be decided (several candidates and no running O3DE to pick one)."""


@dataclass(frozen=True)
class ProjectLocation:
    """Where :func:`locate_project` found the O3DE project, or why it found none (``path`` is ``None``)."""

    path: Path | None
    how: str


def project_containing(path: str | os.PathLike[str]) -> Path | None:
    """The innermost folder at or above ``path`` holding ``project.json``; ``None`` if there is none."""
    start = Path(path)
    for folder in (start, *start.parents):
        if (folder / PROJECT_FILE).is_file():
            return folder
    return None


def listening_process(port: int) -> tuple[int, Path] | None:
    """``(pid, executable)`` of the process listening on TCP ``port`` of this machine, if it can be looked up.

    Uses :mod:`psutil` (``None`` when it is missing or the system denies the lookup)."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        connections = psutil.net_connections(kind="tcp")
    except (psutil.Error, OSError):
        return None
    for connection in connections:
        if connection.status != psutil.CONN_LISTEN or not connection.laddr or connection.laddr.port != port:
            continue
        if not connection.pid:
            continue
        try:
            return connection.pid, Path(psutil.Process(connection.pid).exe())
        except (psutil.Error, OSError):
            continue
    return None


def default_search_dirs() -> list[Path]:
    """The folder holding this Isaac Lab checkout (e.g. ``D:/GitRepo`` for ``D:/GitRepo/IsaacLab-ptc17r4``)."""
    return [Path(__file__).resolve().parents[5]]


def candidate_projects(search_dirs: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """``IsaacLabO3DEProject*`` folders with a ``project.json`` in ``search_dirs``, sorted."""
    found: set[Path] = set()
    for folder in search_dirs:
        root = Path(folder)
        if root.is_dir():
            found.update(path for path in root.glob(PROJECT_FOLDER_GLOB) if (path / PROJECT_FILE).is_file())
    return sorted(found)


def locate_project(
    host: str,
    port: int,
    *,
    search_dirs: Sequence[str | os.PathLike[str]] | None = None,
    listener: Callable[[int], tuple[int, Path] | None] | None = None,
) -> ProjectLocation:
    """Find the O3DE project a scene sent to ``host:port`` is loaded into.

    1. When ``host`` is this machine: the project holding the executable of the process listening on
       ``port`` (the running GameLauncher, ``<project>/build/.../*.GameLauncher.exe``).
    2. Otherwise the only ``IsaacLabO3DEProject*`` project next to this checkout (:func:`default_search_dirs`).

    Args:
        host: Bridge host (:attr:`O3DEVisualizerCfg.host`).
        port: Bridge port.
        search_dirs: Folders searched for project folders; ``None`` is :func:`default_search_dirs`.
        listener: Looks up the process listening on a port; ``None`` is :func:`listening_process`.

    Returns:
        The project, or ``path=None`` with the reasons nothing was found.

    Raises:
        ProjectLookupError: If step 1 finds nothing and step 2 finds several projects.
    """
    notes = []
    if host.strip().lower() in LOCAL_HOSTS:
        found = (listener or listening_process)(port)
        if found is not None:
            pid, executable = found
            project = project_containing(executable.parent)
            if project is not None:
                return ProjectLocation(project, f"the O3DE process listening on port {port} (pid {pid}, {executable})")
            notes.append(f"the process listening on port {port} ({executable}) is not inside an O3DE project")
        else:
            notes.append(f"no process listening on port {port} was found")
    else:
        notes.append(f"the bridge host {host!r} is not this machine")
    dirs = [Path(folder) for folder in (default_search_dirs() if search_dirs is None else search_dirs)]
    candidates = candidate_projects(dirs)
    where = ", ".join(os.fspath(folder) for folder in dirs) or "(no folders)"
    if len(candidates) == 1:
        return ProjectLocation(candidates[0], f"the only {PROJECT_FOLDER_GLOB} project in {where}")
    if candidates:
        listed = ", ".join(os.fspath(path) for path in candidates)
        raise ProjectLookupError(
            f"Cannot tell which O3DE project the scene is loaded into ({'; '.join(notes)}; {len(candidates)}"
            f" {PROJECT_FOLDER_GLOB} projects in {where}: {listed})."
        )
    notes.append(f"no {PROJECT_FOLDER_GLOB} folder with {PROJECT_FILE} in {where}")
    return ProjectLocation(None, "; ".join(notes))
