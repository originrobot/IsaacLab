"""In-process O3DE Atom host loader for N01.

This package does not start GameLauncher, does not connect to TCP 7432, and does
not open the legacy pose shared-memory channel. The extension is loaded only
after the existing host and matching Release DLL directories are registered
with AddDllDirectory. Default imports never maintain the legacy deps folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
DEFAULT_ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
HOST_OUTPUT = DEFAULT_PROJECT / "build" / "windows" / "bin" / "host_profile"
PROFILE_BIN = DEFAULT_PROJECT / "build" / "windows" / "bin" / "release"
PYTHON312_ROOT = Path(r"C:\Users\cloud.jin\AppData\Roaming\uv\python\cpython-3.12-windows-x86_64-none")
_EXCLUDED_DLL_PREFIXES = ("python",)

_dll_dirs: list[Any] = []
_native = None


def host_output_dir() -> Path:
    return HOST_OUTPUT


def profile_bin_dir() -> Path:
    """Return the Release runtime directory (legacy API name)."""
    return PROFILE_BIN


def curated_dep_dir() -> Path:
    return HOST_OUTPUT / "deps"


def _is_excluded_dll(name: str) -> bool:
    lower = name.lower()
    return lower.startswith(_EXCLUDED_DLL_PREFIXES) and lower.endswith(".dll")


def ensure_curated_deps(profile_bin: Path | None = None, dest: Path | None = None) -> Path:
    """Hard-link existing profile DLLs except python*.dll into an isolated folder.

    The process never adds the raw profile\\ directory to the DLL search path,
    so the engine's python3.dll (CPython 3.10) cannot be resolved by name.
    """
    profile_bin = Path(profile_bin or PROFILE_BIN)
    dest = Path(dest or curated_dep_dir())
    dest.mkdir(parents=True, exist_ok=True)
    if not profile_bin.is_dir():
        raise FileNotFoundError(f"profile bin is missing: {profile_bin}")
    linked = 0
    for src in profile_bin.iterdir():
        if not src.is_file() or src.suffix.lower() != ".dll":
            continue
        if _is_excluded_dll(src.name):
            continue
        target = dest / src.name
        if target.exists():
            try:
                if target.stat().st_ino == src.stat().st_ino and target.stat().st_dev == src.stat().st_dev:
                    linked += 1
                    continue
            except OSError:
                pass
            target.unlink()
        os.link(src, target)
        linked += 1
    if linked == 0:
        raise RuntimeError(f"no non-Python DLLs were linked from {profile_bin}")
    return dest


def _prepare_dll_search() -> None:
    global _dll_dirs
    if _dll_dirs:
        return
    if not HOST_OUTPUT.is_dir() or not PROFILE_BIN.is_dir():
        raise FileNotFoundError("Release host/runtime outputs missing; build Release first")
    candidates = [HOST_OUTPUT, PROFILE_BIN, PYTHON312_ROOT]
    for path in candidates:
        if path.is_dir():
            _dll_dirs.append(os.add_dll_directory(str(path)))


def load_native():
    """Import the extension using the existing matching Release runtime."""
    global _native
    if _native is not None:
        return _native
    _prepare_dll_search()
    host_dir = str(HOST_OUTPUT)
    if host_dir not in sys.path:
        sys.path.insert(0, host_dir)
    import isaaclab_o3de_native as native  # type: ignore[import-not-found]

    _native = native
    return _native


def __getattr__(name: str):
    module = load_native()
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise AttributeError(name) from exc