# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import importlib.metadata

try:
    __version__ = importlib.metadata.version("isaaclab-o3de")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"


def __getattr__(name: str):
    if name == "O3DERendererCfg":
        from isaaclab_o3de.renderers import O3DERendererCfg

        return O3DERendererCfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
