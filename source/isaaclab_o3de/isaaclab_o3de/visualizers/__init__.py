# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""O3DE visualizer backend.

This package keeps the runtime backend import lazy so configuration-only consumers avoid
pulling the bridge client and the BaseVisualizer machinery before they need it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .o3de_visualizer_cfg import O3DEBackendCfg

if TYPE_CHECKING:
    from .o3de_visualizer import O3DEVisualizer

__all__ = ["O3DEVisualizer", "O3DEBackendCfg"]


def __getattr__(name: str):
    if name == "O3DEVisualizer":
        from .o3de_visualizer import O3DEVisualizer

        return O3DEVisualizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
