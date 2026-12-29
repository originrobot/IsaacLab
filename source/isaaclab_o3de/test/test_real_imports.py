"""Real-dependency import checks for the MyIsaacLab O3DE viewer adapter.

These tests must run under D:\\GitRepo\\MyIsaacLab\\.venv after `uv sync`.
They are not stubs: they import the installed isaaclab 45 and isaaclab_o3de
distributions and check __file__ / versions. They must not use the old
IsaacLab venv or PYTHONPATH.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

NEW_ROOT = Path(r"D:\GitRepo\MyIsaacLab")
OLD_ROOT = Path(r"D:\GitRepo\IsaacLab")


class RealTargetImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        exe = Path(sys.executable).resolve()
        new_venv = (NEW_ROOT / ".venv").resolve()
        old_venv = (OLD_ROOT / ".venv").resolve()
        if old_venv in exe.parents:
            raise RuntimeError(f"refusing to run under the old IsaacLab venv: {exe}")
        if new_venv not in exe.parents:
            raise RuntimeError(f"real-import tests require MyIsaacLab .venv, got {exe}")

    def test_interpreter_is_the_new_venv(self) -> None:
        exe = Path(sys.executable).resolve()
        self.assertIn(str(NEW_ROOT / ".venv"), str(exe))
        self.assertNotIn(str(OLD_ROOT / ".venv"), str(exe))

    def test_isaaclab_is_version_45_from_this_checkout(self) -> None:
        import isaaclab

        origin = Path(isaaclab.__file__).resolve()
        print("ISAACLAB_FILE", origin)
        print("ISAACLAB_VERSION", getattr(isaaclab, "__version__", None))
        self.assertTrue(str(origin).startswith(str((NEW_ROOT / "source" / "isaaclab").resolve())))
        self.assertFalse(str(OLD_ROOT.resolve()) in str(origin))
        try:
            from importlib.metadata import version

            dist = version("isaaclab")
        except Exception as exc:  # noqa: BLE001
            self.fail(f"isaaclab distribution version unavailable: {exc}")
        print("ISAACLAB_DIST", dist)
        self.assertTrue(dist.startswith("45."), dist)

    def test_isaaclab_o3de_is_this_checkout_and_exposes_backend_cfg(self) -> None:
        import isaaclab_o3de
        from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg
        from isaaclab_o3de.visualizers import O3DEBackendCfg

        origin = Path(isaaclab_o3de.__file__).resolve()
        print("ISAACLAB_O3DE_FILE", origin)
        try:
            from importlib.metadata import version

            dist = version("isaaclab-o3de")
        except Exception as exc:  # noqa: BLE001
            self.fail(f"isaaclab-o3de distribution version unavailable: {exc}")
        print("ISAACLAB_O3DE_DIST", dist)
        self.assertTrue(str(origin).startswith(str((NEW_ROOT / "source" / "isaaclab_o3de").resolve())))
        self.assertFalse(str(OLD_ROOT.resolve()) in str(origin))
        self.assertTrue(issubclass(O3DEBackendCfg, VisualizerBackendCfg))
        self.assertEqual(O3DEBackendCfg().visualizer_type, "o3de")

    def test_newton_is_the_locked_git_revision_not_old_release(self) -> None:
        import newton
        from importlib.metadata import version

        origin = Path(newton.__file__).resolve()
        dist = version("newton")
        print("NEWTON_FILE", origin)
        print("NEWTON_DIST", dist)
        self.assertFalse(str((OLD_ROOT / ".venv").resolve()) in str(origin))
        # Locked identity is 1.9.0.dev0 from git 7f0c13af..., not the old tree's 1.6.1.
        self.assertNotEqual(dist, "1.6.1")
        self.assertTrue(dist.startswith("1.9.") or "dev" in dist, dist)


if __name__ == "__main__":
    raise SystemExit(not unittest.main(verbosity=2))