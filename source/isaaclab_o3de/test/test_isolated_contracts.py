"""Isolated stdlib tests for the MyIsaacLab O3DE viewer adapter.

Run with the bare CPython interpreter in isolated mode, never the old IsaacLab
venv or PYTHONPATH:

    <uv-cpython> -I -B source/isaaclab_o3de/test/test_isolated_contracts.py

These tests load adapter files by absolute path and parse AST. They do not
import isaaclab 45, warp, or the old editable packages, and must not be
treated as a full runtime verification of VisualizerBackendCfg / SimulationContext.
"""

from __future__ import annotations

import ast
import importlib.util
import struct
import sys
import types
import unittest
from pathlib import Path

FORBIDDEN_TREE = Path(r"D:\GitRepo\IsaacLab")
FORBIDDEN_VENV = FORBIDDEN_TREE / ".venv"
OLD_O3DE_HARDREF = "D:\\O3DE"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def package_root() -> Path:
    return repo_root() / "source" / "isaaclab_o3de"


def assert_isolated() -> None:
    """Refuse to run if this process can see the old checkout venv or editable installs."""
    executable = Path(sys.executable).resolve()
    if FORBIDDEN_VENV.resolve() in executable.parents:
        raise RuntimeError(f"refusing to run under the old IsaacLab venv: {executable}")
    for entry in sys.path:
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            continue
        if resolved == FORBIDDEN_VENV.resolve() or FORBIDDEN_VENV.resolve() in resolved.parents:
            raise RuntimeError(f"sys.path includes the old IsaacLab venv: {entry}")
        old_source = FORBIDDEN_TREE / "source"
        if resolved == old_source.resolve() or old_source.resolve() in resolved.parents:
            raise RuntimeError(f"sys.path includes the old IsaacLab source tree: {entry}")
    isaaclab_mod = sys.modules.get("isaaclab")
    if isaaclab_mod is not None:
        origin = getattr(isaaclab_mod, "__file__", None)
        if origin and str(FORBIDDEN_TREE) in str(Path(origin).resolve()):
            raise RuntimeError(f"isaaclab already imported from the old tree: {origin}")
    if importlib.util.find_spec("isaaclab") is not None:
        raise RuntimeError("isaaclab is importable in this interpreter; isolated tests refuse to continue")


def load_by_path(name: str, path: Path) -> types.ModuleType:
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_file(path: Path) -> ast.AST:
    if not path.is_file():
        raise FileNotFoundError(path)
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def source_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")


class IsolationGuardTests(unittest.TestCase):
    def test_process_is_not_the_old_editable_venv(self) -> None:
        assert_isolated()
        self.assertNotIn("IsaacLab\\.venv", str(Path(sys.executable).resolve()))


class ProtocolV3Tests(unittest.TestCase):
    """Pure stdlib tests of protocol.py loaded from this checkout by file path."""

    @classmethod
    def setUpClass(cls) -> None:
        assert_isolated()
        cls.protocol = load_by_path(
            "isaaclab_o3de_protocol_isolated",
            package_root() / "isaaclab_o3de" / "bridge" / "protocol.py",
        )

    def test_protocol_version_is_3(self) -> None:
        self.assertEqual(self.protocol.PROTOCOL_VERSION, 3)

    def test_encode_decode_roundtrip(self) -> None:
        protocol = self.protocol
        frame = protocol.SceneStateFrame(
            sequence=7,
            sim_time=0.125,
            objects=(
                protocol.ObjectState(
                    object_id=1,
                    position=(0.0, 1.0, 2.0),
                    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                    flags=protocol.FLAG_VISIBLE,
                ),
            ),
            publish_time_ms=42,
        )
        decoded = protocol.SceneStateFrame.decode(frame.encode())
        self.assertEqual(decoded.sequence, 7)
        self.assertEqual(decoded.sim_time, 0.125)
        self.assertEqual(decoded.publish_time_ms, 42)
        self.assertEqual(decoded.objects[0].position, (0.0, 1.0, 2.0))
        self.assertEqual(decoded.objects[0].flags, protocol.FLAG_VISIBLE)

    def test_decode_rejects_wrong_version(self) -> None:
        protocol = self.protocol
        frame = protocol.SceneStateFrame(sequence=1, sim_time=0.0, objects=(), publish_time_ms=0)
        blob = bytearray(frame.encode())
        blob[4:6] = struct.pack("<H", protocol.PROTOCOL_VERSION + 1)
        with self.assertRaises(protocol.ProtocolError):
            protocol.SceneStateFrame.decode(bytes(blob))

    def test_control_message_roundtrip(self) -> None:
        protocol = self.protocol
        payload = protocol.encode_control({"type": "handshake_request", "protocol_version": 3})
        decoded = protocol.decode_control(payload)
        self.assertEqual(decoded["type"], "handshake_request")
        self.assertEqual(decoded["protocol_version"], 3)


class AdapterAstContractTests(unittest.TestCase):
    """Syntax and AST contracts for the 45.0 visualizer adapter and hooks."""

    @classmethod
    def setUpClass(cls) -> None:
        assert_isolated()
        cls.viz = package_root() / "isaaclab_o3de" / "visualizers" / "o3de_visualizer.py"
        cls.cfg = package_root() / "isaaclab_o3de" / "visualizers" / "o3de_visualizer_cfg.py"
        cls.state = package_root() / "isaaclab_o3de" / "bridge" / "state_publisher.py"
        cls.launcher = repo_root() / "source" / "isaaclab" / "isaaclab" / "app" / "sim_launcher.py"
        cls.provider = repo_root() / "source" / "isaaclab" / "isaaclab" / "scene_data" / "scene_data_provider.py"
        cls.root_pyproject = repo_root() / "pyproject.toml"
        cls.pkg_pyproject = package_root() / "pyproject.toml"
        cls.entry = repo_root() / "scripts" / "o3de_viewer.ps1"
        cls.readme = package_root() / "docs" / "README.md"

    def test_visualizer_initialize_uses_sim_and_cameras(self) -> None:
        tree = parse_file(self.viz)
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "initialize":
                names = [arg.arg for arg in node.args.args]
                kwonly = [arg.arg for arg in node.args.kwonlyargs]
                self.assertIn("self", names)
                self.assertIn("sim", names)
                self.assertIn("cameras", kwonly)
                self.assertNotIn("scene_data_provider", names)
                found = True
        self.assertTrue(found, "O3DEVisualizer.initialize is missing")

    def test_visualizer_calls_super_initialize_with_cameras(self) -> None:
        text = source_text(self.viz)
        self.assertIn("super().initialize(sim, cameras=cameras)", text)
        self.assertIn("get_scene_data_provider()", text)

    def test_backend_cfg_is_visualizer_backend_cfg(self) -> None:
        tree = parse_file(self.cfg)
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertIn("O3DEBackendCfg", classes)
        bases = [ast.unparse(base) for base in classes["O3DEBackendCfg"].bases]
        self.assertTrue(any("VisualizerBackendCfg" in base for base in bases), bases)

    def test_backend_visualizer_type_is_o3de(self) -> None:
        self.assertIn('visualizer_type: str = "o3de"', source_text(self.cfg))

    def test_sim_launcher_registers_o3de_backend(self) -> None:
        text = source_text(self.launcher)
        self.assertIn("O3DEBackendCfg", text)
        self.assertIn("isaaclab_o3de", text)
        self.assertRegex(text, r'["\']o3de["\']\s*:\s*O3DEBackendCfg')

    def test_scene_provider_requires_neither_stage_nor_model_for_o3de(self) -> None:
        text = source_text(self.provider)
        self.assertRegex(text, r'["\']o3de["\']\s*:\s*\(\s*False\s*,\s*False\s*\)')

    def test_root_pyproject_declares_workspace_member(self) -> None:
        text = source_text(self.root_pyproject)
        self.assertIn('"isaaclab-o3de"', text)
        self.assertIn("source/isaaclab_o3de", text)

    def test_package_metadata_does_not_depend_on_kit_or_isaacsim(self) -> None:
        text = source_text(self.pkg_pyproject)
        self.assertIn('name = "isaaclab-o3de"', text)
        self.assertNotIn("isaacsim", text.lower())

    def test_state_publisher_keeps_vec3_quat_get_transforms(self) -> None:
        text = source_text(self.state)
        self.assertIn("get_transforms", text)
        self.assertIn("SceneDataFormat.Vec3_Quat", text)
        self.assertIn("output.positions", text)
        self.assertIn("output.orientations", text)
        tree = parse_file(self.state)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                rendered = ast.unparse(node)
                self.assertNotIn("isaaclab.", rendered)
                self.assertNotEqual(rendered, "import isaaclab")

    def test_adapter_files_have_no_d_o3de_hard_reference(self) -> None:
        hits = []
        roots = [package_root() / "isaaclab_o3de", package_root() / "docs", package_root() / "pyproject.toml"]
        for root in roots:
            paths = [root] if root.is_file() else list(root.rglob("*")) if root.is_dir() else []
            for path in paths:
                if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".ps1", ".toml", ".json", ".rst"}:
                    continue
                text = path.read_text(encoding="utf-8")
                if OLD_O3DE_HARDREF in text or "D:/O3DE" in text:
                    hits.append(str(path))
        if self.entry.is_file():
            text = source_text(self.entry)
            if OLD_O3DE_HARDREF in text or "D:/O3DE" in text:
                hits.append(str(self.entry))
        self.assertEqual(hits, [], "D:\\O3DE hard references found: " + ", ".join(hits))

    def test_launch_entry_norun_has_no_start_process(self) -> None:
        text = source_text(self.entry)
        self.assertIn("-NoRun", text)
        self.assertIn("ISAACLAB_O3DE_PROJECT_PATH", text)
        self.assertIn("--viz", text)
        self.assertIn("o3de", text)
        self.assertNotIn("Start-Process", text)

    def test_launch_and_docs_do_not_hardcode_three_tasks(self) -> None:
        for path in (self.entry, self.readme):
            text = source_text(path)
            self.assertNotIn("cartpole / lift_franka / rough_anymal", text)

    def test_readme_states_viewer_is_not_a_camera_renderer(self) -> None:
        text = source_text(self.readme)
        self.assertIn("not a camera renderer", text.lower())

    def test_visualizer_close_calls_super_close(self) -> None:
        text = source_text(package_root() / "isaaclab_o3de" / "visualizers" / "o3de_visualizer.py")
        close_src = text.split("def close(self)", 1)[1].split("def reset(", 1)[0]
        self.assertIn("super().close()", close_src)
        self.assertNotIn("self._scene_data_provider", close_src)

    def test_kitless_tests_use_45_visualizer_contract(self) -> None:
        hits = []
        for path in sorted((package_root() / "test").glob("test_*.py")):
            if path.name == "test_isolated_contracts.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "O3DEVisualizerCfg" in text:
                hits.append("%s: still mentions O3DEVisualizerCfg" % path.name)
            if "_create_default_visualizer_configs" in text:
                hits.append("%s: still uses removed SimulationContext factory" % path.name)
        self.assertEqual(hits, [])

    def test_launch_entry_is_print_only_and_uses_venv_python(self) -> None:
        text = source_text(self.entry)
        self.assertIn("print-only", text.lower())
        self.assertIn("never starts", text.lower())
        self.assertIn(".venv\\Scripts\\python.exe", text)
        self.assertIn("-m isaaclab", text)
        self.assertIn("list_envs", text)
        self.assertNotIn("uv run isaaclab", text)
        readme = source_text(self.readme)
        self.assertNotIn("uv run isaaclab", readme)


def main() -> int:
    try:
        assert_isolated()
    except RuntimeError as error:
        print("ISOLATION FAIL:", error, file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(
        "ISOLATED_RESULT tests=%s failures=%s errors=%s"
        % (result.testsRun, len(result.failures), len(result.errors))
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())