"""Offline launcher contracts: fake host boundaries never start O3DE."""
import argparse
import contextlib
import io
import subprocess
import sys
import importlib
import importlib.util
import json
import os
import time
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from isaaclab.scene_data import SceneDataProvider
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import O3DEBackendCfg
from test_native_provider import P0, PublishedCpuBackend, scene_object
from test_native_visualizer import FakeHost


class LauncherTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec("isaaclab_o3de.native.launch_lift"),
                             "A product native Lift entrypoint is required")
        return importlib.import_module("isaaclab_o3de.native.launch_lift")

    def test_defaults_are_the_finite_validated_load(self):
        m = self.module()
        args = m.parse_args([])
        self.assertEqual((args.num_envs, args.max_steps), (4, 330))
        self.assertEqual(O3DEBackendCfg().mode, "legacy")
        for argv in (["--max-steps", "0"], ["--max-steps", "331"], ["--num-envs", "8"],
                     ["--num-envs", "1"], ["--task", "another-task"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                m.parse_args(argv)

    def test_missing_paths_fail_closed_before_loading_native(self):
        m = self.module()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / "tmp") as tmp:
            root = Path(tmp)
            for folder in ("project", "assets", "host", "release"):
                (root / folder).mkdir()
            mapping = root / "project" / "lift.json"
            mapping.write_text("{}", encoding="utf8")
            paths = m.LaunchPaths(root / "project", root / "assets", mapping,
                                  root / "host" / "isaaclab_o3de_native.pyd", root / "release")
            with self.assertRaisesRegex(FileNotFoundError, "native module"):
                m.validate_paths(paths)
            paths.module.write_bytes(b"offline-not-a-real-pyd")
            with self.assertRaisesRegex(FileNotFoundError, "AzCore.dll"):
                m.validate_paths(paths)
            (paths.runtime / "AzCore.dll").write_bytes(b"offline")
            self.assertEqual(m.validate_paths(paths), paths)
            mapping.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "mapping"):
                m.validate_paths(paths)

    def test_release_and_local_path_contract(self):
        m = self.module()
        with self.assertRaisesRegex(ValueError, "Release"):
            m.validate_paths(m.LaunchPaths(Path("C:/p"), Path("C:/a"), Path("C:/m"),
                                           Path("C:/h/native.pyd"), Path("C:/profile")))
        args = m.parse_args(["--asset-root", "https://invalid.example/assets"])
        with self.assertRaises(ValueError):
            m.resolve_paths(args)
        args = m.parse_args(["--project-path", "C:/different-deployment"])
        with self.assertRaisesRegex(ValueError, "existing native loader"):
            m.resolve_paths(args)

    def test_deadline_and_network_fail_closed(self):
        m = self.module()
        m.check_deadline(11.0, now=10.0)
        with self.assertRaises(TimeoutError):
            m.check_deadline(10.0, now=10.0)
        for event, args in (("socket.connect", (None, ("127.0.0.1", 7432))),
                            ("socket.connect", (None, ("example.com", 443))),
                            ("urllib.Request", ("https://example.com",)),
                            ("import", ("isaaclab_o3de.bridge.transport",))):
            with self.subTest(event=event), self.assertRaises(PermissionError):
                m.offline_native_policy(event, args)
        m.offline_native_policy("import", ("isaaclab_o3de.native.provider",))

    def test_windows_asyncio_self_pipe_is_not_the_legacy_transport(self):
        # No host/task imports: reproduce the exact stdlib socketpair boundary seen in the one smoke.
        code = """
import socket, sys
from isaaclab_o3de.native.launch_lift import offline_native_policy
sys.addaudithook(offline_native_policy)
a, b = socket.socketpair()
try:
    a.send(b'x')
    assert b.recv(1) == b'x'
finally:
    a.close(); b.close()
"""
        completed = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_actual_worker_must_be_owned_and_acknowledged_before_host_import(self):
        m = self.module()
        self.assertTrue(callable(getattr(m, "await_supervisor", None)),
                        "Windows venv redirector requires actual-worker ownership handshake")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / "tmp") as tmp:
            run = Path(tmp)
            ack = run / "worker-ack.json"
            ack.write_text(json.dumps({"pid": os.getpid(), "token": "offline-token"}), encoding="utf8")
            m.await_supervisor(run, time.monotonic() + 1, "offline-token")
            worker = json.loads((run / "worker.json").read_text())
            self.assertEqual((worker["pid"], worker["ppid"]), (os.getpid(), os.getppid()))
            ack.write_text(json.dumps({"pid": os.getpid() + 1, "token": "offline-token"}), encoding="utf8")
            with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                m.await_supervisor(run, time.monotonic() + 1, "offline-token")
            ack.unlink()
            with self.assertRaises(TimeoutError):
                m.await_supervisor(run, time.monotonic() - 1, "offline-token")

    def test_powershell_is_native_only_and_bounded(self):
        script = Path(__file__).resolve().parents[3] / "scripts/environments/start_native_lift.ps1"
        self.assertTrue(script.is_file(), "A user-facing PowerShell script is required")
        text = script.read_text(encoding="utf-8-sig")
        for required in ("ValidateRange(1, 330)", "ValidateSet(4)", "isaaclab_o3de.native.launch_lift",
                         "165", "180", "$process.Kill()", "$process.ExitCode"):
            self.assertIn(required, text)
        for forbidden in ("GameLauncher.exe", "Stop-Process", "run_batch", "EvidenceTaskVisualizer",
                          "Set-ExecutionPolicy", "pip install"):
            self.assertNotIn(forbidden, text)

    def test_powershell_preserves_child_exit_and_cleans_only_owned_process(self):
        script = Path(__file__).resolve().parents[3] / "scripts/environments/start_native_lift.ps1"
        for failure, expected, kills in ((False, 17, 0), (True, 1, 1)):
            with self.subTest(wait_failure=failure):
                command = r"""
$global:failWait = FAILWAIT
function Start-Process {
    $global:owned = [pscustomobject]@{ Id=98765; Handle=1; ExitCode=17; HasExited=(-not $global:failWait); Kills=0; Disposed=$false }
    $global:owned | Add-Member ScriptMethod WaitForExit {
        param($timeout)
        if (-not $this.HasExited) { throw 'offline simulated wait failure' }
        return $true
    }
    $global:owned | Add-Member ScriptMethod Kill { $this.Kills++; $this.HasExited=$true }
    $global:owned | Add-Member ScriptMethod Dispose { $this.Disposed=$true }
    return $global:owned
}
& 'SCRIPT' -CheckOnly
$actual = $LASTEXITCODE
if ($actual -ne EXPECTED -or $global:owned.Kills -ne KILLS -or -not $global:owned.Disposed) {
    throw "owned process contract failed: rc=$actual kills=$($global:owned.Kills) disposed=$($global:owned.Disposed)"
}
exit 0
"""
                command = command.replace("FAILWAIT", "$true" if failure else "$false")
                command = command.replace("SCRIPT", str(script)).replace("EXPECTED", str(expected)).replace("KILLS", str(kills))
                completed = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command],
                                           capture_output=True, text=True, timeout=15)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_real_powershell_tracks_actual_venv_child_without_starting_host(self):
        script = Path(__file__).resolve().parents[3] / "scripts/environments/start_native_lift.ps1"
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / "tmp") as tmp:
            stub = Path(tmp) / "native_supervisor_offline_stub.py"
            stub.write_text(r"""
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
root = Path(args[args.index('--run-dir') + 1])
token = args[args.index('--launch-token') + 1]
packet = dict(pid=os.getpid(), ppid=os.getppid(), token=token)
temporary = root / 'worker.json.tmp'
temporary.write_text(json.dumps(packet), encoding='utf8')
temporary.replace(root / 'worker.json')
limit = time.monotonic() + 10
while not (root / 'worker-ack.json').is_file():
    if time.monotonic() > limit: raise SystemExit(9)
    time.sleep(0.02)
ack = json.loads((root / 'worker-ack.json').read_text(encoding='utf-8-sig'))
assert ack == {'pid': os.getpid(), 'token': token}
print('OFFLINE ACTUAL-WORKER ACKNOWLEDGED; NO HOST IMPORTED', flush=True)
raise SystemExit(17)
""", encoding="utf8")
            command = r"""
$env:PYTHONPATH = 'STUBDIR'
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, [switch]$NoNewWindow, [switch]$PassThru,
          $RedirectStandardOutput, $RedirectStandardError)
    if ($ArgumentList[2] -ne 'isaaclab_o3de.native.launch_lift') { throw 'Unexpected offline launch target' }
    $ArgumentList[2] = 'native_supervisor_offline_stub'
    Microsoft.PowerShell.Management\Start-Process -FilePath $FilePath -ArgumentList $ArgumentList `
        -WorkingDirectory $WorkingDirectory -NoNewWindow -PassThru `
        -RedirectStandardOutput $RedirectStandardOutput -RedirectStandardError $RedirectStandardError
}
& 'SCRIPT'
if ($LASTEXITCODE -ne 17) { throw "Actual child exit code was not propagated: $LASTEXITCODE" }
exit 0
"""
            command = command.replace("STUBDIR", tmp).replace("SCRIPT", str(script))
            result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("actual owned Python PID=", result.stdout)


class NativeMappingConfigTests(unittest.TestCase):
    def cfg(self, **kwargs):
        base = O3DEBackendCfg(mode="native")
        self.assertTrue(hasattr(base, "native_mapping_path"), "native mapping configuration is missing")
        self.assertTrue(hasattr(base, "native_disable_remote_console"), "owned console policy is missing")
        return O3DEBackendCfg(mode="native", **kwargs)

    def test_official_mapping_and_console_are_wired_before_first_tick(self):
        module = importlib.import_module("isaaclab_o3de.visualizers.native_visualizer")
        provider = SceneDataProvider(PublishedCpuBackend())
        plan = object()
        owner = SimpleNamespace(get_scene_data_provider=lambda: provider, stage=object(),
                                get_clone_plan=lambda: plan)
        host = FakeHost()
        def remote(disable):
            self.assertTrue(disable)
            host.calls.append("console-off")
            return json.dumps({"after_enabled": False, "after_started": False})
        host.remote_console = remote
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / "tmp") as tmp:
            mapping = Path(tmp) / "lift.json"
            mapping.write_text("{}", encoding="utf8")
            backend = self.cfg(native_mapping_path=str(mapping), o3de_project_path=tmp,
                               native_disable_remote_console=True)
            with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
                 patch.object(module, "load_native", return_value=host), \
                 patch("isaaclab_o3de.visualizers.clone_source_visuals.build_objects",
                       return_value=([scene_object(P0)], [])) as build:
                viz = module.NativeO3DEVisualizer(VisualizerCfg(backend=backend))
                viz.initialize(owner, cameras=[])
                build.assert_called_once_with(provider, owner.stage, {}, 2, Path(tmp), plan=plan)
                viz.close()
        self.assertEqual(host.calls, ["create", "console-off", "mapped", "close"])

    def test_ambiguous_mapping_sources_are_rejected(self):
        backend = self.cfg(native_mapping_path="missing.json", native_objects=[scene_object(P0)])
        module = importlib.import_module("isaaclab_o3de.visualizers.native_visualizer")
        host = FakeHost()
        owner = SimpleNamespace(get_scene_data_provider=lambda: SceneDataProvider(PublishedCpuBackend()))
        with patch.object(module, "load_native", return_value=host):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                module.NativeO3DEVisualizer(VisualizerCfg(backend=backend)).initialize(owner, cameras=[])
        self.assertEqual(host.calls, [])

    def test_console_failure_closes_owned_host_without_fallback(self):
        module = importlib.import_module("isaaclab_o3de.visualizers.native_visualizer")
        provider = SceneDataProvider(PublishedCpuBackend())
        host = FakeHost()
        host.remote_console = lambda disable: json.dumps({"after_enabled": True, "after_started": True})
        backend = self.cfg(native_objects=[scene_object(P0)], native_disable_remote_console=True)
        with patch.object(SceneDataProvider, "num_envs", new_callable=PropertyMock, return_value=2), \
             patch.object(module, "load_native", return_value=host):
            with self.assertRaisesRegex(RuntimeError, "RemoteConsole"):
                module.NativeO3DEVisualizer(VisualizerCfg(backend=backend)).initialize(
                    SimpleNamespace(get_scene_data_provider=lambda: provider), cameras=[])
        self.assertEqual(host.calls, ["create", "close"])
        self.assertFalse(host.is_open())


if __name__ == "__main__":
    unittest.main(verbosity=2)
