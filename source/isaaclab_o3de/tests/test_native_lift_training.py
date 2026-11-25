"""Native Lift RL contracts; these tests never create a simulation or host."""
import contextlib
import importlib
import importlib.util
import io
import json
import tempfile
import subprocess
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

class NativeTrainingTests(unittest.TestCase):
    def module(self, leaf="train_lift"):
        name = "isaaclab_o3de.native." + leaf
        self.assertIsNotNone(importlib.util.find_spec(name), "product native RL wiring is required")
        return importlib.import_module(name)

    def test_default_is_two_iterations_four_envs_not_long_training(self):
        m = self.module()
        a = m.parse_args([])
        self.assertEqual((a.mode, a.num_envs, a.iterations, a.play_steps), ("Train", 4, 2, 64))
        for argv in (["--num-envs", "8"], ["--iterations", "0"], ["--iterations", "13"],
                     ["--play-steps", "0"], ["--play-steps", "331"], ["--task", "other"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                m.parse_args(argv)

    def test_checkpoint_modes_fail_before_importing_host(self):
        m = self.module()
        for mode in ("Play", "Resume"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                m.validate_request(m.parse_args(["--mode", mode]))
        with self.assertRaises(ValueError):
            m.validate_request(m.parse_args(["--mode", "Resume", "--checkpoint", "https://invalid/model.pt"]))
        with self.assertRaises(FileNotFoundError):
            m.validate_request(m.parse_args(["--mode", "Play", "--checkpoint", "C:/does-not-exist/native-model.pt"]))

    def test_budget_is_finite_and_play_completion_is_distinct_from_error(self):
        m = self.module("lift_session")
        gate = m.StepGate(2, time.monotonic() + 10, play=True)
        self.assertEqual(gate.completed, 0)
        for _ in range(2):
            gate.before(True); gate.after(True)
        with self.assertRaises(m.PlaybackComplete): gate.before(True)
        with self.assertRaises(RuntimeError): gate.before(False)
        train = m.StepGate(1, time.monotonic() + 10, play=False)
        train.before(True); train.after(True)
        with self.assertRaises(RuntimeError): train.before(True)
        for n in (0, -1, 385):
            with self.assertRaises(ValueError): m.StepGate(n, time.monotonic() + 1)

    def test_deadline_and_post_step_viewer_removal_are_fail_closed(self):
        m = self.module("lift_session")
        with self.assertRaises(TimeoutError): m.StepGate(1, time.monotonic()-1).before(True)
        gate = m.StepGate(1, time.monotonic()+10)
        gate.before(True)
        with self.assertRaises(RuntimeError): gate.after(False)
        self.assertEqual(gate.completed, 0)

    def test_native_pose_comparison_never_normalizes_or_rewrites_source(self):
        import numpy as np
        m = self.module("lift_session")
        source = np.array([[1., 2., 3., 0., 0., 0., 1.]], dtype=np.float32)
        original = source.copy()
        actual = np.eye(4)[None, ...]; actual[0, :3, 3] = source[0, :3]
        self.assertLess(m.pose_error(source, actual), 1e-7)
        self.assertTrue(np.array_equal(source, original))
        actual[0, 0, 3] += .1
        with self.assertRaises(RuntimeError): m.pose_error(source, actual)
        source[0, 6] = 2.
        with self.assertRaises(ValueError): m.pose_error(source, actual)

    def test_checkpoint_digest_includes_normalizer_and_optimizer_and_copies_values(self):
        import torch
        m = self.module("lift_session")
        original = {"actor_state_dict": {"obs_normalizer.mean": torch.tensor([1.])},
                    "optimizer_state_dict": {"state": {0: {"step": torch.tensor(3.)}}}, "iter": 1}
        copy = m.cpu_state(original)
        first = m.state_digest(copy)
        self.assertEqual(first, m.state_digest(dict(reversed(list(original.items())))))
        original["actor_state_dict"]["obs_normalizer.mean"].add_(1)
        self.assertNotEqual(first, m.state_digest(original))
        self.assertEqual(copy["actor_state_dict"]["obs_normalizer.mean"].item(), 1.)
        with self.assertRaises(ValueError): m.cpu_state({"x": torch.tensor(float("nan"))})

    def test_wrapper_preserves_actions_observations_rewards_and_episode_flags(self):
        import gymnasium as gym
        import numpy as np
        m = self.module("lift_session")
        actions = object()
        result = ({"policy": np.ones((4, 3))}, np.ones(4), np.array([1,0,0,0],bool),
                  np.array([0,1,0,0],bool), {"episode": {"reward": 1.}})
        class Env(gym.Env):
            def step(self, a):
                self.action = a
                return result
        class Session:
            def before_step(self): self.before = True
            def after_step(self, data): self.data = data
            def runner_event(self, event, runner): self.event = (event,runner)
        env, session = Env(), Session()
        wrapped = m.BoundedNativeLiftEnv(env, session)
        self.assertIs(wrapped.step(actions), result)
        self.assertIs(env.action, actions)
        self.assertIs(session.data, result)
        self.assertTrue(session.before)
        runner = object(); wrapped.on_rsl_runner_event("loaded",runner)
        self.assertEqual(session.event, ("loaded",runner))

    def test_alias_is_only_viewer_configuration_and_does_not_replace_original(self):
        import gymnasium as gym
        import isaaclab_tasks
        from isaaclab_tasks.utils import resolve_task_config
        from isaaclab_o3de.native.launch_lift import parse_args, resolve_paths
        from isaaclab_o3de.visualizers import O3DEBackendCfg
        m = self.module()
        original = dict(gym.spec("Isaac-Lift-Franka").kwargs)
        m._session = SimpleNamespace(paths=resolve_paths(parse_args([])), run_dir=None)
        try:
            m.register_native_lift()
            base, agent = resolve_task_config("Isaac-Lift-Franka", "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
            native, native_agent = resolve_task_config(m.TASK, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
            a, b = base.to_dict(), native.to_dict()
            a["sim"].pop("visualizer_cfgs"); b["sim"].pop("visualizer_cfgs")
            self.assertEqual(a,b)
            self.assertEqual(agent.to_dict(),native_agent.to_dict())
            backend = native.sim.visualizer_cfgs[0].backend
            self.assertEqual(backend.mode,"native")
            self.assertIn("native_visualizer", str(backend.class_type))
            self.assertTrue(backend.native_disable_remote_console)
            self.assertTrue(backend.native_mapping_path)
            self.assertFalse(backend.native_objects)
            self.assertEqual(O3DEBackendCfg().mode,"legacy")
            self.assertEqual(gym.spec("Isaac-Lift-Franka").kwargs, original)
        finally:
            m._session = None

    def test_real_powershell_tracks_actual_venv_child_without_starting_host(self):
        script = Path(__file__).resolve().parents[3] / "scripts/reinforcement_learning/start_native_lift_training.ps1"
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
    if ($ArgumentList[2] -ne 'isaaclab_o3de.native.train_lift') { throw 'Unexpected offline launch target' }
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

    def test_powershell_file_starts_with_a_real_comment_not_mojibake_bom(self):
        p = Path(__file__).resolve().parents[3] / "scripts/reinforcement_learning/start_native_lift_training.ps1"
        self.assertTrue(p.read_text(encoding="utf-8-sig").startswith("#"), "UTF-8 BOM must not become cp1252 text")

    def test_supervisor_script_is_present_bounded_and_native_only(self):
        p = Path(__file__).resolve().parents[3] / "scripts/reinforcement_learning/start_native_lift_training.ps1"
        self.assertTrue(p.is_file(), "finite user-facing native RL supervisor is required")
        text = p.read_text(encoding="utf-8-sig")
        for value in ("ValidateSet(4)", "ValidateRange(1, 12)", "165", "180", "270", "300", "isaaclab_o3de.native.train_lift", "worker-ack.json", "supervisor.json"):
            self.assertIn(value,text)
        self.assertNotIn("owned_processes_finished=$true", text)
        for value in ("GameLauncher.exe", "Stop-Process", "run_batch", "EvidenceTaskVisualizer", "pip install"):
            self.assertNotIn(value,text)

if __name__ == "__main__": unittest.main()
