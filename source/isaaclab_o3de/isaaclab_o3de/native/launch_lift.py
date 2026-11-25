"""Finite daily Lift + Newton MJWarp + in-process Release Atom entrypoint.

Use scripts/environments/start_native_lift.ps1 for the independent hard watchdog.
Only the existing Windows deployment and 4-environment Lift load are supported.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time


@dataclass(frozen=True)
class LaunchPaths:
    project: Path
    assets: Path
    mapping: Path
    module: Path
    runtime: Path


def parse_args(argv=None):
    from . import DEFAULT_PROJECT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, choices=(4,), default=4)
    parser.add_argument("--max-steps", type=int, choices=range(1, 331), default=330, metavar="1..330")
    parser.add_argument("--project-path", default=str(DEFAULT_PROJECT))
    parser.add_argument("--asset-root", default=str(DEFAULT_PROJECT.parent / "asset_mirror/https/"
                        "omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--launch-token", help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true", help="Validate files only; never import the host.")
    return parser.parse_args(argv)


def validate_paths(paths):
    if paths.runtime.name.lower() != "release":
        raise ValueError("Only the existing Release runtime is supported")
    for label, path, directory in (
        ("project", paths.project, True), ("local asset root", paths.assets, True),
        ("mapping", paths.mapping, False), ("native module", paths.module, False),
        ("Release runtime", paths.runtime, True), ("Release AzCore.dll", paths.runtime / "AzCore.dll", False),
    ):
        if path.resolve().drive.upper() != "C:":
            raise ValueError(f"{label} must resolve to local C: storage: {path}")
        if not (path.is_dir() if directory else path.is_file()):
            raise FileNotFoundError(f"Missing existing {label}: {path}; no download or build is attempted")
    if not isinstance(json.loads(paths.mapping.read_text(encoding="utf-8-sig")), dict):
        raise ValueError("native mapping must be a JSON object")
    return paths


def resolve_paths(args):
    from . import DEFAULT_PROJECT, HOST_OUTPUT, PROFILE_BIN

    if "://" in args.asset_root:
        raise ValueError("asset root must be an existing local directory, never a remote URL")
    project = Path(args.project_path).resolve()
    if project != DEFAULT_PROJECT.resolve():
        raise ValueError(f"The existing native loader is deployed for {DEFAULT_PROJECT}; rebuild/relocation is not automatic")
    paths = LaunchPaths(project, Path(args.asset_root).resolve(), project / "mappings_v2.7/lift_franka.json",
                        HOST_OUTPUT / "isaaclab_o3de_native.pyd", PROFILE_BIN)
    return validate_paths(paths)


def check_deadline(deadline, *, now=None):
    if (time.monotonic() if now is None else now) >= deadline:
        raise TimeoutError("native Lift cooperative 165-second budget exhausted")


def offline_native_policy(event, args):
    """Process-local fail-closed policy, not a firewall or a C++ syscall monitor."""
    if event == "socket.connect":
        import socket

        caller = sys._getframe(1)
        fallback = getattr(socket, "_fallback_socketpair", None)
        if caller.f_code is getattr(fallback, "__code__", None):
            connector, address = args
            listener = caller.f_locals.get("lsock")
            # Windows asyncio builds its own self-pipe via stdlib socketpair. This is
            # not a general loopback exception: match the exact stdlib code and its
            # own connector/listener objects and endpoint, never legacy/service ports.
            if (connector is caller.f_locals.get("csock") and listener is not None
                    and listener.family in (socket.AF_INET, socket.AF_INET6)
                    and listener.type == socket.SOCK_STREAM and address == listener.getsockname()
                    and address[0] in ("127.0.0.1", "::1") and address[1] not in (7432, 4600)):
                return
        raise PermissionError("native Lift forbids network connections except stdlib owned socketpair")
    if event == "urllib.Request":
        raise PermissionError("native Lift does not permit downloads")
    if event == "import" and args and str(args[0]).startswith("isaaclab_o3de.bridge"):
        raise PermissionError("legacy O3DE transport is forbidden in the native entrypoint")
    if event in ("open", "os.listdir", "os.scandir", "os.chdir") and args:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            path = os.fsdecode(path)
            if path.startswith("\\\\?\\"):
                path = path[4:]
            drive = Path(path).drive.upper()
            if drive and drive != "C:":
                raise PermissionError("native Lift only permits local C: filesystem paths")


def write_summary(run_dir, result):
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        temporary = run_dir / "summary.json.tmp"
        temporary.write_text(json.dumps(result, indent=2), encoding="utf8")
        temporary.replace(run_dir / "summary.json")


def await_supervisor(run_dir, deadline, token):
    """Do not import/start the host until PS retains the actual venv-child handle."""
    run_dir.mkdir(parents=True, exist_ok=True)
    packet = dict(pid=os.getpid(), ppid=os.getppid(), token=token, executable=sys.executable)
    temporary = run_dir / "worker.json.tmp"
    temporary.write_text(json.dumps(packet), encoding="utf8")
    temporary.replace(run_dir / "worker.json")
    while True:
        check_deadline(deadline)
        ack_path = run_dir / "worker-ack.json"
        if ack_path.is_file():
            ack = json.loads(ack_path.read_text(encoding="utf-8-sig"))
            if ack.get("pid") != os.getpid() or ack.get("token") != token:
                raise RuntimeError("actual-worker supervisor acknowledgement rejected")
            return
        time.sleep(0.02)


def run_lift(args, paths, deadline, result):
    # Configure the existing local asset root before importing task presets.
    os.environ["ISAACSIM_ASSET_ROOT"] = str(paths.assets)
    os.environ["ISAACLAB_O3DE_PROJECT_PATH"] = str(paths.project)
    sys.addaudithook(offline_native_policy)
    import warp as wp

    wp.config.enable_backward = False
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_o3de.visualizers import O3DEBackendCfg
    from isaaclab_o3de.visualizers.native_visualizer import NativeO3DEVisualizer
    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.entrypoints.simple_agents import create_random_action_policy
    from isaaclab_tasks.utils import resolve_task_config
    from . import load_native

    check_deadline(deadline)
    torch.manual_seed(42)
    cfg, _ = resolve_task_config("Isaac-Lift-Franka", "", overrides=["physics=newton_mjwarp"])
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cuda:0"
    if type(cfg.sim.physics).__name__ != "NewtonCfg" or type(cfg.sim.physics.solver_cfg).__name__ != "MJWarpSolverCfg":
        raise RuntimeError("Lift did not resolve the required Newton MJWarp physics")
    cfg.sim.visualizer_cfgs = [VisualizerCfg(
        backend=O3DEBackendCfg(mode="native", native_mapping_path=str(paths.mapping),
                              o3de_project_path=str(paths.project), native_disable_remote_console=True,
                              native_log_path=str(args.run_dir / "native") if args.run_dir else ""),
        eye=(-2.25, 0.0, 0.75), lookat=(0.0, 0.0, 0.45),
    )]
    native = load_native()
    if Path(native.__file__).resolve() != paths.module.resolve():
        raise RuntimeError("native module path differs from the existing Release deployment")
    if native.is_open():
        raise RuntimeError("refusing an existing unowned native context")
    result.update(module=str(paths.module), runtime=str(paths.runtime))
    env = None
    try:
        with launch_simulation(cfg, {"device": "cuda:0"}):
            try:
                check_deadline(deadline)
                env = gym.make("Isaac-Lift-Franka", cfg=cfg)
                check_deadline(deadline)
                env.reset()
                check_deadline(deadline)
                sim = env.unwrapped.sim
                viewers = sim.visualizers
                if len(viewers) != 1 or not isinstance(viewers[0], NativeO3DEVisualizer):
                    raise RuntimeError("the daily entrypoint requires exactly one normal native visualizer")
                viz = viewers[0]
                if native.pid() != os.getpid() or not native.scene_ready() or not viz.is_running():
                    raise RuntimeError("same-process native host identity or scene readiness failed")
                objects = viz.scene_info["objects"]
                if len(objects) != 13 * args.num_envs:
                    raise RuntimeError("native Lift mapping has an unexpected object count")
                ids = np.asarray([o["id"] for o in objects], dtype=np.int64)
                first = np.asarray(native.get_world_transforms(ids))
                result.update(native_pid=native.pid(), objects=len(objects), remote_console="disabled",
                              phase="running", closed=False)
                write_summary(args.run_dir, result)
                print("Native Lift ready: " + json.dumps(result), flush=True)
                policy = create_random_action_policy(env)
                for _ in range(args.max_steps):
                    check_deadline(deadline)
                    if not sim.is_running() or not viz.is_running():
                        raise RuntimeError("native window/context closed before the finite step budget completed")
                    with torch.inference_mode():
                        env.step(policy())
                    result["completed_steps"] += 1
                check_deadline(deadline)
                last = np.asarray(native.get_world_transforms(ids))
                if not np.isfinite(first).all() or not np.isfinite(last).all():
                    raise RuntimeError("native world pose is not finite")
                # Two endpoint reads for the launch/exit record, never per-frame diagnostics.
                delta = np.max(np.abs(last - first), axis=(1, 2))
                moved = int(np.argmax(delta))
                result.update(last_frame=viz.last_tick["last_applied_frame_id"],
                              applied_count=viz.last_tick["applied_count"],
                              pose_example={"path": objects[moved]["path"], "before": first[moved].tolist(),
                                            "after": last[moved].tolist(), "max_delta": float(delta[moved])})
            finally:
                if env is not None:
                    close_env(env)
    finally:
        # The module was closed before this entrypoint began creating its own context.
        if native.is_open():
            native.close()
        result["closed"] = not native.is_open()


def main(argv=None):
    args = parse_args(argv)
    now = time.time()
    deadline = time.monotonic() + min(165.0, (args.deadline_unix - now) if args.deadline_unix else 165.0)
    result = dict(mode="native", configuration="release", task="Isaac-Lift-Franka", pid=os.getpid(),
                  num_envs=args.num_envs, requested_steps=args.max_steps, completed_steps=0, phase="preflight")
    try:
        if args.run_dir is not None:
            args.run_dir = args.run_dir.resolve()
            if args.run_dir.drive.upper() != "C:":
                raise ValueError("run directory must resolve to local C: storage")
        paths = resolve_paths(args)
    except (OSError, ValueError) as exc:
        print(f"Native Lift preflight failed: {exc}", file=sys.stderr, flush=True)
        return 2
    if args.check_only:
        print(f"Native Lift preflight OK (no host imported): {paths}", flush=True)
        return 0
    if args.run_dir is None or not args.launch_token:
        print("Use start_native_lift.ps1: an actual-worker watchdog handshake is required", file=sys.stderr)
        return 2
    rc = 0
    try:
        await_supervisor(args.run_dir, deadline, args.launch_token)
        run_lift(args, paths, deadline, result)
    except TimeoutError as exc:
        result["error"] = str(exc)
        rc = 124
    except KeyboardInterrupt:
        result["error"] = "interrupted"
        rc = 130
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        rc = 1
    result.update(phase="exited", exit_code=rc)
    write_summary(args.run_dir, result)
    print("Native Lift exit: " + json.dumps(result), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
