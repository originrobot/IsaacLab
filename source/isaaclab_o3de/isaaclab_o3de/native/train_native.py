"""Finite registered-task state PPO using the original formal RSL backends and native viewer."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

@dataclass(frozen=True)
class NativePaths:
    project: Path
    assets: Path
    module: Path
    runtime: Path


def resolve_paths(args):
    from . import DEFAULT_PROJECT,HOST_OUTPUT,PROFILE_BIN
    project=Path(args.project_path).resolve();assets=Path(args.asset_root).resolve()
    if project!=DEFAULT_PROJECT.resolve():raise ValueError("only the existing deployed project is supported; no relocation/build")
    paths=NativePaths(project,assets,HOST_OUTPUT/"isaaclab_o3de_native.pyd",PROFILE_BIN)
    if paths.runtime.name.lower()!="release":raise ValueError("Release runtime required")
    for p,directory in ((project,True),(assets,True),(project/"mappings_v2.7",True),(paths.module,False),(paths.runtime/"AzCore.dll",False)):
        if p.resolve().drive.upper()!="C:" or not (p.is_dir() if directory else p.is_file()):raise ValueError("missing existing local C: deployment resource: "+str(p))
    return paths


_session=None


def parse_args(argv=None):
    from .launch_lift import parse_args as daily_args
    defaults=daily_args([])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("Train","Play","Resume"),default="Train")
    p.add_argument("--task",default="Isaac-Lift-Franka")
    p.add_argument("--max-steps",type=int,choices=range(1,385),default=384,metavar="1..384")
    p.add_argument("--num-envs",type=int,choices=(4,),default=4)
    p.add_argument("--iterations",type=int,choices=range(1,13),default=2,metavar="1..12")
    p.add_argument("--play-steps",type=int,choices=range(1,331),default=64,metavar="1..330")
    p.add_argument("--checkpoint")
    p.add_argument("--project-path",default=defaults.project_path)
    p.add_argument("--asset-root",default=defaults.asset_root)
    p.add_argument("--run-dir",type=Path)
    p.add_argument("--deadline-unix",type=float)
    p.add_argument("--launch-token")
    p.add_argument("--check-only",action="store_true")
    return p.parse_args(argv)


def validate_request(args):
    if args.mode in ("Resume","Play") and not args.checkpoint:
        raise ValueError("Play/Resume requires an explicit existing local checkpoint")
    if args.mode=="Train" and args.checkpoint:
        raise ValueError("Use Resume explicitly to load a training checkpoint")
    if args.checkpoint:
        p=Path(args.checkpoint)
        if "://" in args.checkpoint or p.drive.upper()!="C:" or p.suffix.lower()!=".pt":
            raise ValueError("only an explicit trusted C: .pt checkpoint is supported; no selectors/downloads")
        if not p.is_file():raise FileNotFoundError(p)
        args.checkpoint=str(p.resolve())
    return args


def register_native_task():
    import gymnasium as gym
    import isaaclab_tasks
    if _session is None:raise RuntimeError("native callback requires the owned finite session")
    task=_session.task
    if task.alias not in gym.registry:
        base=gym.spec(task.base)
        kwargs=dict(base.kwargs)
        kwargs["env_cfg_entry_point"]="isaaclab_o3de.native.train_native:native_env_cfg"
        gym.register(id=task.alias,entry_point="isaaclab_o3de.native.train_native:make_env",
                     disable_env_checker=True,kwargs=kwargs)


def native_env_cfg():
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_o3de.visualizers import O3DEBackendCfg
    if _session is None:raise RuntimeError("native configuration requires the owned finite session")
    task=_session.task
    from isaaclab_tasks.utils import resolve_task_config
    cfg,_=resolve_task_config(task.base,"rsl_rl_cfg_entry_point",overrides=list(task.physics_args))
    cfg.sim.visualizer_cfgs=[VisualizerCfg(backend=O3DEBackendCfg(mode="native",
        native_auto_mapping=True,o3de_project_path=str(_session.paths.project),
        native_disable_remote_console=True,native_log_path=str(_session.run_dir/"native") if _session.run_dir else ""),
        eye=(3.,-3.,2.),
        lookat=(0.,0.,0.45))]
    return cfg


def make_env(cfg,**kwargs):
    from isaaclab.envs import ManagerBasedRLEnv
    from .lift_session import BoundedNativeLiftEnv
    if _session is None:raise RuntimeError("native environment requires the owned finite session")
    if cfg.scene.num_envs!=4 or type(cfg.sim.physics).__name__!="NewtonCfg" or type(cfg.sim.physics.solver_cfg).__name__!="MJWarpSolverCfg":
        raise ValueError("only the bounded 4env original Newton MJWarp configuration is supported")
    env=ManagerBasedRLEnv(cfg=cfg,**kwargs)
    try:
        _session.attach(env)
        return BoundedNativeLiftEnv(env,_session)
    except BaseException:
        env.close()
        raise


def main(argv=None):
    global _session
    from .task_capabilities import CapabilityError
    from .launch_lift import await_supervisor, offline_native_policy, write_summary, check_deadline
    args=parse_args(argv)
    coop=270 if args.mode=="Resume" else 165
    deadline=time.monotonic()+min(coop,args.deadline_unix-time.time() if args.deadline_unix else coop)
    result=dict(mode="native",configuration="release",requested_task=args.task,action=args.mode,
                host_module_imported=False,
                pid=os.getpid(),num_envs=4,iterations=args.iterations,phase="preflight",closed=False)
    try:
        validate_request(args)
        paths=resolve_paths(args)
        if args.run_dir is not None:
            args.run_dir=args.run_dir.resolve()
            workspace=Path(__file__).resolve().parents[5]
            if not args.run_dir.is_relative_to(workspace/"tmp"):
                raise ValueError("run directory must be within this existing Workspace/tmp")
        if not args.check_only and (args.run_dir is None or not args.launch_token):
            raise ValueError("Use start_native_training.ps1 with its actual-worker watchdog")
    except (ValueError,OSError) as exc:
        print(f"Native RL preflight: {exc}",file=sys.stderr,flush=True)
        return 2
    native=None;own_context=False;rc=0
    try:
        if not args.check_only:await_supervisor(args.run_dir,deadline,args.launch_token)
        os.environ["ISAACSIM_ASSET_ROOT"]=str(paths.assets)
        os.environ["ISAACLAB_O3DE_PROJECT_PATH"]=str(paths.project)
        sys.addaudithook(offline_native_policy)
        import warp as wp
        wp.config.enable_backward=False
        from .task_capabilities import prepare_task
        task,cfg,agent,report=prepare_task(args.task,args,paths)
        result.update(task=task.base,alias=task.alias,capabilities=report)
        if args.check_only:
            print("Native task preflight passed (no host imported): "+json.dumps(report),flush=True)
            return 0
        from .lift_session import LiftSession,PlaybackComplete
        _session=LiftSession(args,paths,deadline,result,task=task)
        _session.checkpoint_input()
        from . import load_native
        native=load_native();result["host_module_imported"]=True
        if Path(native.__file__).resolve()!=paths.module.resolve() or native.is_open():
            raise RuntimeError("Release module mismatch or an unowned existing native context")
        own_context=True
        from isaaclab_rl.entrypoints.api import TrainingRequest,PlaybackRequest,train,play
        backend=("--external_callback","isaaclab_o3de.native.train_native.register_native_task")
        common=dict(backend="rsl_rl",task=task.alias,num_envs=4,seed=42,device="cuda:0",
                    checkpoint=args.checkpoint,hydra_args=task.physics_args)
        check_deadline(deadline)
        if args.mode=="Play":
            try:
                play(PlaybackRequest(**common,backend_args=backend+("--train_env_cfg",)))
            except PlaybackComplete:
                pass
            else:raise RuntimeError("play returned without its controlled finite completion")
        else:
            token=args.launch_token[:8]
            status=train(TrainingRequest(**common,max_iterations=args.iterations,backend_args=backend+
                ("--logger","tensorboard","--run_name",f"native_{args.mode.lower()}_{token}")))
            if status:raise RuntimeError(f"formal RSL backend returned {status}")
        _session.verify_finished()
    except CapabilityError as exc:
        result["error"]=str(exc);rc=2
    except TimeoutError as exc:
        result["error"]=str(exc);rc=124
    except KeyboardInterrupt:
        result["error"]="interrupted";rc=130
    except Exception as exc:
        result["error"]=f"{type(exc).__name__}: {exc}";result["traceback"]=traceback.format_exc();rc=1
    finally:
        if own_context and native is not None:
            try:
                result["closed_by_formal_backend"]=not native.is_open()
                if native.is_open():native.close()
                result["closed"]=not native.is_open()
                if not result["closed_by_formal_backend"] and rc==0:
                    result["error"]="formal backend did not close its owned native context";rc=1
            except Exception as exc:
                result["cleanup_error"]=str(exc);rc=1
        result.update(phase="exited",exit_code=rc)
        write_summary(args.run_dir,result)
        print("Native RL exit: "+json.dumps(result),flush=True)
        _session=None
    return rc


if __name__=="__main__":
    # Registry entry points resolve the canonical module, not the separate __main__ namespace.
    from isaaclab_o3de.native.train_native import main
    raise SystemExit(main())
