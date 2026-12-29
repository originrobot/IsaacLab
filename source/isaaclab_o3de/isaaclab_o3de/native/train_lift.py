"""Finite state-only Lift / ANYmal-D Flat PPO through the unchanged formal RSL backends."""
from __future__ import annotations
import argparse
from dataclasses import dataclass, replace
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

@dataclass(frozen=True)
class NativeTrainingTask:
    base: str
    alias: str
    cfg: str
    mapping: str
    objects: int
    rollout: int


def task_spec(name="Lift"):
    if name=="Lift":
        return NativeTrainingTask("Isaac-Lift-Franka","Isaac-Lift-Franka-O3DENative",
            "isaaclab_tasks.core.lift.config.franka.franka_env_cfg:FrankaLiftEnvCfg","lift_franka.json",52,32)
    if name=="AnymalDFlat":
        return NativeTrainingTask("Isaac-Velocity-Flat-AnymalD","Isaac-Velocity-Flat-AnymalD-O3DENative",
            "isaaclab_tasks.core.velocity.config.anymal_d.flat_env_cfg:AnymalDFlatEnvCfg","rough_anymal.json",68,24)
    raise ValueError("Only Lift and AnymalDFlat native training are supported")


def resolve_training_paths(args):
    from .launch_lift import resolve_paths, validate_paths
    paths=resolve_paths(args)
    return validate_paths(replace(paths,mapping=paths.project/"mappings_v2.7"/task_spec(args.task).mapping))


TASK=task_spec().alias
_session=None


def parse_args(argv=None):
    from .launch_lift import parse_args as daily_args
    defaults=daily_args([])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("Train","Play","Resume"),default="Train")
    p.add_argument("--task",choices=("Lift","AnymalDFlat"),default="Lift")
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


def register_native_lift():
    import gymnasium as gym
    import isaaclab_tasks
    if _session is None:raise RuntimeError("native callback requires the owned finite session")
    task=getattr(_session,"task",task_spec())
    if task.alias not in gym.registry:
        base=gym.spec(task.base)
        kwargs=dict(base.kwargs)
        kwargs["env_cfg_entry_point"]="isaaclab_o3de.native.train_lift:native_env_cfg"
        gym.register(id=task.alias,entry_point="isaaclab_o3de.native.train_lift:make_env",
                     disable_env_checker=True,kwargs=kwargs)


def native_env_cfg():
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_o3de.visualizers import O3DEBackendCfg
    if _session is None:raise RuntimeError("native configuration requires the owned finite session")
    task=getattr(_session,"task",task_spec())
    module,cls=task.cfg.split(":")
    cfg=getattr(importlib.import_module(module),cls)()
    cfg.sim.visualizer_cfgs=[VisualizerCfg(backend=O3DEBackendCfg(mode="native",
        native_mapping_path=str(_session.paths.mapping),o3de_project_path=str(_session.paths.project),
        native_disable_remote_console=True,native_log_path=str(_session.run_dir/"native") if _session.run_dir else ""),
        eye=(-2.25,0.,0.75) if task.base=="Isaac-Lift-Franka" else (3.,-3.,2.),
        lookat=(0.,0.,0.45))]
    return cfg


def make_env(cfg,**kwargs):
    from isaaclab.envs import ManagerBasedRLEnv
    from .lift_session import BoundedNativeLiftEnv
    if _session is None:raise RuntimeError("native environment requires the owned finite session")
    if cfg.scene.num_envs!=4 or type(cfg.sim.physics).__name__!="NewtonCfg" or type(cfg.sim.physics.solver_cfg).__name__!="MJWarpSolverCfg":
        raise ValueError("only 4env Lift / ANYmal-D Flat with the original Newton MJWarp configuration is supported")
    env=ManagerBasedRLEnv(cfg=cfg,**kwargs)
    try:
        _session.attach(env)
        return BoundedNativeLiftEnv(env,_session)
    except BaseException:
        env.close()
        raise


def main(argv=None):
    global _session
    from .launch_lift import await_supervisor, offline_native_policy, write_summary, check_deadline
    args=parse_args(argv)
    coop=270 if args.mode=="Resume" else 165
    deadline=time.monotonic()+min(coop,args.deadline_unix-time.time() if args.deadline_unix else coop)
    task=task_spec(args.task)
    result=dict(mode="native",configuration="release",task=task.base,alias=task.alias,action=args.mode,
                pid=os.getpid(),num_envs=4,iterations=args.iterations,phase="preflight",closed=False)
    try:
        validate_request(args)
        paths=resolve_training_paths(args)
        if args.run_dir is not None:
            args.run_dir=args.run_dir.resolve()
            workspace=Path(__file__).resolve().parents[5]
            if not args.run_dir.is_relative_to(workspace/"tmp"):
                raise ValueError("run directory must be within this existing Workspace/tmp")
        if args.check_only:
            print("Native RL file-only preflight passed (no host imported)",flush=True)
            return 0
        if args.run_dir is None or not args.launch_token:
            raise ValueError("Use start_native_lift_training.ps1 with its actual-worker watchdog")
    except (ValueError,OSError) as exc:
        print(f"Native RL preflight: {exc}",file=sys.stderr,flush=True)
        return 2
    native=None;own_context=False;rc=0
    try:
        await_supervisor(args.run_dir,deadline,args.launch_token)
        os.environ["ISAACSIM_ASSET_ROOT"]=str(paths.assets)
        os.environ["ISAACLAB_O3DE_PROJECT_PATH"]=str(paths.project)
        sys.addaudithook(offline_native_policy)
        import warp as wp
        wp.config.enable_backward=False
        from .lift_session import LiftSession,PlaybackComplete
        _session=LiftSession(args,paths,deadline,result)
        _session.checkpoint_input()
        from . import load_native
        native=load_native()
        if Path(native.__file__).resolve()!=paths.module.resolve() or native.is_open():
            raise RuntimeError("Release module mismatch or an unowned existing native context")
        own_context=True
        from isaaclab_rl.entrypoints.api import TrainingRequest,PlaybackRequest,train,play
        backend=("--external_callback","isaaclab_o3de.native.train_lift.register_native_lift")
        common=dict(backend="rsl_rl",task=task.alias,num_envs=4,seed=42,device="cuda:0",
                    checkpoint=args.checkpoint,hydra_args=("physics=newton_mjwarp",))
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
    from isaaclab_o3de.native.train_lift import main
    raise SystemExit(main())
