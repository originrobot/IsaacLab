"""Bounded native Lift session; no policy, solver, or global monkeypatch."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import time

import gymnasium as gym
import numpy as np

from .launch_lift import check_deadline, write_summary


class PlaybackComplete(Exception):
    """Only the owned non-video playback exhausted its successful finite budget."""


class StepGate:
    def __init__(self, limit, deadline, *, play=False):
        if not 1 <= limit <= 384:
            raise ValueError("native Lift requires 1..384 finite steps")
        self.limit, self.deadline, self.play = limit, deadline, play
        self.completed = 0

    def before(self, healthy):
        if not healthy:
            raise RuntimeError("required native viewer was removed, closed, or replaced")
        check_deadline(self.deadline)
        if self.completed >= self.limit:
            if self.play:
                raise PlaybackComplete()
            raise RuntimeError("RSL requested more steps than the finite training budget")

    def after(self, healthy):
        if not healthy:
            raise RuntimeError("native viewer failed during env.step; refusing headless continuation")
        check_deadline(self.deadline)
        self.completed += 1


def pose_error(poses, actual):
    """Compare raw xyzw source to native matrices without normalizing either."""
    poses, actual = np.asarray(poses), np.asarray(actual)
    if poses.ndim != 2 or poses.shape[1] != 7 or actual.shape != (len(poses), 4, 4):
        raise ValueError("invalid native pose boundary shape")
    if not np.isfinite(poses).all() or not np.isfinite(actual).all():
        raise ValueError("non-finite native pose boundary")
    if np.max(np.abs(np.sum(poses[:, 3:].astype(np.float64)**2, axis=1) - 1)) > 1e-4:
        raise ValueError("source quaternion is not unit length; never normalize evidence")
    expected = np.repeat(np.eye(4)[None],len(poses),axis=0)
    x,y,z,w = poses[:,3:].astype(np.float64).T
    expected[:,0,0]=1-2*(y*y+z*z); expected[:,0,1]=2*(x*y-z*w); expected[:,0,2]=2*(x*z+y*w)
    expected[:,1,0]=2*(x*y+z*w); expected[:,1,1]=1-2*(x*x+z*z); expected[:,1,2]=2*(y*z-x*w)
    expected[:,2,0]=2*(x*z-y*w); expected[:,2,1]=2*(y*z+x*w); expected[:,2,2]=1-2*(x*x+y*y)
    expected[:,:3,3]=poses[:,:3]
    error=float(np.max(np.abs(expected-actual)))
    if error > 1e-4:
        raise RuntimeError(f"native matrix differs from unmodified provider source: {error}")
    return error


def cpu_state(value):
    """Freeze independent CPU arrays; no references back into live model/optimizer."""
    import torch
    if isinstance(value, torch.Tensor):
        result=value.detach().cpu().clone()
        if not torch.isfinite(result).all():
            raise ValueError("non-finite tensor in training/checkpoint data")
        return result
    if isinstance(value,dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,tuple): return tuple(cpu_state(v) for v in value)
    if isinstance(value,list): return [cpu_state(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        raise ValueError("non-finite scalar in training statistics")
    return value


def state_digest(value):
    import torch
    digest=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            t=v.detach().cpu().contiguous()
            digest.update((str(t.dtype)+str(tuple(t.shape))).encode())
            digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            digest.update(b"dict")
            for k in sorted(v,key=lambda x:(type(x).__name__,str(x))): visit(k);visit(v[k])
        elif isinstance(v,(tuple,list)):
            digest.update(type(v).__name__.encode())
            for item in v: visit(item)
        else: digest.update((type(v).__name__+json.dumps(v,sort_keys=True,allow_nan=False)).encode())
    visit(value)
    return digest.hexdigest()


def model_weights(state):
    return {k:v for k,v in state.items() if "obs_normalizer" not in k}


class BoundedNativeLiftEnv(gym.Wrapper):
    def __init__(self,env,session):
        super().__init__(env)
        self.session=session

    def step(self,actions):
        self.session.before_step()
        data=self.env.step(actions)
        self.session.after_step(data)
        return data

    def on_rsl_runner_event(self,event,runner):
        self.session.runner_event(event,runner)


class LiftSession:
    def __init__(self,args,paths,deadline,result,task=None):
        self.args,self.paths,self.deadline,self.result=args,paths,deadline,result
        self.run_dir=args.run_dir
        if task is None:
            from .train_lift import task_spec
            task=task_spec(getattr(args,"task","Lift"))
        self.task=task
        steps=args.play_steps if args.mode=="Play" else args.iterations*self.task.rollout
        self.gate=StepGate(steps,deadline,play=args.mode=="Play")
        self.env=self.viz=self.native=None
        self.previous_frame=-1
        self.pending_reset=False
        self.reset_sampled=False
        self.first_poses=None
        self.expected=None
        self.baseline=None
        self.runner=None
        result.update(requested_steps=steps,completed_steps=0,episodes=[0]*4,timeouts=[0]*4,
                      terminations=[0]*4,pose_samples=[],runner_events={})

    def checkpoint_input(self):
        if self.args.checkpoint:
            import torch
            path=Path(self.args.checkpoint)
            data=cpu_state(torch.load(path,map_location="cpu",weights_only=True))
            self.expected={k:data[k] for k in ("actor_state_dict","critic_state_dict","optimizer_state_dict","iter")}
            self.result["input_checkpoint"]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                                               "state_sha256":state_digest(self.expected),"iter":data["iter"]}

    def attach(self,env):
        from . import load_native
        from isaaclab_o3de.visualizers.native_visualizer import NativeO3DEVisualizer
        self.env=env
        viewers=env.unwrapped.sim.visualizers
        if len(viewers)!=1 or type(viewers[0]) is not NativeO3DEVisualizer:
            raise RuntimeError("exactly the product NativeO3DEVisualizer is required")
        self.viz=viewers[0];self.native=load_native()
        if self.native.pid()!=os.getpid() or not self.native.scene_ready() or not self.healthy():
            raise RuntimeError("same-process native host identity/readiness failed")
        self.objects=self.viz.scene_info["objects"]
        self.object_count=len(self.objects)
        if self.task.objects is not None and self.object_count!=self.task.objects:
            raise RuntimeError(f"expected the complete 4env/{self.task.objects}-object {self.task.base} mapping")
        proof=self.viz.mapping_proof
        if len(proof)!=self.object_count or {p["path"] for p in proof}!={o["path"] for o in self.objects}:
            raise RuntimeError("missing complete official clone-plan source proof")
        proof_file=self.run_dir/"mapping-proof.json"
        if proof_file.exists():raise RuntimeError("refusing to overwrite mapping proof")
        proof_file.write_text(json.dumps(proof,indent=2),encoding="utf-8")
        self.result["mapping_proof"]={"path":str(proof_file),"sha256":hashlib.sha256(proof_file.read_bytes()).hexdigest(),"objects":len(proof)}
        self.ids=np.array([o["id"] for o in self.objects],dtype=np.int64)
        self.paths_order=[o["path"] for o in self.objects]
        self.viz._binding.capture_observation_source=True
        console=json.loads(self.native.remote_console(False))
        if console.get("after_enabled") is not False or console.get("after_started") is not False:
            raise RuntimeError("RemoteConsole is not disabled")
        self.result.update(phase="running",native_pid=self.native.pid(),objects=self.object_count,remote_console=console,
                           module=str(self.native.__file__),runtime=str(self.paths.runtime))
        write_summary(self.run_dir,self.result)
        print("Native RL ready: "+json.dumps(self.result),flush=True)

    def healthy(self):
        return bool(self.env is not None and self.viz is not None and self.native is not None
                    and self.env.unwrapped.sim.visualizers==[self.viz] and self.viz.is_running()
                    and self.native.is_open() and self.native.pid()==os.getpid())

    def before_step(self): self.gate.before(self.healthy())

    def after_step(self,data):
        import torch
        obs,reward,terminated,truncated,extras=data
        # The policy receives the original data, not these independent validation reads.
        for item in [*obs.values(),reward]:
            if not torch.isfinite(item).all(): raise ValueError("non-finite observation/reward")
        cpu_state(extras)
        receipt=self.viz.last_tick
        if not receipt or receipt["last_applied_frame_id"]<=self.previous_frame or receipt["applied_count"]!=self.object_count:
            raise RuntimeError("native viewer did not apply a fresh complete provider frame")
        self.gate.after(self.healthy())
        self.previous_frame=receipt["last_applied_frame_id"]
        n=self.gate.completed
        if n==1 or n==self.gate.limit or (self.pending_reset and not self.reset_sampled):
            label="first" if n==1 else "last" if n==self.gate.limit else "post-reset"
            self.sample_pose(label)
            if self.pending_reset:self.reset_sampled=True
        done=(terminated|truncated).detach().cpu().numpy().astype(int)
        term=terminated.detach().cpu().numpy().astype(int);tout=truncated.detach().cpu().numpy().astype(int)
        for key,values in (("episodes",done),("terminations",term),("timeouts",tout)):
            self.result[key]=[int(a+b) for a,b in zip(self.result[key],values)]
        self.pending_reset=bool(done.any())
        self.result.update(completed_steps=n,last_frame=self.previous_frame,applied_count=self.object_count)

    def sample_pose(self,label):
        binding=self.viz._binding
        borrowed=binding.last_observation_source
        if borrowed is None: raise RuntimeError("missing independent provider source publication")
        source=np.array(borrowed,copy=True)
        rows=np.array([binding._rows[p] for p in self.paths_order],dtype=np.int64)
        actual=np.array(self.native.get_world_transforms(self.ids),copy=True)
        error=pose_error(source[rows],actual)
        if not np.array_equal(source,np.asarray(borrowed)):
            raise RuntimeError("provider source changed during boundary read")
        file=self.run_dir/(label+"-poses.npz")
        if file.exists(): raise RuntimeError("refusing to overwrite pose evidence")
        np.savez(file,source=source,rows=rows,ids=self.ids,actual=actual,paths=np.array(self.paths_order))
        if self.first_poses is None:self.first_poses=source[rows].copy()
        delta=float(np.max(np.abs(source[rows]-self.first_poses)))
        self.result["pose_samples"].append(dict(label=label,step=self.gate.completed,error=error,
            source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),actual_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
            source_unchanged=True,delta_from_first=delta,path=str(file)))
        if label=="last" and delta<=1e-6: raise RuntimeError("native task source poses did not change")

    def runner_event(self,event,runner):
        import torch
        check_deadline(self.deadline)
        self.runner=runner
        state=cpu_state(dict(runner.alg.save(),iter=runner.current_learning_iteration))
        summary={k:state_digest(state[k]) for k in state}
        summary["iteration"]=state["iter"]
        summary["actor_weights"]=state_digest(model_weights(state["actor_state_dict"]))
        file=self.run_dir/(event+"-state.pt")
        if file.exists():raise RuntimeError("refusing to overwrite runner boundary evidence")
        torch.save(state,file)
        summary["path"]=str(file)
        if event=="initialized":
            if runner.cfg["num_steps_per_env"]!=self.task.rollout:
                raise RuntimeError("original PPO rollout changed; finite session budget must be reviewed")
            self.result["rollout_steps_per_env"]=runner.cfg["num_steps_per_env"]
            self.baseline=state
        elif event=="loaded":
            if self.expected is None or any(state_digest(state[k])!=state_digest(v) for k,v in self.expected.items()):
                raise RuntimeError("actual loaded actor/critic/normalizer/optimizer/iteration differ from checkpoint")
            summary["matches_input_checkpoint"]=True
            self.baseline=state
        elif event=="finished":
            if self.gate.completed!=self.gate.limit:raise RuntimeError("incomplete RSL rollout count")
            if state_digest(model_weights(state["actor_state_dict"]))==state_digest(model_weights(self.baseline["actor_state_dict"])):
                raise RuntimeError("policy weights did not update")
            if state_digest(state["optimizer_state_dict"])==state_digest(self.baseline["optimizer_state_dict"]):
                raise RuntimeError("optimizer did not update")
            expected_iter=self.baseline["iter"]+self.args.iterations-1
            if state["iter"]!=expected_iter:raise RuntimeError("unexpected RSL last-index iteration semantics")
            path=Path(runner.logger.log_dir)/f"model_{state['iter']}.pt"
            saved=cpu_state(torch.load(path,map_location="cpu",weights_only=True))
            if any(state_digest(saved[k])!=state_digest(v) for k,v in state.items()):
                raise RuntimeError("final checkpoint differs from actual live runner state")
            self.result["checkpoint"]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"iter":state["iter"]}
            summary["weights_updated"]=True
        self.result["runner_events"][event]=summary
        write_summary(self.run_dir,self.result)
        check_deadline(self.deadline)

    def verify_finished(self):
        if self.gate.completed!=self.gate.limit:raise RuntimeError("incomplete finite session")
        events=self.result["runner_events"]
        if self.args.mode in ("Resume","Play") and not events.get("loaded",{}).get("matches_input_checkpoint"):
            raise RuntimeError("checkpoint load was not observed")
        if self.args.mode!="Play":
            if not events.get("finished",{}).get("weights_updated"):raise RuntimeError("training update/save was not observed")
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            accumulator=EventAccumulator(self.runner.logger.log_dir,size_guidance={"scalars":0}).Reload()
            tags=accumulator.Tags().get("scalars",[])
            losses=[t for t in tags if t.startswith("Loss/") and t!="Loss/learning_rate"]
            if not losses:raise RuntimeError("no PPO loss scalars were written")
            stats={}
            for tag in tags:
                values=accumulator.Scalars(tag)
                if any(not math.isfinite(v.value) for v in values):raise ValueError("non-finite TensorBoard statistic: "+tag)
                stats[tag]=dict(count=len(values),last=values[-1].value if values else None)
            self.result["training_statistics"]=stats
        check_deadline(self.deadline)
