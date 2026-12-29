"""Host-free capability resolution of registered manager-based state PPO tasks."""
from __future__ import annotations
from dataclasses import dataclass
import importlib.metadata
import re
from pathlib import Path

class CapabilityError(ValueError):
    pass

@dataclass(frozen=True)
class TaskContract:
    base: str
    alias: str
    rollout: int
    physics_args: tuple[str,...]
    objects: int | None = None

def canonical_task_id(name):
    # Historical user aliases only; this is not a capability/task allowlist.
    return {"Lift":"Isaac-Lift-Franka","AnymalDFlat":"Isaac-Velocity-Flat-AnymalD",
            "Isaac-Lift-Franka-O3DENative":"Isaac-Lift-Franka",
            "Isaac-Velocity-Flat-AnymalD-O3DENative":"Isaac-Velocity-Flat-AnymalD"}.get(name,name)

def walk_config(value,path="cfg",seen=None):
    seen=set() if seen is None else seen
    if value is None or isinstance(value,(str,int,float,bool,bytes,Path)) or isinstance(value,type) or callable(value):return
    if id(value) in seen:return
    seen.add(id(value));yield path,value
    children=value.items() if isinstance(value,dict) else enumerate(value) if isinstance(value,(list,tuple)) else vars(value).items() if hasattr(value,"__dataclass_fields__") else ()
    for k,v in children:yield from walk_config(v,f"{path}.{k}",seen)

def require_local_file(value,label):
    p=Path(value)
    if "://" in str(value) or p.resolve().drive.upper()!="C:" or not p.is_file():raise CapabilityError(f"missing/remote {label}: {value}; requires existing local C: file, no download/export/install attempted")
    return p.resolve()

def preview_spawner(spawn,name,catalog):
    from pxr import Usd
    from .asset_catalog import visible_geometry
    kind=type(spawn).__name__
    if kind=="MultiAssetSpawnerCfg":
        return dict(asset=name,alternatives=[preview_spawner(child,f"{name}[{n}]",catalog) for n,child in enumerate(spawn.assets_cfg)],binding_pending_runtime=True)
    if hasattr(spawn,"usd_path"):
        file=require_local_file(spawn.usd_path,name+" USD");stage=Usd.Stage.Open(str(file))
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            for k,v in (getattr(spawn,"variants",None) or {}).items():stage.GetDefaultPrim().GetVariantSet(k).SetVariantSelection(v)
        geometry=[p for p in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()) if visible_geometry(p)]
        if not geometry:raise CapabilityError("no visible source geometry in "+str(file))
        for prim in geometry:catalog.match(prim)
        return dict(asset=name,usd=str(file),visible_prims=len(geometry))
    if kind=="CuboidCfg":
        catalog.preview_cube(min(spawn.size));return dict(asset=name,geometry="Cube",size=min(spawn.size),binding_pending_runtime=True)
    if kind in ("MeshCuboidCfg","MeshSphereCfg","MeshCapsuleCfg","MeshCylinderCfg","MeshConeCfg"):
        return dict(asset=name,**catalog.preview_mesh(spawn))
    raise CapabilityError("unsupported procedural/resource spawner "+kind)

def prepare_task(task_id,args,paths):
    for dist in ("rsl-rl-lib","torch","numpy","tensorboard"):
        try:importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError as exc:raise CapabilityError("missing installed dependency: "+dist+"; no installation attempted") from exc
    try:
        from rsl_rl.runners import OnPolicyRunner
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except (ImportError,OSError) as exc:
        raise CapabilityError("installed RSL/Torch/TensorBoard dependency cannot be imported: "+str(exc)+"; no installation attempted") from exc
    import gymnasium as gym
    import isaaclab_tasks
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_newton.physics import NewtonCfg,MJWarpSolverCfg
    from .asset_catalog import AssetCatalog
    base=canonical_task_id(task_id)
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*",base) or base not in gym.registry:raise CapabilityError("task ID is not registered: "+base)
    spec=gym.spec(base)
    if not spec.kwargs.get("rsl_rl_cfg_entry_point"):raise CapabilityError("registered task has no original RSL PPO entry: "+base)
    if spec.entry_point!="isaaclab.envs:ManagerBasedRLEnv":raise CapabilityError("unsupported environment entry point (only original ManagerBasedRLEnv currently supported): "+str(spec.entry_point))
    try:initial,_=resolve_task_config(base,"rsl_rl_cfg_entry_point",overrides=[])
    except (ValueError,KeyError,ImportError) as exc:raise CapabilityError("task configuration: "+str(exc)) from exc
    camera=[p for p,v in walk_config(initial.scene,"scene") if any("Camera" in c.__name__ for c in type(v).__mro__)]
    image_terms=[p for p,v in walk_config(initial.observations,"observations") if getattr(getattr(v,"func",None),"__name__","") in ("image","image_features","rgb","depth")]
    if camera or image_terms:raise CapabilityError("camera/image-policy training is deferred: "+", ".join(camera+image_terms))
    physics_args=() if isinstance(initial.sim.physics,NewtonCfg) and isinstance(initial.sim.physics.solver_cfg,MJWarpSolverCfg) else ("physics=newton_mjwarp",)
    try:cfg,agent=resolve_task_config(base,"rsl_rl_cfg_entry_point",overrides=list(physics_args))
    except (ValueError,KeyError,ImportError) as exc:raise CapabilityError("original task lacks usable Newton/RSL configuration: "+str(exc)) from exc
    if not isinstance(cfg.sim.physics,NewtonCfg) or not isinstance(cfg.sim.physics.solver_cfg,MJWarpSolverCfg):raise CapabilityError("task does not support the existing Newton MJWarp backend; no physics substitution")
    if "cnn" in type(agent.actor).__name__.lower():raise CapabilityError("camera/image policy model is deferred")
    rollout=agent.num_steps_per_env
    if not isinstance(rollout,int) or rollout<1:raise CapabilityError("invalid original PPO rollout")
    steps=args.play_steps if args.mode=="Play" else rollout*args.iterations
    if steps>args.max_steps or steps>384:raise CapabilityError(f"original rollout requires {steps} steps, above finite step cap {min(args.max_steps,384)}; reduce iterations, PPO is never changed")
    cfg.scene.num_envs=args.num_envs
    catalog=AssetCatalog(paths.project);preview=[];errors=[];excluded=[]
    for name,asset in vars(cfg.scene).items():
        if name.startswith("_"):continue
        if hasattr(asset,"terrain_type"):
            if asset.terrain_type!="plane":errors.append(f"{name}: generated/imported terrain needs exact source proof not currently supported")
            else:excluded.append(name+": shared static plane (not a published-body visual)")
        spawn=getattr(asset,"spawn",None)
        if spawn is None:continue
        kind=type(spawn).__name__
        if kind.endswith("LightCfg") or kind=="GroundPlaneCfg":excluded.append(name+": light/shared static plane");continue
        try:
            preview.append(preview_spawner(spawn,name,catalog))
        except (ValueError,OSError) as exc:errors.append(name+": "+str(exc))
    for path,obj in walk_config(cfg.scene,"scene"):
        network=getattr(obj,"network_file",None)
        if network:
            try:require_local_file(network,path+" network")
            except CapabilityError as exc:errors.append(str(exc))
    if errors:raise CapabilityError("resource/geometry preflight rejected; no host started:\n- "+"\n- ".join(errors))
    if not preview:raise CapabilityError("no supported visible asset sources in task configuration")
    contract=TaskContract(base,base+"-O3DEStateNative",rollout,physics_args)
    report=dict(requested_task=task_id,task=base,alias=contract.alias,state_only=True,physics="newton_mjwarp",rollout_steps=rollout,
        requested_steps=steps,num_envs=args.num_envs,iterations=args.iterations,max_steps=args.max_steps,
        resource_preflight=True,preview=preview,excluded_static=excluded,cached_catalog_records=len(catalog.records),
        final_mapping_pending_runtime=True,coverage="all published provider bodies and their visible default/render geometry, including shared visual/collision meshes; shared static plane/lights/debug markers are not included")
    return contract,cfg,agent,report
