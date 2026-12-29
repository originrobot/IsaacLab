"""Second-task contracts; local USD/configuration reads only, never a host or simulation."""
import contextlib
import io
import json
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

class NativeAnymalTrainingTests(unittest.TestCase):
    def module(self):
        import importlib
        return importlib.import_module("isaaclab_o3de.native.train_lift")

    def test_task_allowlist_keeps_lift_default_and_original_rollout(self):
        m=self.module()
        self.assertEqual(m.parse_args([]).task,"Lift")
        a=m.parse_args(["--task","AnymalDFlat"])
        task=m.task_spec(a.task)
        self.assertEqual((task.base,task.alias,task.mapping,task.objects,task.rollout),
                         ("Isaac-Velocity-Flat-AnymalD","Isaac-Velocity-Flat-AnymalD-O3DENative","rough_anymal.json",68,24))
        self.assertEqual((m.task_spec("Lift").objects,m.task_spec("Lift").rollout),(52,32))
        for bad in ("Reach","AnymalDRough","all"):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                m.parse_args(["--task",bad])

    def test_selected_session_budget_is_original_24_steps_not_lift_32(self):
        from isaaclab_o3de.native.lift_session import LiftSession
        m=self.module();args=m.parse_args(["--task","AnymalDFlat"])
        args.run_dir=None;result={}
        session=LiftSession(args,None,time.monotonic()+10,result)
        self.assertEqual((session.task.objects,session.gate.limit,result["requested_steps"]),(68,48,48))

    def test_alias_only_changes_viewer_not_original_task_or_ppo(self):
        import gymnasium as gym
        import isaaclab_tasks
        from isaaclab_tasks.utils import resolve_task_config
        from isaaclab_o3de.native.launch_lift import resolve_paths
        m=self.module();task=m.task_spec("AnymalDFlat")
        original=dict(gym.spec(task.base).kwargs)
        m._session=SimpleNamespace(task=task,paths=m.resolve_training_paths(m.parse_args(["--task","AnymalDFlat"])),run_dir=None)
        try:
            m.register_native_lift()
            base,agent=resolve_task_config(task.base,"rsl_rl_cfg_entry_point",overrides=["physics=newton_mjwarp"])
            native,native_agent=resolve_task_config(task.alias,"rsl_rl_cfg_entry_point",overrides=["physics=newton_mjwarp"])
            a,b=base.to_dict(),native.to_dict()
            a["sim"].pop("visualizer_cfgs");b["sim"].pop("visualizer_cfgs")
            self.assertEqual(a,b);self.assertEqual(agent.to_dict(),native_agent.to_dict())
            self.assertEqual(agent.num_steps_per_env,24)
            self.assertEqual(base.scene.terrain.terrain_type,"plane")
            self.assertIsNone(base.scene.height_scanner)
            self.assertIsNone(base.observations.policy.height_scan)
            self.assertEqual(native.sim.visualizer_cfgs[0].backend.mode,"native")
            self.assertTrue(native.sim.visualizer_cfgs[0].backend.native_disable_remote_console)
            self.assertFalse(native.sim.visualizer_cfgs[0].backend.native_objects)
            self.assertEqual(gym.spec(task.base).kwargs,original)
            self.assertEqual(resolve_paths(m.parse_args([])).mapping.name,"lift_franka.json")
            network=Path(base.scene.robot.actuators["legs"].network_file)
            self.assertTrue(network.is_file(),str(network))
        finally:m._session=None

    def test_existing_anymal_products_resolve_all_68_bodies_using_official_plan(self):
        from pxr import Usd
        from isaaclab.cloner.clone_plan import make_clone_plan
        from isaaclab_o3de.visualizers.clone_source_visuals import build_objects,SourceResolutionError
        m=self.module();paths=m.resolve_training_paths(m.parse_args(["--task","AnymalDFlat"]))
        asset=paths.assets/"Isaac/IsaacLab/Robots/ANYbotics/ANYmal-D/anymal_d.usd"
        stage=Usd.Stage.CreateInMemory()
        robot=stage.DefinePrim("/World/envs/env_0/Robot","Xform")
        robot.GetReferences().AddReference(str(asset))
        robot.GetVariantSet("Colliders").SetVariantSelection("minimal")
        mapping=json.loads(paths.mapping.read_text(encoding="utf-8-sig"))
        links=[x["link"] for x in mapping["robots"][0]["links"]]
        published=[f"/World/envs/env_{n}/Robot/{link}" for n in range(4) for link in links]
        plan=make_clone_plan((SimpleNamespace(prim_path="/World/envs/env_{}/Robot",spawn=None),),
                             world_prototypes=[(0,)],num_worlds=4,env_template="/World/envs/env_{}")
        provider=SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
        objects,proof=build_objects(provider,stage,mapping,4,paths.project,plan=plan)
        self.assertEqual(len(objects),68);self.assertEqual([o["path"] for o in objects],published)
        self.assertEqual(sum(len(o["visuals"]) for o in objects),152)
        for obj,item in zip(objects,proof):
            self.assertEqual(item["env_id"],int(obj["path"].split("env_")[-1].split("/")[0]))
            self.assertTrue(item["source_path"].startswith("/World/envs/env_0/Robot/"))
            self.assertTrue(stage.GetPrimAtPath(item["source_path"]))
            for visual in item["visuals"]:self.assertTrue(stage.GetPrimAtPath(visual["usd_path"]))
            for visual in obj["visuals"]:self.assertTrue((paths.project/"Cache/pc"/visual["product"]).is_file())
        self.assertFalse(any("terrain" in v["product"] or "rough_anymal/" in v["product"] for o in objects for v in o["visuals"]))
        bad=json.loads(json.dumps(mapping));bad["robots"][0]["links"][0]["visuals"][0]["prim_path"]="/panda/fake"
        with self.assertRaises(SourceResolutionError):build_objects(provider,stage,bad,4,paths.project,plan=plan)

    def test_actual_powershell_allowlist_and_file_only_preflight(self):
        import subprocess
        import tempfile
        I=Path(__file__).resolve().parents[3]
        script=I/"scripts/reinforcement_learning/start_native_lift_training.ps1"
        with tempfile.TemporaryDirectory(dir=I.parent/"tmp") as tmp:
            for task in ("Lift","AnymalDFlat"):
                r=subprocess.run(["powershell.exe","-NoProfile","-File",str(script),"-Task",task,"-CheckOnly",
                                  "-RunDirectory",str(Path(tmp)/task)],capture_output=True,text=True,timeout=60)
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                self.assertIn("no host imported",(Path(tmp)/task/"stdout.log").read_text(encoding="utf-8-sig"))
            r=subprocess.run(["powershell.exe","-NoProfile","-File",str(script),"-Task","AnymalDRough","-CheckOnly"],
                             capture_output=True,text=True,timeout=40)
            self.assertNotEqual(r.returncode,0)
            self.assertNotIn("ValidateSet",r.stderr)

    def test_changed_ppo_rollout_fails_closed_before_any_training_steps(self):
        import tempfile
        import torch
        from isaaclab_o3de.native.lift_session import LiftSession
        m=self.module();I=Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory(dir=I.parent/"tmp") as tmp:
            args=m.parse_args(["--task","AnymalDFlat"]);args.run_dir=Path(tmp)
            session=LiftSession(args,None,time.monotonic()+10,{})
            runner=SimpleNamespace(cfg={"num_steps_per_env":32},current_learning_iteration=0,
                alg=SimpleNamespace(save=lambda:{"actor_state_dict":{"weight":torch.tensor([1.])},
                                                "critic_state_dict":{},"optimizer_state_dict":{}}))
            with self.assertRaisesRegex(RuntimeError,"original PPO rollout changed"):
                session.runner_event("initialized",runner)
            self.assertEqual(session.gate.completed,0)

if __name__=="__main__":unittest.main()
