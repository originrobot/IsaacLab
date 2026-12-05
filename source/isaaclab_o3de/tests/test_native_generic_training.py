"""Generic native contracts: offline configs/USD/GLB only; never a host."""
import importlib
import importlib.util
import json
import os
import time
import unittest
import torch  # Windows requires Torch DLL initialization before USD, as the real task entry does.
from pathlib import Path
from types import SimpleNamespace

class GenericNativeTests(unittest.TestCase):
    def module(self,name):
        full="isaaclab_o3de.native."+name
        self.assertIsNotNone(importlib.util.find_spec(full),"generic product entry/capability/catalog module is required")
        return importlib.import_module(full)

    def paths(self):
        m=self.module("train_native")
        return m.resolve_paths(m.parse_args([]))

    def test_formal_id_cli_not_two_task_allowlist_and_still_finite(self):
        m=self.module("train_native")
        a=m.parse_args(["--task","Isaac-Cartpole"])
        self.assertEqual((a.task,a.num_envs,a.iterations,a.max_steps),("Isaac-Cartpole",4,2,384))
        self.assertEqual(m.parse_args([]).task,"Isaac-Lift-Franka")
        self.assertEqual(m.parse_args(["--task","Isaac-Not-A-Real-Task"]).task,"Isaac-Not-A-Real-Task")
        for argv in (["--iterations","0"],["--iterations","13"],["--max-steps","385"],["--num-envs","8"]):
            import contextlib,io
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):m.parse_args(argv)

    def test_generic_catalog_is_required_not_prim_name_heuristics(self):
        m=self.module("asset_catalog")
        self.assertTrue(callable(m.build_auto_objects))
        self.assertTrue(callable(m.AssetCatalog))

    def prepare(self,task):
        m=self.module("train_native");a=m.parse_args(["--task",task]);paths=m.resolve_paths(a)
        os.environ["ISAACSIM_ASSET_ROOT"]=str(paths.assets)
        return self.module("task_capabilities").prepare_task(task,a,paths)

    def test_original_configs_and_ppo_preserved_for_formal_ids(self):
        import gymnasium as gym
        from isaaclab_tasks.utils import resolve_task_config
        m=self.module("train_native")
        for task,rollout in [("Isaac-Lift-Franka",32),("Isaac-Velocity-Flat-AnymalD",24),("Isaac-Cartpole",16)]:
            contract,cfg,agent,report=self.prepare(task)
            self.assertEqual((contract.base,contract.rollout),(task,rollout))
            self.assertTrue(report["state_only"]);self.assertTrue(report["resource_preflight"])
            original=dict(gym.spec(task).kwargs)
            m._session=SimpleNamespace(task=contract,paths=self.paths(),run_dir=None)
            try:
                m.register_native_task()
                native,nagent=resolve_task_config(contract.alias,"rsl_rl_cfg_entry_point",overrides=list(contract.physics_args))
                x,y=cfg.to_dict(),native.to_dict();x["scene"]["num_envs"]=y["scene"]["num_envs"]
                x["sim"].pop("visualizer_cfgs");y["sim"].pop("visualizer_cfgs")
                self.assertEqual(x,y);self.assertEqual(agent.to_dict(),nagent.to_dict())
                self.assertTrue(native.sim.visualizer_cfgs[0].backend.native_auto_mapping)
                self.assertEqual(gym.spec(task).kwargs,original)
            finally:m._session=None

    def test_camera_unknown_task_and_unsupported_cube_fail_before_host(self):
        c=self.module("task_capabilities")
        for task,word in [("Isaac-Does-Not-Exist","registered"),("Isaac-Cartpole-Camera","camera"),("Isaac-Reach-Franka","geometry")]:
            with self.subTest(task=task),self.assertRaises(c.CapabilityError) as e:self.prepare(task)
            self.assertIn(word,str(e.exception).lower())

    def test_aliases_are_only_backward_compatibility_and_original_rollout_caps_hold(self):
        c=self.module("task_capabilities")
        self.assertEqual(c.canonical_task_id("Lift"),"Isaac-Lift-Franka")
        self.assertEqual(c.canonical_task_id("AnymalDFlat"),"Isaac-Velocity-Flat-AnymalD")
        self.assertEqual(c.canonical_task_id("Isaac-Cartpole"),"Isaac-Cartpole")
        m=self.module("train_native");paths=self.paths();a=m.parse_args(["--task","Isaac-Lift-Franka","--max-steps","63"])
        with self.assertRaisesRegex(c.CapabilityError,"step"):c.prepare_task(a.task,a,paths)
        for mode in ("Play","Resume"):
            with self.assertRaises(ValueError):m.validate_request(m.parse_args(["--mode",mode]))

    def test_referenced_robot_composition_maps_not_leaf_specs_or_geometry_guess(self):
        from pxr import Usd,UsdPhysics
        from isaaclab.cloner.clone_plan import make_clone_plan
        cat=self.module("asset_catalog");nested_source_recovered=False
        for task,expected in (("Isaac-Lift-Franka",44),("Isaac-Velocity-Flat-AnymalD",68)):
            with self.subTest(task=task):
                _,cfg,_,_=self.prepare(task);stage=Usd.Stage.CreateInMemory()
                root=stage.DefinePrim("/World/envs/env_0/Robot","Xform");root.GetReferences().AddReference(cfg.scene.robot.spawn.usd_path)
                for k,v in (cfg.scene.robot.spawn.variants or {}).items():root.GetVariantSet(k).SetVariantSelection(v)
                bodies=[str(p.GetPath()) for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
                published=["/World/envs/env_"+str(n)+p.removeprefix("/World/envs/env_0") for n in range(4) for p in bodies]
                plan=make_clone_plan((SimpleNamespace(prim_path="/World/envs/env_{}/Robot",spawn=None),),world_prototypes=[(0,)],num_worlds=4,env_template="/World/envs/env_{}")
                try:objects,proof,_pm,_tx=cat.build_auto_objects(SimpleNamespace(backend=SimpleNamespace(transform_paths=published)),stage,4,self.paths().project,plan)
                except cat.MappingError as exc:self.fail("referenced source composition must bind without guessing: "+str(exc))
                self.assertEqual(len(objects),expected)
                for entry in proof:
                    for visual in entry["visuals"]:
                        self.assertTrue(visual["geometry_verified"]);self.assertIn("composition_arcs",visual)
                        self.assertTrue(any(a["source_path"]==visual["export_source"] and a["roundtrip_verified"] for a in visual["composition_arcs"]))
                nested_source_recovered |= any(v["export_source"] not in (v["usd_path"],*[str(x.path) for x in stage.GetPrimAtPath(v["usd_path"]).GetPrimStack()]) for e in proof for v in e["visuals"])
        self.assertTrue(nested_source_recovered)

    def test_heterogeneous_actual_source_geometry_is_not_export_env_number(self):
        import trimesh
        from pxr import Usd,UsdGeom,UsdPhysics
        from isaaclab.cloner.clone_plan import make_clone_plan
        from isaaclab.cloner import path as cloner_path
        from isaaclab.sim.spawners.meshes.meshes import _axis_transform
        cat=self.module("asset_catalog");_,cfg,_,_=self.prepare("Isaac-Lift-Franka")
        variants=cfg.scene.object.spawn.assets_cfg
        assets=[SimpleNamespace(prim_path="/World/envs/env_{}/Object",spawn=x) for x in variants]
        plan=make_clone_plan(assets,world_prototypes=[(i,) for i in range(len(assets))],num_worlds=4,env_template="/World/envs/env_{}")
        stage=Usd.Stage.CreateInMemory()
        sources=cloner_path.get_asset_prototype_paths(plan)
        for spawn,source in zip(variants,sources):
            if source is None:continue
            kind=type(spawn).__name__
            if kind=="MeshCuboidCfg":mesh=trimesh.creation.box(spawn.size)
            elif kind=="MeshSphereCfg":mesh=trimesh.creation.uv_sphere(radius=spawn.radius)
            else:mesh=trimesh.creation.capsule(radius=spawn.radius,height=spawn.height,transform=_axis_transform(spawn.axis))
            stage.DefinePrim(source,"Xform");geom=UsdGeom.Mesh.Define(stage,source+"/geometry/mesh")
            geom.GetPointsAttr().Set(mesh.vertices.tolist());geom.GetFaceVertexCountsAttr().Set([3]*len(mesh.faces));geom.GetFaceVertexIndicesAttr().Set(mesh.faces.ravel().tolist());UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        published=[f"/World/envs/env_{i}/Object" for i in range(4)]
        objects,proof,_pm,_tx=cat.build_auto_objects(SimpleNamespace(backend=SimpleNamespace(transform_paths=published)),stage,4,self.paths().project,plan)
        self.assertEqual(len(objects),4);self.assertTrue(all(len(o["visuals"])==1 for o in objects))
        self.assertTrue(all(v["geometry_verified"] for p in proof for v in p["visuals"]))
        self.assertEqual([p["source_path"] for p in proof],[sources[int(i)] for i in plan.topology.world_prototype_layout])
        # A valid existing source label cannot justify a different geometry.
        prim=stage.GetPrimAtPath(proof[0]["visuals"][0]["usd_path"])
        points=list(UsdGeom.Mesh(prim).GetPointsAttr().Get());points[0][0]+=0.001
        UsdGeom.Mesh(prim).GetPointsAttr().Set(points)
        with self.assertRaises(cat.MappingError):cat.build_auto_objects(SimpleNamespace(backend=SimpleNamespace(transform_paths=published)),stage,4,self.paths().project,plan)

    def test_capability_errors_do_not_install_or_substitute_backend(self):
        from unittest.mock import patch
        import importlib.metadata
        import gymnasium as gym
        c=self.module("task_capabilities");m=self.module("train_native");a=m.parse_args([]);paths=self.paths()
        with patch.object(c.importlib.metadata,"version",side_effect=importlib.metadata.PackageNotFoundError("rsl-rl-lib")):
            with self.assertRaisesRegex(c.CapabilityError,"missing installed dependency"):c.prepare_task(a.task,a,paths)
        with self.assertRaisesRegex(c.CapabilityError,"no download/export/install"):c.require_local_file("https://example.invalid/model.usd","USD")
        for name,entry,kwargs,expected in (
            ("T11-NoRSL","isaaclab.envs:ManagerBasedRLEnv",{},"no original RSL"),
            ("T11-Direct","isaaclab.envs:DirectRLEnv",{"rsl_rl_cfg_entry_point":"unused"},"unsupported environment")):
            gym.register(id=name,entry_point=entry,kwargs=kwargs)
            try:
                with self.assertRaisesRegex(c.CapabilityError,expected):c.prepare_task(name,a,paths)
            finally:del gym.registry[name]

    def test_export_ambiguity_and_unknown_source_fail_closed(self):
        from pxr import Usd,UsdGeom
        c=self.module("asset_catalog");catalog=c.AssetCatalog(self.paths().project)
        _,cfg,_,_=self.prepare("Isaac-Cartpole");stage=Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
        prim=next(p for p in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()) if c.visible_geometry(p))
        proof=catalog.match(prim);record=next(r for r in catalog.records if r["product"]==proof["product"] and r["export_source"]==proof["export_source"])
        bad=dict(record,product="synthetic_duplicate.glb.azmodel",export_hash="different-authored-material")
        catalog.by_source.setdefault(record["export_source"],[]).append(bad)
        with self.assertRaisesRegex(c.MappingError,"ambiguous"):catalog.match(prim)
        fresh=Usd.Stage.CreateInMemory();unknown=UsdGeom.Cube.Define(fresh,"/NoAuthoredSource").GetPrim();UsdGeom.Cube(unknown).GetSizeAttr().Set(1.0)
        with self.assertRaisesRegex(c.MappingError,"authored identities"):c.AssetCatalog(self.paths().project).match(unknown)

    def test_visible_procedural_collision_mesh_is_not_silently_omitted(self):
        from pxr import Usd,UsdGeom,UsdPhysics
        stage=Usd.Stage.CreateInMemory();prim=UsdGeom.Mesh.Define(stage,"/World/Object/geometry/mesh").GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        self.assertTrue(self.module("asset_catalog").visible_geometry(prim))
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("invisible")
        self.assertFalse(self.module("asset_catalog").visible_geometry(prim))

    def test_actual_cartpole_usd_binds_every_body_via_official_clone_plan(self):
        from pxr import Usd,UsdPhysics
        from isaaclab.cloner.clone_plan import make_clone_plan
        catalog=self.module("asset_catalog");paths=self.paths();contract,cfg,agent,report=self.prepare("Isaac-Cartpole")
        stage=Usd.Stage.CreateInMemory();root=stage.DefinePrim("/World/envs/env_0/Robot","Xform")
        root.GetReferences().AddReference(cfg.scene.robot.spawn.usd_path)
        bodies=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        plan=make_clone_plan((SimpleNamespace(prim_path="/World/envs/env_{}/Robot",spawn=None),),world_prototypes=[(0,)],num_worlds=4,env_template="/World/envs/env_{}")
        from isaaclab.cloner import path as cloner_path
        match=cloner_path.match
        suffixes=[match(p,"/World/envs/env_{}").suffix for p in bodies]
        published=[f"/World/envs/env_{n}"+s for n in range(4) for s in suffixes]
        provider=SimpleNamespace(backend=SimpleNamespace(transform_paths=published))
        objects,proof,_pm,_tx=catalog.build_auto_objects(provider,stage,4,paths.project,plan)
        self.assertEqual(len(objects),12);self.assertEqual([x["path"] for x in objects],published)
        self.assertEqual(len(proof),12)
        for item in proof:
            self.assertTrue(item["source_path"].startswith("/World/envs/env_0/"))
            for v in item["visuals"]:
                self.assertTrue(v["geometry_verified"])
                self.assertTrue(v["glb_sha256"]);self.assertTrue(v["product_sha256"])
        bad=SimpleNamespace(backend=SimpleNamespace(transform_paths=published+["/World/envs/env_3/Missing"]))
        with self.assertRaises(ValueError):catalog.build_auto_objects(bad,stage,4,paths.project,plan)

if __name__=="__main__":unittest.main()
