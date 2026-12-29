"""Offline clone-plan source resolution for kitless multi-env visual mapping."""
from types import SimpleNamespace
import unittest
from isaaclab.cloner.clone_plan import make_clone_plan
from isaaclab_o3de.visualizers.clone_source_visuals import SourceResolutionError, resolve_published_body_source


def plan_four():
    cfgs = (
        SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),
        SimpleNamespace(prim_path="/World/envs/env_{}/Object", spawn=None),
        SimpleNamespace(prim_path="/World/envs/env_{}/table", spawn=None),
        SimpleNamespace(prim_path="/World/GroundPlane", spawn=None),
    )
    return make_clone_plan(
        cfgs,
        world_prototypes=[(0, 1, 2)],
        num_worlds=4,
        shared_assets=(3,),
        env_template="/World/envs/env_{}",
    )



def plan_heterogeneous_objects():
    """Two official world prototypes share dest /Object but have different authored sources.

    Sequential equal weights with 4 worlds assign layout [0, 0, 1, 1], so env_0/env_1
    read env_0/Object and env_2/env_3 read the first world of prototype 1, env_2/Object.
    """
    cfgs = (
        SimpleNamespace(prim_path="/World/envs/env_{}/Robot", spawn=None),
        SimpleNamespace(prim_path="/World/envs/env_{}/Object", spawn=None),
        SimpleNamespace(prim_path="/World/envs/env_{}/Object", spawn=None),
        SimpleNamespace(prim_path="/World/envs/env_{}/table", spawn=None),
        SimpleNamespace(prim_path="/World/GroundPlane", spawn=None),
    )
    return make_clone_plan(
        cfgs,
        world_prototypes=[(0, 1, 3), (0, 2, 3)],
        num_worlds=4,
        shared_assets=(4,),
        env_template="/World/envs/env_{}",
    )


class ResolvePublishedBodySource(unittest.TestCase):
    def setUp(self):
        self.plan = plan_four()

    def test_env1_robot_body_maps_to_env0_source_without_rewriting_identity(self):
        published = "/World/envs/env_1/Robot/Geometry/panda_link0"
        resolved = resolve_published_body_source(self.plan, published)
        self.assertEqual(resolved.published_path, published)
        self.assertEqual(resolved.source_path, "/World/envs/env_0/Robot/Geometry/panda_link0")
        self.assertEqual(resolved.env_id, 1)
        self.assertEqual(resolved.source_root, "/World/envs/env_0/Robot")

    def test_env0_object_source_is_the_authored_prim(self):
        published = "/World/envs/env_0/Object"
        resolved = resolve_published_body_source(self.plan, published)
        self.assertEqual(resolved.source_path, published)
        self.assertEqual(resolved.env_id, 0)

    def test_shared_world_prim_is_not_forced_through_env0(self):
        resolved = resolve_published_body_source(self.plan, "/World/GroundPlane")
        self.assertEqual(resolved.source_path, "/World/GroundPlane")
        self.assertIsNone(resolved.env_id)

    def test_unplanned_env_path_is_rejected_even_if_env0_string_replace_would_succeed(self):
        with self.assertRaises(SourceResolutionError):
            resolve_published_body_source(self.plan, "/World/envs/env_1/NotInPlan/body")

    def test_missing_plan_is_rejected(self):
        with self.assertRaises(SourceResolutionError):
            resolve_published_body_source(None, "/World/envs/env_1/Robot")

    def test_out_of_range_env_is_rejected(self):
        with self.assertRaises(SourceResolutionError):
            resolve_published_body_source(self.plan, "/World/envs/env_9/Robot")


    def test_heterogeneous_object_uses_the_layout_prototype_source(self):
        plan = plan_heterogeneous_objects()
        self.assertEqual(list(plan.topology.world_prototype_layout), [0, 0, 1, 1])
        cases = {
            "/World/envs/env_0/Object": ("/World/envs/env_0/Object", 0),
            "/World/envs/env_1/Object": ("/World/envs/env_0/Object", 1),
            "/World/envs/env_2/Object": ("/World/envs/env_2/Object", 2),
            "/World/envs/env_3/Object": ("/World/envs/env_2/Object", 3),
        }
        for published, (source, env_id) in cases.items():
            with self.subTest(published=published):
                resolved = resolve_published_body_source(plan, published)
                self.assertEqual(resolved.published_path, published)
                self.assertEqual(resolved.source_path, source)
                self.assertEqual(resolved.env_id, env_id)
                self.assertEqual(resolved.source_root, source)

    def test_heterogeneous_robot_still_uses_first_shared_robot_source(self):
        plan = plan_heterogeneous_objects()
        published = "/World/envs/env_3/Robot/Geometry/panda_link0"
        resolved = resolve_published_body_source(plan, published)
        self.assertEqual(resolved.published_path, published)
        self.assertEqual(resolved.source_path, "/World/envs/env_0/Robot/Geometry/panda_link0")
        self.assertEqual(resolved.env_id, 3)
        self.assertEqual(resolved.source_root, "/World/envs/env_0/Robot")


class BuildObjectsUsesSourcePrims(unittest.TestCase):
    def test_env1_uses_source_prim_and_keeps_published_path(self):
        from isaaclab_o3de.visualizers.clone_source_visuals import bind_published_bodies

        published = [
            "/World/envs/env_0/Robot/Geometry/panda_link0",
            "/World/envs/env_1/Robot/Geometry/panda_link0",
        ]
        stage = {
            "/World/envs/env_0/Robot/Geometry/panda_link0": {"kind": "body"},
            "/World/envs/env_0/Robot/visual": {"kind": "visual", "local": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.1, 0, 0, 1]]},
        }
        mapping = {
            "links": {"panda_link0": {"visuals": [{"prim_path": "/visual", "product": "existing.azmodel"}]}},
        }
        objects, proof = bind_published_bodies(plan_four(), published, stage, mapping)
        self.assertEqual([o["path"] for o in objects], published)
        self.assertEqual(objects[0]["visuals"][0]["product"], "existing.azmodel")
        self.assertEqual(objects[1]["visuals"][0]["product"], "existing.azmodel")
        self.assertEqual(objects[0]["visuals"][0]["position"], objects[1]["visuals"][0]["position"])
        self.assertEqual(proof[1]["source_path"], "/World/envs/env_0/Robot/Geometry/panda_link0")
        self.assertEqual(proof[1]["visuals"][0]["usd_path"], "/World/envs/env_0/Robot/visual")
        self.assertNotIn("/World/envs/env_1/", proof[1]["visuals"][0]["usd_path"])

    def test_missing_source_prim_still_fails(self):
        from isaaclab_o3de.visualizers.clone_source_visuals import bind_published_bodies, SourceResolutionError

        with self.assertRaises(SourceResolutionError):
            bind_published_bodies(
                plan_four(),
                ["/World/envs/env_1/Robot/Geometry/panda_link0"],
                {},
                {"links": {"panda_link0": {"visuals": [{"prim_path": "/visual", "product": "existing.azmodel"}]}}},
            )


if __name__ == "__main__":
    unittest.main()
