"""N06 observation contracts; CPU fixture is not real-task acceptance."""
import os
import unittest
import numpy as np
from test_native_provider import PublishedCpuBackend, scene_object, P0, P1, binding_type
from isaaclab.scene_data import SceneDataProvider

class ObservationTests(unittest.TestCase):
    def test_snapshot_observation_does_not_change_owned_poses(self):
        backend = PublishedCpuBackend()
        before = backend.publication.transforms.numpy().copy()
        binding = binding_type()(SceneDataProvider(backend), [scene_object(P0), scene_object(P1)])
        frame = binding.snapshot()
        m = binding.last_observation
        self.assertEqual(m['output_bytes'], sum(a.nbytes for a in (frame.ids,frame.positions,frame.quaternions)))
        self.assertEqual(m['gather_copy_bytes'], 2*7*4)
        self.assertEqual(m['output_copy_bytes'], 2*7*4)
        self.assertEqual(m['known_array_allocations'], 5)
        self.assertEqual(m['device'], 'cpu')
        self.assertGreaterEqual(m['total_ns'], m['numpy_boundary_ns'])
        self.assertGreaterEqual(m['total_ns'], m['provider_get_ns'])
        self.assertGreaterEqual(m['packing_validation_ns'], 0)
        self.assertTrue(m['allocation_total_unmeasured'])
        frame.positions.fill(77)
        np.testing.assert_array_equal(backend.publication.transforms.numpy(),before)
        empty = binding.snapshot(paths=[])
        self.assertEqual(binding.last_observation['output_bytes'],0)
        self.assertEqual(empty.positions.shape,(0,3))
        with self.assertRaises(ValueError):binding.snapshot(paths=['/missing'])
        np.testing.assert_array_equal(backend.publication.transforms.numpy(),before)

    def test_optional_source_observation_retains_cpu_materialization_without_new_readback(self):
        backend = PublishedCpuBackend()
        before = backend.publication.transforms.numpy().copy()
        binding = binding_type()(SceneDataProvider(backend), [scene_object(P0), scene_object(P1)])
        self.assertFalse(getattr(binding, 'capture_observation_source', True))
        binding.snapshot()
        self.assertIsNone(binding.last_observation_source)
        binding.capture_observation_source = True
        frame = binding.snapshot()
        source = binding.last_observation_source
        self.assertIsNotNone(source)
        np.testing.assert_array_equal(source, before)
        frame.positions.fill(77)
        np.testing.assert_array_equal(source, before)
        np.testing.assert_array_equal(backend.publication.transforms.numpy(), before)
        binding.capture_observation_source = False
        binding.snapshot()
        self.assertIsNone(binding.last_observation_source)
        binding.capture_observation_source = True
        binding.snapshot()
        with self.assertRaises(ValueError):
            binding.snapshot(paths=['/missing'])
        self.assertIsNone(binding.last_observation_source)

    @unittest.skipUnless(os.name=='nt','Windows existing native module')
    def test_closed_native_observation_schema_without_starting_host(self):
        from isaaclab_o3de.native import load_native
        native=load_native()
        self.assertFalse(native.is_open())
        self.assertTrue(callable(getattr(native, 'runtime_metadata', None)))
        with self.assertRaises(RuntimeError):native.runtime_metadata()
        tick=native.last_tick_receipt()
        for key in ['message_pump_ns','entity_update_ns','engine_tick_ns']:
            self.assertEqual(tick[key],0)
        with self.assertRaises(RuntimeError):native.tick()
        self.assertFalse(native.is_open())

if __name__=='__main__':unittest.main(verbosity=2)
