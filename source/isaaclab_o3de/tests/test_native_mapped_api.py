# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Windows opt-in tests of the real extension without starting a Host or window."""

import json
import os
import unittest

import pytest

pytestmark = pytest.mark.kitless


@unittest.skipUnless(
    os.name == "nt" and os.environ.get("ISAACLAB_TEST_NATIVE_API") == "1",
    "existing Windows native output required",
)
class NativeMappedApiTests(unittest.TestCase):
    def test_descriptor_validation_precedes_host_mutation(self):
        from isaaclab_o3de.native import load_native

        native = load_native()
        self.assertFalse(native.is_open())
        descriptors = (
            "not json", "{}", '{"objects":[]}', '{"objects":[],"port":7432}',
            json.dumps({"objects": [{"id": 1, "path": "/a", "visuals": [{"product": "../x.azmodel"}]}]}),
        )
        for descriptor in descriptors:
            with self.subTest(descriptor=descriptor), self.assertRaisesRegex(ValueError, "descriptor"):
                native.load_mapped_scene(descriptor)
            self.assertFalse(native.is_open())

    def test_source_owner_uses_context_effective_activation_before_visual_parenting(self):
        """Static guard for this checkout's hierarchy-active contract; live acceptance is separate."""
        from isaaclab_o3de.native import DEFAULT_ENGINE

        source = (DEFAULT_ENGINE / "Gems/IsaacLabBridge/Code/Source/Host/NativeHost.cpp").read_text()
        owner_creation = source.split("bool NativeHost::LoadScene(", 1)[1].split("\n    }\n", 1)[0]
        self.assertIn("GameEntityContextRequestBus::Events::ActivateGameEntity", owner_creation)
        self.assertIn("IsEffectivelyActive()", owner_creation)
        self.assertNotIn("entity->Activate()", owner_creation)

    def test_mapped_readback_requires_an_open_bound_generation(self):
        from isaaclab_o3de.native import load_native

        native = load_native()
        self.assertFalse(native.is_open())
        with self.assertRaisesRegex(RuntimeError, "not open"):
            native.get_mapped_scene()


if __name__ == "__main__":
    unittest.main(verbosity=2)
