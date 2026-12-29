"""Offline Release startup regressions: real loader + source contracts (no Host run)."""
import copy
import importlib.util
import json
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[3]
WORKSPACE = LAB.parent
LOADER = LAB / 'source/isaaclab_o3de/isaaclab_o3de/native/__init__.py'
ENGINE = WORKSPACE / 'o3de'
HOST_CPP = ENGINE / 'Gems/IsaacLabBridge/Code/Source/Host/NativeHost.cpp'
PROJECT = WORKSPACE / 'IsaacLabO3DEProject-ptc17'


def function_body(text, start):
    begin = text.index('{', start)
    depth = 1
    end = begin + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[begin:end]


class ReleaseStartup(unittest.TestCase):
    def loader(self):
        spec = importlib.util.spec_from_file_location('_release_loader_test', LOADER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_default_runtime_is_release(self):
        loader = self.loader()
        self.assertEqual(loader.profile_bin_dir(), PROJECT / 'build/windows/bin/release')

    def test_default_import_never_maintains_deps_or_searches_profile(self):
        loader = self.loader()
        registered = []
        fake = types.ModuleType('isaaclab_o3de_native')
        original_path = sys.path[:]
        try:
            with patch.object(loader, 'ensure_curated_deps', side_effect=AssertionError('dependency maintenance forbidden')) as maintenance, patch.object(loader.os, 'add_dll_directory', side_effect=lambda p: registered.append(Path(p)) or object(), create=True), patch.dict(sys.modules, {'isaaclab_o3de_native': fake}):
                self.assertIs(loader.load_native(), fake)
                self.assertIs(loader.load_native(), fake)
                maintenance.assert_not_called()
            self.assertIn(PROJECT / 'build/windows/bin/release', registered)
            self.assertIn(loader.HOST_OUTPUT, registered)
            self.assertNotIn(loader.curated_dep_dir(), registered)
            self.assertNotIn(PROJECT / 'build/windows/bin/profile', registered)
        finally:
            sys.path[:] = original_path

    def test_provider_filter_runs_after_base_merge_and_before_modules(self):
        text = HOST_CPP.read_text(encoding='utf-8')
        hook = re.search(r'void\s+MergeSettingsToRegistry\(AZ::SettingsRegistryInterface& registry\)\s+override', text)
        self.assertIsNotNone(hook, 'Host requires a pre-module registry merge override')
        body = function_body(text, hook.start())
        self.assertLess(body.index('GameApplication::MergeSettingsToRegistry(registry)'), body.index('registry.Remove("/O3DE/Gems/IsaacLabBridge")'))
        self.assertIn('registry.GetType("/O3DE/Gems/IsaacLabBridge")', body)
        self.assertIn('m_startupParameters.m_loadDynamicModules = false', body)
        self.assertIn('registry.Set("/Amazon/AzCore/Bootstrap/wait_for_connect", AZ::s64{0})', body)
        self.assertIn('registry.Set("/Amazon/AzCore/Bootstrap/connect_to_remote", AZ::s64{0})', body)
        self.assertIn('make_unique<HostGameApplication>', text)
        self.assertIn('IsaacLabBridge gem remained in the settings registry; refusing to start', text)
        core = (ENGINE / 'Code/Framework/AzCore/AzCore/Component/ComponentApplication.cpp').read_text()
        self.assertLess(core.index('MergeSettingsToRegistry(*m_settingsRegistry);'), core.index('CreateCommon();'))
        header = (ENGINE / 'Code/Framework/AzGameFramework/AzGameFramework/Application/GameApplication.h').read_text()
        self.assertIn('void MergeSettingsToRegistry(AZ::SettingsRegistryInterface& registry) override;', header)

    def test_actual_release_registry_reintroduces_provider_after_early_cli_remove(self):
        files = list((PROJECT / 'build/windows/bin/release/Registry').glob('*gamelauncher.setreg'))
        gems = next(json.loads(f.read_text(encoding='utf-8-sig'))['O3DE']['Gems'] for f in files if 'IsaacLabBridge' in json.loads(f.read_text(encoding='utf-8-sig')).get('O3DE', {}).get('Gems', {}))
        runtime = {}
        runtime.pop('IsaacLabBridge', None)  # constructor CLI happens too early
        runtime.update(copy.deepcopy(gems))  # target settings merged during Start
        self.assertEqual(runtime['IsaacLabBridge']['Targets']['IsaacLabBridge']['Modules'], ['IsaacLabBridge.dll'])
        runtime.pop('IsaacLabBridge', None)  # desired host-specific post-merge policy
        self.assertNotIn('IsaacLabBridge', runtime)
        core = (ENGINE / 'Code/Framework/AzCore/AzCore/Component/ComponentApplication.cpp').read_text()
        self.assertIn('return DevelopmentSettingsOverrides::ProjectOnly;', core)


if __name__ == '__main__':
    unittest.main(verbosity=2)
