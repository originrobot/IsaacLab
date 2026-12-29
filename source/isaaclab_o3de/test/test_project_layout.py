# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Model products and textures of a kit export copied into an O3DE project the way the kit README says.

README: the whole export folder (``meshes\\``, ``textures\\``) goes to
``<project>\\Assets\\UsdRouteB\\<export folder>\\``. The AssetProcessor then builds
``assets/usdrouteb/<export folder>/meshes/<hash>.glb.azmodel``; a mapping that drops ``meshes/``
loads with every model "not found in the asset catalog" (O3DE logs it, Isaac Lab saw nothing).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from isaaclab_o3de.scene_import import kit_manifest, project_files, robot_mapping
from isaaclab_o3de.visualizers import o3de_visualizer
from isaaclab_o3de.visualizers.o3de_visualizer_cfg import (
    O3DE_PROJECT_CHECK_ENV_VAR,
    O3DE_PROJECT_PATH_ENV_VAR,
    O3DEBackendCfg,
)

from isaaclab.visualizers import VisualizerCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

class _FakeSim:
    """Minimal SimulationContext stand-in for initialize(sim, *, cameras=)."""

    def __init__(self, provider: object) -> None:
        self._provider = provider

    def get_scene_data_provider(self) -> object:
        return self._provider


def _cfg(**kwargs) -> VisualizerCfg:
    return VisualizerCfg(backend=O3DEBackendCfg(**kwargs))



KIT24_DIR = Path(__file__).parent / "data" / "kit_v2.4"
EXPORTS = {"reach_franka": "--scene", "table": "--static"}
"""Kit v2.4 Windows exports (export folder name -> how the CLI takes them); both have meshes and textures."""


def _export(tmp_path: Path, name: str) -> Path:
    """Recreate the export folder ``name`` (manifest, meshes/, textures/) from its committed manifest."""
    manifest = json.loads((KIT24_DIR / f"{name}.json").read_text(encoding="utf-8"))
    folder = tmp_path / "export" / name
    for file in [entry["file"] for entry in manifest["mesh_assets"]] + [
        entry["file"] for entry in manifest["textures"]
    ]:
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        (folder / file).write_bytes(file.encode())
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _readme_project(tmp_path: Path) -> Path:
    """An O3DE project with each export folder copied whole to Assets/UsdRouteB/<export folder> (README)."""
    project = tmp_path / "Project"
    for name in EXPORTS:
        shutil.copytree(_export(tmp_path, name), project / "Assets" / "UsdRouteB" / name)
    return project


def _flat_project(tmp_path: Path) -> Path:
    """The round 4 layout: the glbs flattened into Assets/UsdRouteB/<export folder>, textures/ beside them."""
    project = tmp_path / "Project"
    for name in EXPORTS:
        export = _export(tmp_path, name)
        target = project / "Assets" / "UsdRouteB" / name
        target.mkdir(parents=True)
        for glb in (export / "meshes").iterdir():
            shutil.copy(glb, target / glb.name)
        shutil.copytree(export / "textures", target / "textures")
    return project


def _argv(tmp_path: Path, output: Path, *extra: str, product_root: str = "") -> list[str]:
    argv = ["--scene-id", "reach", "--output", str(output)]
    for name, flag in EXPORTS.items():
        manifest = tmp_path / "export" / name / "manifest.json"
        value = f"{manifest}@{product_root}{name}" if product_root else str(manifest)
        argv += [flag, value if flag == "--scene" else f"{name}={value}"]
    return [*argv, *extra]


def _texture_values(materials: dict) -> list[str]:
    values = []
    for material in materials.values():
        for value in material.values() if isinstance(material, dict) else ():
            if isinstance(value, str) and "/textures/" in value:
                values.append(value)
    return values


def test_readme_layout_resolves_every_model_product_and_texture(tmp_path):
    project = _readme_project(tmp_path)
    output = tmp_path / "reach.json"
    assert kit_manifest.main(_argv(tmp_path, output, "--project", str(project))) == 0
    document = json.loads(output.read_text(encoding="utf-8"))
    products = [asset["o3de_product"] for asset in document["mesh_assets"]]
    assert sorted(PurePosixPath(p).parts[:4] for p in products) == [
        ("assets", "usdrouteb", "reach_franka", "meshes"),
        ("assets", "usdrouteb", "reach_franka", "meshes"),
        ("assets", "usdrouteb", "table", "meshes"),
    ]
    for product in products:
        # The glb source sits where the product says, before the AssetProcessor runs.
        source = project_files.find_in_project(project, product.removesuffix(".azmodel"))
        assert source is not None and source.parent.name == "meshes"
    textures = _texture_values(document["materials"])
    assert textures
    for value in textures:
        found = project_files.find_in_project(project, value)
        assert found is not None and found.parent.name == "textures", value


def test_built_products_in_the_cache_count_as_present(tmp_path):
    project = tmp_path / "Project"
    (project / "Assets").mkdir(parents=True)
    product = "assets/usdrouteb/table/meshes/1746ee45b46cd369.glb.azmodel"
    built = project.joinpath("Cache", "pc", *product.split("/"))
    built.parent.mkdir(parents=True)
    built.write_bytes(b"model")
    assert project_files.missing_project_files(project, [("table", product)]) == []


def test_cli_refuses_the_flat_layout_and_names_where_the_glb_is(tmp_path):
    project = _flat_project(tmp_path)
    output = tmp_path / "reach.json"
    with pytest.raises(robot_mapping.SceneError) as raised:
        kit_manifest.main(_argv(tmp_path, output, "--project", str(project)))
    message = str(raised.value)
    assert message.startswith("3 path(s) of the scene mapping are not in the O3DE project")
    assert (
        "table mesh table_instanceable/1746ee45b46cd369: assets/usdrouteb/table/meshes/1746ee45b46cd369.glb.azmodel"
        in (message)
    )
    assert "(a file of that name is at Assets/UsdRouteB/table/1746ee45b46cd369.glb)" in message
    assert not output.exists()


def test_cli_refuses_a_product_root_below_the_export_folder(tmp_path):
    # Round 5's workaround for the old derivation (product root <folder>/meshes) now misses both.
    project = _readme_project(tmp_path)
    manifest = tmp_path / "export" / "table" / "manifest.json"
    argv = ["--scene-id", "t", "--output", str(tmp_path / "t.json"), "--project", str(project)]
    with pytest.raises(robot_mapping.SceneError) as raised:
        kit_manifest.main([*argv, "--static", f"table={manifest}@assets/usdrouteb/table/meshes"])
    message = str(raised.value)
    assert message.startswith("9 path(s) of the scene mapping are not in the O3DE project")
    assert "assets/usdrouteb/table/meshes/meshes/1746ee45b46cd369.glb.azmodel" in message
    assert "table texture: assets/usdrouteb/table/meshes/textures/" in message


def test_cli_without_a_project_warns_that_nothing_was_checked(tmp_path, caplog):
    _export(tmp_path, "table")
    _export(tmp_path, "reach_franka")
    with caplog.at_level(logging.WARNING, logger=kit_manifest.__name__):
        assert kit_manifest.main(_argv(tmp_path, tmp_path / "reach.json")) == 0
    assert "No --project given" in caplog.text


def test_cli_refuses_a_project_folder_that_does_not_exist(tmp_path):
    _export(tmp_path, "table")
    _export(tmp_path, "reach_franka")
    with pytest.raises(robot_mapping.SceneError, match="does not exist"):
        kit_manifest.main(_argv(tmp_path, tmp_path / "reach.json", "--project", str(tmp_path / "nowhere")))


@pytest.mark.parametrize("file", ["../meshes/a.glb", "/meshes/a.glb", "C:/meshes/a.glb", "meshes\\a.glb", ""])
def test_derive_o3de_product_refuses_paths_outside_the_export_folder(file):
    with pytest.raises(robot_mapping.SceneError, match="not a relative POSIX path inside the export folder"):
        kit_manifest.derive_o3de_product("assets/usdrouteb/table", file)


def _mapping(tmp_path: Path) -> robot_mapping.RobotMapping:
    output = tmp_path / "reach.json"
    assert kit_manifest.main(_argv(tmp_path, output)) == 0
    return robot_mapping.load(output)


def test_visualizer_check_refuses_missing_model_products(tmp_path):
    project = _flat_project(tmp_path)
    mapping = _mapping(tmp_path)
    with pytest.raises(ValueError, match=r"3 path\(s\) of the scene mapping are not in the O3DE project"):
        o3de_visualizer.check_project_products(mapping, project)
    o3de_visualizer.check_project_products(mapping, None)  # no project configured: nothing to check


def test_visualizer_check_accepts_the_readme_layout(tmp_path):
    project = _readme_project(tmp_path)
    o3de_visualizer.check_project_products(_mapping(tmp_path), project)


def test_project_path_env_var_sets_the_cfg(monkeypatch, tmp_path):
    assert O3DEBackendCfg().o3de_project_path is None
    monkeypatch.setenv(O3DE_PROJECT_PATH_ENV_VAR, str(tmp_path))
    assert O3DEBackendCfg().o3de_project_path == str(tmp_path)


def test_initialize_checks_the_products_before_connecting(monkeypatch, tmp_path):
    project = _flat_project(tmp_path)
    mapping = _mapping(tmp_path)
    monkeypatch.setattr(o3de_visualizer, "resolve_mapping_for_scene", lambda *args: (mapping, {}, "reach"))
    monkeypatch.setattr(o3de_visualizer, "_live_stage", lambda: None)
    monkeypatch.setattr(o3de_visualizer, "O3DEBridgeClient", lambda *args: pytest.fail("connected before the check"))
    visualizer = o3de_visualizer.O3DEVisualizer(_cfg(o3de_project_path=str(project)))
    with pytest.raises(ValueError, match="not in the O3DE project"):
        visualizer.initialize(
            _FakeSim(SimpleNamespace(num_envs=1, backend=SimpleNamespace(transform_paths=()))),
            cameras=[],
        )


# --- Default-on project check (verifier round 6): find the project when none is configured. ---


def _project_folder(parent: Path, name: str = "IsaacLabO3DEProject") -> Path:
    """An empty O3DE project folder (``project.json``) with a GameLauncher executable in its build tree."""
    project = parent / name
    (project / "build" / "windows" / "bin" / "profile").mkdir(parents=True)
    (project / "project.json").write_text('{"project_name": "IsaacLabO3DEProject"}', encoding="utf-8")
    launcher = project / "build" / "windows" / "bin" / "profile" / "IsaacLabO3DEProject.GameLauncher.exe"
    launcher.write_bytes(b"")
    return project


def _exported_mapping(tmp_path: Path) -> robot_mapping.RobotMapping:
    for name in EXPORTS:
        _export(tmp_path, name)
    return _mapping(tmp_path)


def _launcher(project: Path) -> Path:
    return project / "build" / "windows" / "bin" / "profile" / "IsaacLabO3DEProject.GameLauncher.exe"


def _initialize(cfg: VisualizerCfg, mapping: robot_mapping.RobotMapping, monkeypatch) -> None:
    monkeypatch.setattr(o3de_visualizer, "resolve_mapping_for_scene", lambda *args: (mapping, {}, "reach"))
    monkeypatch.setattr(o3de_visualizer, "_live_stage", lambda: None)
    monkeypatch.setattr(o3de_visualizer, "O3DEBridgeClient", lambda *args: pytest.fail("connected before the check"))
    o3de_visualizer.O3DEVisualizer(cfg).initialize(
        _FakeSim(SimpleNamespace(num_envs=1, backend=SimpleNamespace(transform_paths=()))),
        cameras=[],
    )


def test_locate_prefers_the_project_of_the_process_on_the_bridge_port(tmp_path):
    running = _project_folder(tmp_path / "a", "IsaacLabO3DEProject-ptc14")
    _project_folder(tmp_path / "search")
    _project_folder(tmp_path / "search", "IsaacLabO3DEProject-ptc17")
    location = project_files.locate_project(
        "127.0.0.1", 7432, search_dirs=[tmp_path / "search"], listener=lambda port: (4242, _launcher(running))
    )
    assert location.path == running
    assert "pid 4242" in location.how and "port 7432" in location.how


def test_locate_falls_back_to_the_only_project_next_to_the_checkout(tmp_path):
    only = _project_folder(tmp_path)
    (tmp_path / "IsaacLabO3DEProject-notes").mkdir()  # no project.json: not a project
    location = project_files.locate_project(
        "localhost", 7432, search_dirs=[tmp_path], listener=lambda port: (7, tmp_path / "python.exe")
    )
    assert location.path == only
    assert "only IsaacLabO3DEProject* project" in location.how


def test_locate_refuses_to_guess_between_several_projects(tmp_path):
    _project_folder(tmp_path)
    _project_folder(tmp_path, "IsaacLabO3DEProject-ptc14")
    with pytest.raises(project_files.ProjectLookupError, match="2 IsaacLabO3DEProject\\* projects") as error:
        project_files.locate_project("127.0.0.1", 7432, search_dirs=[tmp_path], listener=lambda port: None)
    assert "IsaacLabO3DEProject-ptc14" in str(error.value) and "no process listening on port 7432" in str(error.value)


def test_locate_reports_why_it_found_nothing(tmp_path):
    location = project_files.locate_project("127.0.0.1", 7432, search_dirs=[tmp_path], listener=lambda port: None)
    assert location.path is None
    assert "no process listening on port 7432" in location.how
    assert "no IsaacLabO3DEProject* folder with project.json" in location.how


def test_locate_does_not_look_up_processes_for_a_remote_host(tmp_path):
    only = _project_folder(tmp_path)
    location = project_files.locate_project(
        "10.0.0.5", 7432, search_dirs=[tmp_path], listener=lambda port: pytest.fail("looked up a local process")
    )
    assert location.path == only


LISTENING_PROCESS = project_files.listening_process
"""The real lookup (the autouse ``no_o3de_project_on_this_machine`` fixture stubs the module attribute)."""


def test_listening_process_finds_this_process_on_its_port():
    pytest.importorskip("psutil")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        found = LISTENING_PROCESS(server.getsockname()[1])
    if found is None:
        pytest.skip("this system does not let psutil list listening sockets")
    assert found[0] == os.getpid()
    assert found[1].resolve() == Path(sys.executable).resolve() or found[1].name.lower().startswith("python")


def test_default_search_dir_is_the_folder_holding_the_checkout(monkeypatch):
    monkeypatch.undo()  # the autouse fixture stubs it out
    checkout = Path(project_files.__file__).resolve().parents[4]
    assert (checkout / "source" / "isaaclab_o3de").is_dir()
    assert project_files.default_search_dirs() == [checkout.parent]


def test_project_check_is_on_by_default_and_env_var_turns_it_off(monkeypatch):
    assert O3DEBackendCfg().check_o3de_project is True
    for value in ("0", "off", "False", "no"):
        monkeypatch.setenv(O3DE_PROJECT_CHECK_ENV_VAR, value)
        assert O3DEBackendCfg().check_o3de_project is False
    monkeypatch.setenv(O3DE_PROJECT_CHECK_ENV_VAR, "1")
    assert _cfg(check_o3de_project=False).backend.check_o3de_project is True
    monkeypatch.setenv(O3DE_PROJECT_CHECK_ENV_VAR, "maybe")
    with pytest.raises(ValueError, match="ISAACLAB_O3DE_PROJECT_CHECK='maybe'"):
        O3DEBackendCfg()


def test_initialize_checks_the_project_it_finds_by_default(monkeypatch, tmp_path):
    project = _flat_project(tmp_path).rename(tmp_path / "IsaacLabO3DEProject")
    (project / "project.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(project_files, "default_search_dirs", lambda: [tmp_path])
    with pytest.raises(ValueError, match="not in the O3DE project") as error:
        _initialize(VisualizerCfg(backend=O3DEBackendCfg()), _mapping(tmp_path), monkeypatch)
    assert repr(str(project)) in str(error.value) and f"{O3DE_PROJECT_CHECK_ENV_VAR}=0" in str(error.value)
    assert "Project taken from the only IsaacLabO3DEProject* project in" in str(error.value)


def test_initialize_checks_the_running_launchers_project(monkeypatch, tmp_path):
    project = _flat_project(tmp_path)
    (project / "project.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(project_files, "listening_process", lambda port: (99, project / "bin" / "Game.exe"))
    with pytest.raises(ValueError, match="not in the O3DE project") as error:
        _initialize(VisualizerCfg(backend=O3DEBackendCfg()), _mapping(tmp_path), monkeypatch)
    assert "Project taken from the O3DE process listening on port 7432 (pid 99" in str(error.value)


def test_no_project_found_is_a_warning_not_a_silent_skip(tmp_path, caplog):
    mapping = _exported_mapping(tmp_path)
    with caplog.at_level(logging.WARNING, logger=o3de_visualizer.logger.name):
        location = o3de_visualizer.project_to_check(O3DEBackendCfg(), mapping)
    assert location is None
    assert "Model products NOT checked: no O3DE project found" in caplog.text
    assert O3DE_PROJECT_PATH_ENV_VAR in caplog.text and f"{O3DE_PROJECT_CHECK_ENV_VAR}=0" in caplog.text


def test_several_projects_without_a_running_launcher_is_an_error(monkeypatch, tmp_path):
    _project_folder(tmp_path)
    _project_folder(tmp_path, "IsaacLabO3DEProject-ptc14")
    monkeypatch.setattr(project_files, "default_search_dirs", lambda: [tmp_path])
    with pytest.raises(ValueError, match="Cannot tell which O3DE project") as error:
        _initialize(VisualizerCfg(backend=O3DEBackendCfg()), _exported_mapping(tmp_path), monkeypatch)
    assert O3DE_PROJECT_PATH_ENV_VAR in str(error.value) and f"{O3DE_PROJECT_CHECK_ENV_VAR}=0" in str(error.value)


def test_turning_the_check_off_skips_the_lookup(monkeypatch, tmp_path, caplog):
    mapping = _exported_mapping(tmp_path)
    monkeypatch.setattr(project_files, "locate_project", lambda *args, **kwargs: pytest.fail("looked for a project"))
    with caplog.at_level(logging.INFO, logger=o3de_visualizer.logger.name):
        assert o3de_visualizer.project_to_check(_cfg(check_o3de_project=False).backend, mapping) is None
    assert "Project check off" in caplog.text
    monkeypatch.setenv(O3DE_PROJECT_CHECK_ENV_VAR, "0")
    monkeypatch.setenv(O3DE_PROJECT_PATH_ENV_VAR, str(tmp_path / "nowhere"))
    assert o3de_visualizer.project_to_check(O3DEBackendCfg(), mapping) is None


def test_explicit_project_path_wins_over_the_lookup(monkeypatch, tmp_path):
    mapping = _exported_mapping(tmp_path)
    monkeypatch.setattr(project_files, "locate_project", lambda *args, **kwargs: pytest.fail("looked for a project"))
    monkeypatch.setenv(O3DE_PROJECT_PATH_ENV_VAR, str(tmp_path / "Mine"))
    location = o3de_visualizer.project_to_check(O3DEBackendCfg(), mapping)
    assert location.path == tmp_path / "Mine" and O3DE_PROJECT_PATH_ENV_VAR in location.how


def test_a_mapping_without_model_products_needs_no_project(monkeypatch, tmp_path):
    mapping = SimpleNamespace(mesh_assets=())
    monkeypatch.setattr(project_files, "locate_project", lambda *args, **kwargs: pytest.fail("looked for a project"))
    assert o3de_visualizer.project_to_check(O3DEBackendCfg(), mapping) is None
