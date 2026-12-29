# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless regression tests for the read-only USD physics validator."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch  # noqa: F401  Windows: torch before pxr

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

_DEG_TO_RAD = math.pi / 180.0
_MODULE = "isaaclab_o3de.usd_physics_validator"


def _write_usda(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _file_fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_mtime_ns


def _robot_usda(
    *,
    up_axis: str = "Z",
    meters_per_unit: float = 1.0,
    kilograms_per_unit: float = 1.0,
    include_extensions: bool = True,
    include_distance_joint: bool = False,
    approximation: str | None = None,
    mass: float = 1.0,
    density: float | None = None,
    diagonal_inertia: str | None = None,
) -> str:
    extension_block = ""
    if include_extensions:
        extension_block = """
        custom float physxJoint:maxJointVelocity = 10
        custom float mjc:armature = 0.01
        custom float newton:armature = 0.02
"""
    distance_block = ""
    if include_distance_joint:
        distance_block = """
    def PhysicsDistanceJoint "Distance"
    {
        rel physics:body0 = </Robot/Base>
        rel physics:body1 = </Robot/Link>
        float physics:minDistance = 0.05
        float physics:maxDistance = 0.4
    }
"""
    mesh_block = ""
    if approximation is not None:
        mesh_block = f"""
    def Mesh "Hull" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {{
        uniform token physics:approximation = "{approximation}"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)]
    }}
"""
    density_line = f"        float physics:density = {density}\n" if density is not None else ""
    inertia_line = f"        float3 physics:diagonalInertia = {diagonal_inertia}\n" if diagonal_inertia else ""
    return f"""#usda 1.0
(
    defaultPrim = "Robot"
    metersPerUnit = {meters_per_unit}
    kilogramsPerUnit = {kilograms_per_unit}
    upAxis = "{up_axis}"
)

def Xform "Robot" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{{
    def Cube "Base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    )
    {{
        float physics:mass = {mass}
{density_line}{inertia_line}        double size = 0.2
    }}

    def Cube "Link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
    )
    {{
        float physics:mass = 0.5
        double size = 0.1
        double3 xformOp:translate = (0, 0, 0.2)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}

    def PhysicsRevoluteJoint "Hinge" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {{
        rel physics:body0 = </Robot/Base>
        rel physics:body1 = </Robot/Link>
        uniform token physics:axis = "Z"
        float physics:lowerLimit = -90
        float physics:upperLimit = 90
        float drive:angular:physics:stiffness = {_DEG_TO_RAD * 100.0}
        float drive:angular:physics:damping = {_DEG_TO_RAD * 10.0}
        float drive:angular:physics:targetPosition = 90
{extension_block}    }}

    def PhysicsPrismaticJoint "Slider" (
        prepend apiSchemas = ["PhysicsDriveAPI:linear"]
    )
    {{
        rel physics:body0 = </Robot/Base>
        rel physics:body1 = </Robot/Link>
        uniform token physics:axis = "X"
        float physics:lowerLimit = 0
        float physics:upperLimit = 0.2
        float drive:linear:physics:stiffness = 50
        float drive:linear:physics:damping = 5
    }}
{distance_block}{mesh_block}}}
"""


def _instanceable_usda() -> str:
    return """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)

def Xform "Proto"
{
    def Cube "Body" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.25
        double size = 0.2
    }
}

def Xform "World"
{
    def Xform "Inst" (
        instanceable = true
        prepend references = </Proto>
    )
    {
    }
}
"""


def _run_cli(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", _MODULE, *args],
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_inventory_reports_standard_bodies_joints_and_angular_drive(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import inventory_usd

    usd_path = _write_usda(tmp_path / "robot.usda", _robot_usda())
    report = inventory_usd(usd_path)

    assert report["stage"]["upAxis"] == "Z"
    assert report["stage"]["metersPerUnit"] == pytest.approx(1.0)
    assert report["stage"]["kilogramsPerUnit"] == pytest.approx(1.0)
    assert report["stage"]["defaultPrim"] == "Robot"

    body_paths = {item["path"] for item in report["rigid_bodies"]}
    assert "/Robot/Base" in body_paths
    assert "/Robot/Link" in body_paths

    masses = {item["path"]: item["mass"] for item in report["masses"]}
    assert masses["/Robot/Base"] == pytest.approx(1.0)

    joint_types = {item["path"]: item["type"] for item in report["joints"]}
    assert joint_types["/Robot/Hinge"] == "PhysicsRevoluteJoint"
    assert joint_types["/Robot/Slider"] == "PhysicsPrismaticJoint"

    hinge = next(item for item in report["joints"] if item["path"] == "/Robot/Hinge")
    drive_names = {drive["name"] for drive in hinge["drives"]}
    assert "angular" in drive_names
    angular = next(drive for drive in hinge["drives"] if drive["name"] == "angular")
    assert angular["stiffness"] == pytest.approx(_DEG_TO_RAD * 100.0)

    assert any(item["path"] == "/Robot" for item in report["articulation_roots"])
    assert report["composition"]["has_instanceable"] is False


def test_inventory_lists_extension_attributes_and_authored_flag(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import inventory_usd

    usd_path = _write_usda(tmp_path / "robot.usda", _robot_usda())
    report = inventory_usd(usd_path)
    names = {(item["path"], item["name"]) for item in report["extension_attributes"]}
    assert ("/Robot/Hinge", "physxJoint:maxJointVelocity") in names
    assert ("/Robot/Hinge", "mjc:armature") in names
    assert ("/Robot/Hinge", "newton:armature") in names
    authored = next(item for item in report["extension_attributes"] if item["name"] == "physxJoint:maxJointVelocity")
    assert authored["authored"] is True
    assert authored["value"] == pytest.approx(10.0)


def test_inventory_traverses_instance_proxy_rigid_bodies(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import inventory_usd

    usd_path = _write_usda(tmp_path / "inst.usda", _instanceable_usda())
    report = inventory_usd(usd_path)
    body_paths = {item["path"] for item in report["rigid_bodies"]}
    assert "/Proto/Body" in body_paths
    assert "/World/Inst/Body" in body_paths
    assert report["composition"]["has_instanceable"] is True
    assert report["composition"]["has_references"] is True


def test_diff_detects_deleted_extension_attribute_as_fidelity_failure(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import diff_usd

    before = _write_usda(tmp_path / "before.usda", _robot_usda(include_extensions=True))
    after = _write_usda(tmp_path / "after.usda", _robot_usda(include_extensions=False))
    report = diff_usd(before, after)

    assert report["fidelity"]["ok"] is False
    lost_names = {item["name"] for item in report["fidelity"]["lost"]}
    assert "physxJoint:maxJointVelocity" in lost_names
    assert "mjc:armature" in lost_names
    assert "newton:armature" in lost_names
    assert report["exit_code"] != 0


def test_inventory_reports_shadowed_mass_opinion(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import inventory_usd

    _write_usda(
        tmp_path / "weak.usda",
        """#usda 1.0

def Cube "Body" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    float physics:mass = 1
}
""",
    )
    _write_usda(
        tmp_path / "strong.usda",
        """#usda 1.0

over "Body"
{
    float physics:mass = 2
}
""",
    )
    root = _write_usda(
        tmp_path / "root.usda",
        """#usda 1.0
(
    defaultPrim = "Body"
    subLayers = [
        @strong.usda@,
        @weak.usda@
    ]
)
""",
    )
    report = inventory_usd(root)
    masses = {item["path"]: item["mass"] for item in report["masses"]}
    assert masses["/Body"] == pytest.approx(2.0)
    shadowed = [
        item for item in report["shadowed_opinions"] if item["path"] == "/Body" and item["name"] == "physics:mass"
    ]
    assert shadowed
    assert any(item["value"] == pytest.approx(1.0) for item in shadowed)


def test_diff_identical_assets_preserves_extension_fidelity(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import diff_usd

    before = _write_usda(tmp_path / "before.usda", _robot_usda())
    after = _write_usda(tmp_path / "after.usda", _robot_usda())
    report = diff_usd(before, after)
    assert report["fidelity"]["ok"] is True
    assert report["fidelity"]["lost"] == []
    assert report["fidelity"]["changed"] == []
    assert report["exit_code"] == 0


def test_check_warns_on_non_certified_stage_units(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import check_usd

    usd_path = _write_usda(
        tmp_path / "yup.usda",
        _robot_usda(up_axis="Y", meters_per_unit=0.01, kilograms_per_unit=0.001),
    )
    report = check_usd(usd_path)
    codes = {item["code"] for item in report["findings"]}
    assert "UNIT_UP_AXIS" in codes
    assert "UNIT_METERS_PER_UNIT" in codes
    assert "UNIT_KILOGRAMS_PER_UNIT" in codes
    assert report["training_effect"] == "unknown"


def test_check_flags_mjwarp_limits_and_never_marks_f3(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import check_usd

    usd_path = _write_usda(
        tmp_path / "limits.usda",
        _robot_usda(include_distance_joint=True, approximation="sdf"),
    )
    report = check_usd(usd_path)
    codes = {item["code"] for item in report["findings"]}
    assert "MJWARP_DISTANCE_JOINT" in codes
    assert "MJWARP_MAX_JOINT_VELOCITY" in codes
    assert "APPROXIMATION_UNSUPPORTED" in codes
    assert "USD_GRAVITY_CFG_AUTHORITY" in codes
    assert report["training_effect"] == "unknown"
    grades = {item["grade"] for item in report["field_grades"]}
    assert "F3" not in grades
    assert grades <= {"F0", "F1", "F2"}


def test_check_reports_angular_drive_rad_deg_conversion(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import check_usd

    usd_path = _write_usda(tmp_path / "robot.usda", _robot_usda())
    report = check_usd(usd_path)
    conversions = report["angular_drive_conversions"]
    hinge = next(item for item in conversions if item["path"] == "/Robot/Hinge")
    assert hinge["usd_unit"] == "degree"
    assert hinge["stiffness_usd_per_degree"] == pytest.approx(_DEG_TO_RAD * 100.0)
    assert hinge["stiffness_si_per_radian"] == pytest.approx(100.0, rel=1e-5)
    assert hinge["damping_si_per_radian"] == pytest.approx(10.0, rel=1e-5)
    assert hinge["revolute_vs_d6_scaling_note"]


def test_check_flags_invalid_mass_properties(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import check_usd

    usd_path = _write_usda(
        tmp_path / "bad_mass.usda",
        _robot_usda(mass=-1.0, density=2.0, diagonal_inertia="(0, 0.1, -0.2)"),
    )
    report = check_usd(usd_path)
    codes = {item["code"] for item in report["findings"]}
    assert "MASS_NEGATIVE" in codes
    assert "MASS_DENSITY_COUPLED" in codes
    assert "INERTIA_NON_POSITIVE" in codes


def test_newton_check_imports_simple_robot_readonly(tmp_path: Path):
    from isaaclab_o3de.usd_physics_validator import newton_check_usd

    usd_path = _write_usda(tmp_path / "robot.usda", _robot_usda())
    before = _file_fingerprint(usd_path)
    report = newton_check_usd(usd_path)
    after = _file_fingerprint(usd_path)

    assert after == before
    assert report["ok"] is True
    assert report["body_count"] >= 2
    assert report["joint_count"] >= 1
    assert report["shape_count"] >= 2
    assert "error" not in report or report["error"] in (None, "")


def test_cli_inventory_emits_utf8_json_and_all_subcommands_are_readonly(tmp_path: Path):
    usd_path = _write_usda(tmp_path / "robot.usda", _robot_usda())
    before_copy = _write_usda(tmp_path / "before.usda", _robot_usda())
    fingerprints = {path: _file_fingerprint(path) for path in (usd_path, before_copy)}

    inventory = _run_cli("inventory", str(usd_path))
    assert inventory.returncode == 0, inventory.stderr
    payload = json.loads(inventory.stdout)
    assert payload["stage"]["defaultPrim"] == "Robot"
    assert inventory.stdout.encode("utf-8")

    diff = _run_cli("diff", str(before_copy), str(usd_path))
    assert diff.returncode == 0, diff.stderr

    check = _run_cli("check", str(usd_path))
    assert check.returncode == 0, check.stderr

    newton = _run_cli("newton-check", str(usd_path))
    assert newton.returncode == 0, newton.stderr

    all_cmd = _run_cli("all", str(usd_path), "--before", str(before_copy))
    assert all_cmd.returncode == 0, all_cmd.stderr
    combined = json.loads(all_cmd.stdout)
    assert set(combined) >= {"inventory", "check", "newton_check", "diff"}

    for path, fingerprint in fingerprints.items():
        assert _file_fingerprint(path) == fingerprint


def test_cli_missing_file_returns_nonzero(tmp_path: Path):
    missing = tmp_path / "missing.usda"
    result = _run_cli("inventory", str(missing))
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert "error" in payload
