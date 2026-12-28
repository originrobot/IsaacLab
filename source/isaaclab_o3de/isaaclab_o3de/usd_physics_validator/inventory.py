# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read-only physics inventory of a composed USD stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pxr import UsdPhysics

from isaaclab_o3de.usd_physics_validator._stage import (
    attr_record,
    collect_composition,
    collect_shadowed_opinions,
    is_extension_attr,
    iter_prims,
    open_stage_readonly,
    relationship_targets,
    stage_metadata,
    to_jsonable,
)

_JOINT_TYPES = {
    "PhysicsJoint",
    "PhysicsRevoluteJoint",
    "PhysicsPrismaticJoint",
    "PhysicsFixedJoint",
    "PhysicsDistanceJoint",
    "PhysicsSphericalJoint",
}

_MASS_ATTRS = (
    "physics:mass",
    "physics:density",
    "physics:centerOfMass",
    "physics:diagonalInertia",
    "physics:principalAxes",
)

_DRIVE_ATTRS = (
    "physics:type",
    "physics:maxForce",
    "physics:targetPosition",
    "physics:targetVelocity",
    "physics:stiffness",
    "physics:damping",
)


def _drive_instances(prim) -> list[dict[str, Any]]:
    drives: list[dict[str, Any]] = []
    for schema in prim.GetAppliedSchemas():
        token = str(schema)
        if not token.startswith("PhysicsDriveAPI:"):
            continue
        name = token.split(":", 1)[1]
        drive = UsdPhysics.DriveAPI.Get(prim, name)
        record: dict[str, Any] = {"name": name, "schema": token}
        for attr_name in _DRIVE_ATTRS:
            attr = prim.GetAttribute(f"drive:{name}:{attr_name}")
            key = attr_name.split(":")[-1]
            record[key] = to_jsonable(attr.Get()) if attr and attr.HasValue() else None
            record[f"{key}_authored"] = bool(attr and attr.HasAuthoredValue())
        if drive:
            record["applied"] = True
        drives.append(record)
    return drives


def inventory_usd(path: str | Path) -> dict[str, Any]:
    """Inventory composed physics on a USD asset.

    Args:
        path: USD file to open read-only.

    Returns:
        Structured inventory report.
    """
    stage = open_stage_readonly(path)
    rigid_bodies: list[dict[str, Any]] = []
    masses: list[dict[str, Any]] = []
    colliders: list[dict[str, Any]] = []
    joints: list[dict[str, Any]] = []
    articulation_roots: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    collision_groups: list[dict[str, Any]] = []
    physics_scenes: list[dict[str, Any]] = []
    extension_attributes: list[dict[str, Any]] = []
    shadowed_opinions: list[dict[str, Any]] = []

    for prim in iter_prims(stage):
        prim_path = str(prim.GetPath())
        shadowed_opinions.extend(collect_shadowed_opinions(prim))

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_api = UsdPhysics.RigidBodyAPI(prim)
            rigid_bodies.append(
                {
                    "path": prim_path,
                    "type": prim.GetTypeName(),
                    "instance_proxy": bool(prim.IsInstanceProxy()),
                    "rigidBodyEnabled": to_jsonable(rigid_api.GetRigidBodyEnabledAttr().Get()),
                    "kinematicEnabled": to_jsonable(rigid_api.GetKinematicEnabledAttr().Get()),
                }
            )

        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_item: dict[str, Any] = {"path": prim_path}
            for attr_name in _MASS_ATTRS:
                attr = prim.GetAttribute(attr_name)
                key = attr_name.split(":")[-1]
                mass_item[key] = to_jsonable(attr.Get()) if attr and attr.HasValue() else None
                mass_item[f"{key}_authored"] = bool(attr and attr.HasAuthoredValue())
            masses.append(mass_item)

        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            collision_api = UsdPhysics.CollisionAPI(prim) if prim.HasAPI(UsdPhysics.CollisionAPI) else None
            approximation = None
            approximation_authored = False
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx_attr = prim.GetAttribute("physics:approximation")
                if approx_attr:
                    approximation = to_jsonable(approx_attr.Get()) if approx_attr.HasValue() else None
                    approximation_authored = bool(approx_attr.HasAuthoredValue())
            colliders.append(
                {
                    "path": prim_path,
                    "type": prim.GetTypeName(),
                    "collisionEnabled": (
                        to_jsonable(collision_api.GetCollisionEnabledAttr().Get()) if collision_api else None
                    ),
                    "mesh_collision": bool(prim.HasAPI(UsdPhysics.MeshCollisionAPI)),
                    "approximation": approximation,
                    "approximation_authored": approximation_authored,
                }
            )

        type_name = prim.GetTypeName()
        if type_name in _JOINT_TYPES or prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            joints.append(
                {
                    "path": prim_path,
                    "type": type_name,
                    "body0": relationship_targets(prim, "physics:body0"),
                    "body1": relationship_targets(prim, "physics:body1"),
                    "axis": to_jsonable(prim.GetAttribute("physics:axis").Get())
                    if prim.GetAttribute("physics:axis")
                    else None,
                    "lowerLimit": to_jsonable(prim.GetAttribute("physics:lowerLimit").Get())
                    if prim.GetAttribute("physics:lowerLimit")
                    else None,
                    "upperLimit": to_jsonable(prim.GetAttribute("physics:upperLimit").Get())
                    if prim.GetAttribute("physics:upperLimit")
                    else None,
                    "jointEnabled": to_jsonable(joint.GetJointEnabledAttr().Get()) if joint else None,
                    "drives": _drive_instances(prim),
                }
            )

        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append({"path": prim_path, "type": type_name})

        if prim.HasAPI(UsdPhysics.MaterialAPI):
            material_api = UsdPhysics.MaterialAPI(prim)
            materials.append(
                {
                    "path": prim_path,
                    "dynamicFriction": to_jsonable(material_api.GetDynamicFrictionAttr().Get()),
                    "staticFriction": to_jsonable(material_api.GetStaticFrictionAttr().Get()),
                    "restitution": to_jsonable(material_api.GetRestitutionAttr().Get()),
                    "density": to_jsonable(material_api.GetDensityAttr().Get()),
                }
            )

        if type_name == "PhysicsCollisionGroup" or prim.IsA(UsdPhysics.CollisionGroup):
            collision_groups.append(
                {
                    "path": prim_path,
                    "filteredGroups": relationship_targets(prim, "physics:filteredGroups"),
                    "filteredPairs": relationship_targets(prim, "physics:filteredPairs"),
                }
            )
        elif prim.GetRelationship("physics:filteredPairs"):
            targets = relationship_targets(prim, "physics:filteredPairs")
            if targets:
                collision_groups.append(
                    {
                        "path": prim_path,
                        "filteredGroups": relationship_targets(prim, "physics:filteredGroups"),
                        "filteredPairs": targets,
                    }
                )

        if type_name == "PhysicsScene" or prim.IsA(UsdPhysics.Scene):
            scene = UsdPhysics.Scene(prim)
            physics_scenes.append(
                {
                    "path": prim_path,
                    "gravityDirection": to_jsonable(scene.GetGravityDirectionAttr().Get()),
                    "gravityMagnitude": to_jsonable(scene.GetGravityMagnitudeAttr().Get()),
                }
            )

        for attr in prim.GetAttributes():
            name = attr.GetName()
            if is_extension_attr(name):
                record = attr_record(attr)
                record["path"] = prim_path
                extension_attributes.append(record)

    return {
        "ok": True,
        "command": "inventory",
        "path": str(Path(path)),
        "stage": stage_metadata(stage),
        "rigid_bodies": rigid_bodies,
        "masses": masses,
        "colliders": colliders,
        "joints": joints,
        "articulation_roots": articulation_roots,
        "materials": materials,
        "collision_groups": collision_groups,
        "physics_scenes": physics_scenes,
        "extension_attributes": extension_attributes,
        "shadowed_opinions": shadowed_opinions,
        "composition": collect_composition(stage),
        "readonly": True,
    }
