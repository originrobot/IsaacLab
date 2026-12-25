# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve kitless Newton body paths to authored USD clone sources.

In kitless Newton+O3DE, UsdReplicateContext is not registered, so destination
env_1+ labels exist on the physics model without corresponding USD prims.
Visual local transforms must be read from the official clone-plan source.
Published destination paths remain the object identity for pose updates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from isaaclab.cloner import path as cloner_path


class SourceResolutionError(ValueError):
    """Published path cannot be bound to a unique authored USD source."""


@dataclass(frozen=True)
class SourceResolution:
    published_path: str
    source_path: str
    source_root: str
    env_id: int | None
    template: str


def _allowed_template_groups(plan, published_path: str) -> tuple[set[int], int | None]:
    """Shared group 0 plus the official world-prototype group assigned to this env id."""
    layout = plan.topology.world_prototype_layout
    num_worlds = len(layout)
    env_id = None
    if "{}" in plan.env_template:
        found = cloner_path.match(published_path, plan.env_template)
        if found is not None:
            if not found.instance.isdecimal():
                raise SourceResolutionError(f"published body is not in the clone plan: {published_path}")
            env_id = int(found.instance)
            if env_id < 0 or env_id >= num_worlds:
                raise SourceResolutionError(f"environment id {env_id} is outside the clone plan: {published_path}")
    allowed = {0}
    if env_id is not None:
        allowed.add(int(layout[env_id]) + 1)
    return allowed, env_id


def resolve_published_body_source(plan, published_path: str) -> SourceResolution:
    if plan is None:
        raise SourceResolutionError("clone plan is required to resolve published body paths")
    sources = cloner_path.get_asset_prototype_paths(plan)
    templates, starts = cloner_path.get_world_prototype_asset_templates(plan)
    allowed, env_id = _allowed_template_groups(plan, published_path)
    matches: list[tuple[int, str, str, str, int | None]] = []
    for group in sorted(allowed):
        start, end = int(starts[group]), int(starts[group + 1])
        for asset, template in zip(plan.topology.world_prototypes[start:end], templates[start:end], strict=True):
            source = sources[int(asset)]
            if source is None:
                continue
            if "{}" in template:
                found = cloner_path.match(published_path, template)
                if found is None or not found.instance.isdecimal():
                    continue
                matched_env = int(found.instance)
                if env_id is not None and matched_env != env_id:
                    continue
                source_path = (source.rstrip("/") + found.suffix) or "/"
                matches.append((template.count("/"), template, source, source_path, matched_env))
            elif cloner_path.relative_to(published_path, source) is not None:
                matches.append((template.count("/"), template, source, published_path, env_id))
    if not matches:
        raise SourceResolutionError(f"published body is not in the clone plan: {published_path}")
    depth = max(item[0] for item in matches)
    best = [item for item in matches if item[0] == depth]
    keys = {(item[3], item[4], item[2]) for item in best}
    if len(keys) != 1:
        raise SourceResolutionError(f"ambiguous clone source for {published_path}")
    _depth, template, source_root, source_path, resolved_env = best[0]
    return SourceResolution(published_path, source_path, source_root, resolved_env, template)


def decompose(m):
    m = [[float(x) for x in row] for row in m]
    if len(m) != 4 or any(len(row) != 4 for row in m) or not all(math.isfinite(x) for row in m for x in row):
        raise ValueError("finite4x4 required")
    if any(abs(m[i][3]) > 1e-7 for i in range(3)) or abs(m[3][3] - 1) > 1e-7:
        raise ValueError("affine required")
    scale = [math.sqrt(sum(m[i][j] ** 2 for j in range(3))) for i in range(3)]
    if min(scale) <= 1e-9:
        raise ValueError("positive nonzero scale required")
    rows = [[m[i][j] / scale[i] for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(i):
            if abs(sum(rows[i][k] * rows[j][k] for k in range(3))) > 1e-5:
                raise ValueError("shear unsupported")
    a, b, c = rows
    det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    if det < 0.99999:
        raise ValueError("reflection unsupported")
    r = [[rows[j][i] for j in range(3)] for i in range(3)]
    t = r[0][0] + r[1][1] + r[2][2]
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [(r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s]
    else:
        i = max(range(3), key=lambda k: r[k][k])
        j = (i + 1) % 3
        k = (i + 2) % 3
        s = 2 * math.sqrt(max(0.0, 1 + r[i][i] - r[j][j] - r[k][k]))
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (r[j][i] + r[i][j]) / s
        q[k] = (r[k][i] + r[i][k]) / s
        q[3] = (r[k][j] - r[j][k]) / s
    return dict(position=m[3][:3], quaternion=q, scale=scale)


def bind_published_bodies(plan, published_paths, stage, mapping):
    """Bind published paths using a dict stage for offline tests; not a USD import."""
    objects = []
    proof = []
    links = mapping["links"]
    for published in published_paths:
        resolved = resolve_published_body_source(plan, published)
        body = stage.get(resolved.source_path)
        if not body:
            raise SourceResolutionError(
                f"clone source USD prim missing for published body: {published} -> {resolved.source_path}"
            )
        leaf = published.rsplit("/", 1)[-1]
        if leaf not in links:
            raise SourceResolutionError(f"unmapped real task body: {published}")
        visuals = []
        evidence = []
        for spec in links[leaf]["visuals"]:
            usd_path = resolved.source_root + spec["prim_path"].removeprefix("/panda")
            visual = stage.get(usd_path)
            if not visual:
                raise SourceResolutionError(f"Franka visual not in clone source USD: {usd_path}")
            pose = decompose(visual["local"])
            item = dict(product=spec["product"], **pose)
            from isaaclab_o3de.scene_import.native_material_payload import (
                maybe_parse_mapping,
                unique_materials_for_identities,
            )

            parsed = maybe_parse_mapping(mapping)
            if parsed is not None:
                payload = unique_materials_for_identities(parsed, {spec.get("prim_path")})
                if payload is None:
                    raise SourceResolutionError(
                        "could not uniquely align a mapping visual for materials: " + str(spec.get("prim_path"))
                    )
                if payload:
                    item["materials"] = payload
            elif mapping.get("materials") or mapping.get("mesh_assets"):
                raise SourceResolutionError("mapping looks like schema v2 but could not be parsed for materials")
            visuals.append(item)
            evidence.append(
                dict(
                    usd_path=usd_path,
                    manifest_mesh=spec.get("mesh_asset_id", spec["product"]),
                    local_rows=visual["local"],
                )
            )
        objects.append(dict(path=published, visuals=visuals))
        proof.append(dict(path=published, source_path=resolved.source_path, env_id=resolved.env_id, visuals=evidence))
    return objects, proof


def select_geometry(assets, low, high, points, faces, implicit):
    candidates = []
    for asset in assets:
        if asset.get("implicit") != implicit or asset.get("src_points") != points or asset.get("src_faces") != faces:
            continue
        if all(
            abs(float(x) - float(y)) < 1e-6
            for x, y in zip(asset["bbox_min"] + asset["bbox_max"], list(low) + list(high))
        ):
            candidates.append(asset)
    if len(candidates) != 1:
        raise ValueError(f"existing geometry candidates={len(candidates)}; no export/fallback permitted")
    return candidates[0]


def build_objects(provider, stage, mapping, env_count, project, plan=None):
    """Bind actual published body paths; reuse only pre-existing cached visual products.

    Visuals and local transforms are read from official clone-plan USD sources. The
    published destination path remains the native object identity. Mapping
    ``static_objects`` that Newton never publishes, such as GroundPlane, are
    spawn-once owners at the authored visual prim. This is not a general importer
    and does not invent missing env prims.
    """
    from pxr import Usd, UsdGeom

    from isaaclab.sim import SimulationContext

    if plan is None:
        sim = SimulationContext.instance()
        plan = None if sim is None else sim.get_clone_plan()
    if plan is None:
        raise SourceResolutionError("clone plan is required to resolve published body paths")
    if len(plan.topology.world_prototype_layout) != env_count:
        raise SourceResolutionError("clone plan world count does not match env_count")
    assert mapping["mapping_version"] == 2 and mapping["units"] == "meters" and mapping["quat_order"] == "xyzw"
    assert mapping["gltf_axis_conversion"] == "zup_to_gltf_negx_z_y__o3de_net_identity"
    scene = mapping.get("scene_id")
    if scene == "lift_franka":
        robot_prefix, bodies_per_env = "/panda", 13
    elif scene == "rough_anymal":
        # Reuse only the existing ANYmal-D robot products; no rough-terrain substitution.
        robot_prefix, bodies_per_env = "/anymal", 17
    else:
        raise SourceResolutionError("native mapping supports only existing Lift and ANYmal-D robot products")
    assets = {a["mesh_asset_id"]: a for a in mapping["mesh_assets"]}
    robot = {x["link"]: x for x in mapping["robots"][0]["links"]}
    dynamics = {x["name"]: x for x in mapping["dynamic_objects"]}
    candidates = {
        v["mesh_asset_id"]
        for o in dynamics.values()
        for vv in [o["visuals"], *o.get("env_visuals", {}).values()]
        for v in vv
    }
    object_assets = [assets[k] for k in candidates if k.startswith("lift_franka/")]
    cache = UsdGeom.XformCache()
    result = []
    proof = []
    for path in provider.backend.transform_paths:
        segments = path.split("/")
        env_parts = [s for s in segments if s.startswith("env_") and s[4:].isdigit()]
        if not env_parts:
            resolved = resolve_published_body_source(plan, path)
        else:
            env = int(env_parts[0][4:])
            assert env < env_count
            resolved = resolve_published_body_source(plan, path)
            if resolved.env_id is not None:
                assert resolved.env_id == env
        body = stage.GetPrimAtPath(resolved.source_path)
        if not body:
            raise SourceResolutionError(
                f"clone source USD prim missing for published body: {path} -> {resolved.source_path}"
            )
        leaf = segments[-1]
        visuals = []
        evidence = []
        if leaf in robot:
            root = resolved.source_root
            for spec in robot[leaf]["visuals"]:
                if not spec["prim_path"].startswith(robot_prefix + "/"):
                    raise SourceResolutionError("visual is outside the authored robot root: " + spec["prim_path"])
                prim = stage.GetPrimAtPath(root + spec["prim_path"].removeprefix(robot_prefix))
                if not prim:
                    raise SourceResolutionError("robot visual not in clone source USD: " + spec["prim_path"])
                local, _ = cache.ComputeRelativeTransform(prim, body)
                asset = assets[spec["mesh_asset_id"]]
                visual = dict(product=asset["o3de_product"], **decompose(local))
                from isaaclab_o3de.scene_import.native_material_payload import (
                    parse_or_reject_full_mapping,
                    unique_materials_for_identities,
                )

                parsed = parse_or_reject_full_mapping(mapping, context="build_objects")
                payload = unique_materials_for_identities(parsed, {spec.get("prim_path"), str(prim.GetPath())})
                if payload is None:
                    raise SourceResolutionError(
                        "could not uniquely align a mapping visual for materials: " + spec["prim_path"]
                    )
                if payload:
                    visual["materials"] = payload
                visuals.append(visual)
                evidence.append(
                    dict(
                        usd_path=str(prim.GetPath()),
                        source_path=resolved.source_path,
                        manifest_mesh=asset["mesh_asset_id"],
                        local_rows=[[float(x) for x in row] for row in local],
                    )
                )
        elif leaf in dynamics:
            source_meshes = []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if prim.GetTypeName() not in ("Mesh", "Cube"):
                    continue
                if "/geometry/" not in str(prim.GetPath()).lower():
                    continue
                source_meshes.append(prim)
            assert len(source_meshes) == 1, (path, [str(x.GetPath()) for x in source_meshes])
            prim = source_meshes[0]
            implicit = None
            if prim.GetTypeName() == "Mesh":
                mesh = UsdGeom.Mesh(prim)
                points = list(mesh.GetPointsAttr().Get())
                faces = len(mesh.GetFaceVertexCountsAttr().Get())
                low = [min(float(p[i]) for p in points) for i in range(3)]
                high = [max(float(p[i]) for p in points) for i in range(3)]
                count = len(points)
            else:
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                low = [-half] * 3
                high = [half] * 3
                count = 0
                faces = 12
                implicit = "Cube"
            asset = select_geometry(object_assets, low, high, count, faces, implicit)
            local, _ = cache.ComputeRelativeTransform(prim, body)
            visual = dict(product=asset["o3de_product"], **decompose(local))
            from isaaclab_o3de.scene_import.native_material_payload import (
                parse_or_reject_full_mapping,
                unique_materials_for_identities,
            )

            parsed = parse_or_reject_full_mapping(mapping, context="build_objects")
            payload = unique_materials_for_identities(parsed, {str(prim.GetPath())})
            if payload is None:
                raise SourceResolutionError(
                    "could not uniquely align a mapping visual for materials: " + str(prim.GetPath())
                )
            if payload:
                visual["materials"] = payload
            visuals.append(visual)
            evidence.append(
                dict(
                    usd_path=str(prim.GetPath()),
                    source_path=resolved.source_path,
                    manifest_mesh=asset["mesh_asset_id"],
                    bbox_min=low,
                    bbox_max=high,
                    points=count,
                    faces=faces,
                    implicit=implicit,
                )
            )
        else:
            raise SourceResolutionError("unmapped real task body: " + path)
        for visual in visuals:
            if not (project / "Cache/pc" / visual["product"]).is_file():
                raise SourceResolutionError("required existing model missing " + visual["product"])
        result.append(dict(path=path, visuals=visuals))
        proof.append(dict(path=path, source_path=resolved.source_path, env_id=resolved.env_id, visuals=evidence))
    assert len(result) == bodies_per_env * env_count, (len(result), env_count)
    _append_mapping_static_objects(result, proof, stage, mapping, assets, cache, project, env_count)
    return result, proof


def _static_visual_specs(static: dict, env_count: int) -> list[dict]:
    """Return the authored static visuals for env 0, falling back to shared visuals."""
    env_visuals = static.get("env_visuals") or {}
    if env_visuals:
        selected = env_visuals.get("0", env_visuals.get(0))
        if selected:
            return list(selected)
        if env_count == 1:
            raise SourceResolutionError(f"static {static.get('name')!r} has env_visuals but none for env 0")
    return list(static.get("visuals") or [])


def _append_mapping_static_objects(result, proof, stage, mapping, assets, cache, project, env_count) -> None:
    """Bind unpublished mapping static objects as spawn-once owners.

    NativeHost keeps these owners at identity. The visual therefore carries the
    live prim world transform, matching auto-mapping GroundPlane / terrain.
    """
    from isaaclab_o3de.scene_import.native_material_payload import (
        parse_or_reject_full_mapping,
        unique_materials_for_identities,
    )

    mapped_paths = {obj["path"] for obj in result}
    parsed = parse_or_reject_full_mapping(mapping, context="build_objects")
    for static in mapping.get("static_objects") or []:
        for spec in _static_visual_specs(static, env_count):
            prim_path = spec.get("prim_path")
            if not prim_path or prim_path in mapped_paths:
                continue
            prim = stage.GetPrimAtPath(prim_path)
            if not prim:
                raise SourceResolutionError("mapping static visual missing on stage: " + prim_path)
            asset_id = spec.get("mesh_asset_id")
            if asset_id not in assets:
                raise SourceResolutionError("mapping static mesh_asset_id missing: " + str(asset_id))
            asset = assets[asset_id]
            visual = dict(product=asset["o3de_product"], **decompose(cache.GetLocalToWorldTransform(prim)))
            payload = unique_materials_for_identities(parsed, {prim_path, spec.get("prim_path")})
            if payload is None:
                raise SourceResolutionError("could not uniquely align a mapping visual for materials: " + prim_path)
            if payload:
                visual["materials"] = payload
            if not (project / "Cache/pc" / visual["product"]).is_file():
                raise SourceResolutionError("required existing model missing " + visual["product"])
            result.append(dict(path=prim_path, visuals=[visual]))
            proof.append(
                dict(
                    path=prim_path,
                    source_path=prim_path,
                    env_id=None,
                    visuals=[
                        dict(
                            usd_path=prim_path,
                            source_path=prim_path,
                            manifest_mesh=asset_id,
                            local_rows=[[float(x) for x in row] for row in cache.GetLocalToWorldTransform(prim)],
                        )
                    ],
                )
            )
            mapped_paths.add(prim_path)
