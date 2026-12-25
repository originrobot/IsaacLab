"""Read-only joins from authored USD geometry to existing local export products."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

# Gym task IDs whose generated terrain was exported into mappings_v2.7.
# Correspondence is the existing per-scene mapping file, not a live remesh.
GENERATED_TERRAIN_PATH = "/World/ground/terrain/mesh"
GENERATED_TERRAIN_TASK_SCENES = {
    "Isaac-Velocity-Rough-AnymalD": "rough_anymal",
    "Isaac-Velocity-Rough-Cassie": "rough_cassie",
    "Isaac-Velocity-Rough-G1": "rough_g1",
    "Isaac-Velocity-Rough-G1-Depth-Student": "rough_g1",
    "Isaac-Velocity-Rough-H1": "rough_h1",
    "Isaac-Velocity-Rough-H2": "rough_h2",
    "Isaac-Velocity-Rough-UnitreeGo2": "rough_go2",
    "IsaacContrib-Velocity-Flat-Spot": "flat_spot",
    "IsaacContrib-Velocity-Rough-AnymalB": "rough_anymal_b",
    "IsaacContrib-Velocity-Rough-AnymalC": "rough_anymal_c",
    "IsaacContrib-Velocity-Rough-Asimov1": "rough_asimov1",
    "IsaacContrib-Velocity-Rough-Digit": "rough_digit",
    "IsaacContrib-Velocity-Rough-MicroDuck": "rough_microduck",
    "IsaacContrib-Velocity-Rough-UnitreeA1": "rough_a1",
    "IsaacContrib-Velocity-Rough-UnitreeGo1": "rough_go1",
}


def argv_task(argv=None):
    argv = sys.argv if argv is None else argv
    if "--task" not in argv:
        return None
    index = argv.index("--task")
    if index + 1 >= len(argv) or str(argv[index + 1]).startswith("-"):
        return None
    return argv[index + 1]

class MappingError(ValueError):
    pass

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def triangle_digest(triangles):
    a=np.asarray(triangles,dtype=np.float32).reshape(-1,3,3).copy()
    if not len(a) or not np.isfinite(a).all():raise MappingError("empty/non-finite triangle geometry")
    a[a==0]=0
    rows=[]
    for tri in a:rows.append(tuple(sorted(tuple(float(x) for x in v) for v in tri)))
    return hashlib.sha256(np.asarray(sorted(rows),dtype="<f4").tobytes()).hexdigest()

def glb_triangles(path):
    b=path.read_bytes()
    if len(b)>128*1024*1024 or b[:4]!=b"glTF" or struct.unpack_from("<I",b,4)[0]!=2:raise MappingError("unsupported GLB: "+str(path))
    pos=12;doc=None;binary=None
    while pos<len(b):
        n,kind=struct.unpack_from("<II",b,pos);payload=b[pos+8:pos+8+n];pos+=8+n
        if kind==0x4e4f534a:doc=json.loads(payload)
        elif kind==0x004e4942:binary=payload
    if doc is None or binary is None or len(doc["meshes"])!=1:raise MappingError("only single-mesh local GLB exports are supported")
    for node in doc.get("nodes",[]):
        if any(k in node for k in ("matrix","translation","rotation","scale")):raise MappingError("GLB node transforms require an unsupported importer")
    def accessor(i):
        a=doc["accessors"][i];v=doc["bufferViews"][a["bufferView"]]
        if a.get("sparse") or v.get("buffer",0)!=0:raise MappingError("unsupported sparse/external GLB accessor")
        dtype={5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        width={"SCALAR":1,"VEC3":3}[a["type"]];item=np.dtype(dtype).itemsize
        return np.ndarray((a["count"],width),dtype=dtype,buffer=binary,
            offset=v.get("byteOffset",0)+a.get("byteOffset",0),strides=(v.get("byteStride",width*item),item)).copy()
    triangles=[]
    for primitive in doc["meshes"][0]["primitives"]:
        if primitive.get("mode",4)!=4:raise MappingError("non-triangle export")
        points=accessor(primitive["attributes"]["POSITION"])
        # The existing v2 export and O3DE import matrices are both (-x,z,y).
        points=points[:,[0,2,1]].copy();points[:,0]*=-1
        indices=accessor(primitive["indices"]).ravel() if "indices" in primitive else np.arange(len(points))
        triangles.append(points[indices].reshape(-1,3,3))
    return np.concatenate(triangles),doc

def glb_uv_set(path,doc=None,binary=None):
    if doc is None or binary is None:
        b=Path(path).read_bytes()
        if len(b)>128*1024*1024 or b[:4]!=b"glTF" or struct.unpack_from("<I",b,4)[0]!=2:raise MappingError("unsupported GLB: "+str(path))
        pos=12;doc=None;binary=None
        while pos<len(b):
            n,kind=struct.unpack_from("<II",b,pos);payload=b[pos+8:pos+8+n];pos+=8+n
            if kind==0x4e4f534a:doc=json.loads(payload)
            elif kind==0x004e4942:binary=payload
        if doc is None or binary is None or len(doc["meshes"])!=1:raise MappingError("only single-mesh local GLB exports are supported")
    def accessor(i):
        a=doc["accessors"][i];v=doc["bufferViews"][a["bufferView"]]
        if a.get("sparse") or v.get("buffer",0)!=0:raise MappingError("unsupported sparse/external GLB accessor")
        dtype={5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        width={"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]];item=np.dtype(dtype).itemsize
        return np.ndarray((a["count"],width),dtype=dtype,buffer=binary,
            offset=v.get("byteOffset",0)+a.get("byteOffset",0),strides=(v.get("byteStride",width*item),item)).copy()
    uv_corners=[]
    for primitive in doc["meshes"][0]["primitives"]:
        if "TEXCOORD_0" not in primitive.get("attributes",{}):continue
        indices=accessor(primitive["indices"]).ravel() if "indices" in primitive else np.arange(doc["accessors"][primitive["attributes"]["TEXCOORD_0"]]["count"])
        uv_corners.append(accessor(primitive["attributes"]["TEXCOORD_0"])[indices])
    if not uv_corners:return None
    uv=np.concatenate(uv_corners).astype(np.float32)
    return frozenset((round(float(u),5),round(float(v),5)) for u,v in uv)

def cube_matches(triangles,size):
    a=np.asarray(triangles,dtype=np.float32).reshape(-1,3,3);half=np.float32(size/2)
    if a.shape!=(12,3,3) or not np.all(np.isin(a,[-half,half])):return False
    if len({tuple(sorted(tuple(v) for v in t)) for t in a})!=12:return False
    for axis in range(3):
        for side in (-half,half):
            face=a[np.all(a[:,:,axis]==side,axis=1)]
            if len(face)!=2 or len({tuple(v) for t in face for v in t})!=4:return False
    return True

def sphere_matches(triangles,radius):
    pts=np.asarray(triangles,dtype=np.float32).reshape(-1,3)
    if not len(pts) or not np.isfinite(pts).all() or radius<=0:return False
    dist=np.linalg.norm(pts,axis=1)
    tol=max(1e-4,0.02*float(radius))
    return abs(float(dist.max())-float(radius))<=tol and abs(float(dist.min())-float(radius))<=tol

def capsule_matches(triangles,radius,height,axis):
    pts=np.asarray(triangles,dtype=np.float32).reshape(-1,3)
    if not len(pts) or not np.isfinite(pts).all() or radius<=0 or height<0:return False
    axis_i={"X":0,"Y":1,"Z":2}.get(str(axis),"Z")
    extents=np.max(np.abs(pts),axis=0)
    expected=np.array([radius,radius,radius],dtype=np.float32);expected[axis_i]=np.float32(height/2+radius)
    tol=np.maximum(1e-4,0.02*expected)
    return bool(np.all(np.abs(extents-expected)<=tol))

def cylinder_matches(triangles,radius,height,axis):
    pts=np.asarray(triangles,dtype=np.float32).reshape(-1,3)
    if not len(pts) or not np.isfinite(pts).all() or radius<=0 or height<=0:return False
    axis_i={"X":0,"Y":1,"Z":2}.get(str(axis),"Z")
    extents=np.max(np.abs(pts),axis=0)
    expected=np.array([radius,radius,radius],dtype=np.float32);expected[axis_i]=np.float32(height/2)
    tol=np.maximum(1e-4,0.02*expected)
    return bool(np.all(np.abs(extents-expected)<=tol))

def usd_uv_set_gltf(prim):
    """USD st corners converted to the glTF V convention used by existing GLB exports."""
    from pxr import UsdGeom
    pv=UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not pv or not pv.HasValue():return None
    values=list(pv.Get() or [])
    if not values:return None
    indices=list(pv.GetIndices() or [])
    interpolation=str(pv.GetInterpolation() or "")
    corners=[]
    if interpolation=="faceVarying":
        corners=[values[i] for i in indices] if indices else values
    elif interpolation in ("vertex","varying"):
        mesh=UsdGeom.Mesh(prim)
        face_indices=list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        source=[values[i] for i in indices] if indices else values
        corners=[source[i] for i in face_indices]
    else:
        corners=values
    return frozenset((round(float(uv[0]),5),round(1.0-float(uv[1]),5)) for uv in corners)

def usd_triangles(prim):
    from pxr import UsdGeom
    mesh=UsdGeom.Mesh(prim)
    if mesh.GetHoleIndicesAttr().Get():raise MappingError("mesh holes not supported: "+str(prim.GetPath()))
    points=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float32)
    counts=list(mesh.GetFaceVertexCountsAttr().Get());indices=list(mesh.GetFaceVertexIndicesAttr().Get());out=[];start=0
    for n in counts:
        face=indices[start:start+n];start+=n
        for k in range(1,n-1):out.append(points[[face[0],face[k],face[k+1]]])
    return np.asarray(out,dtype=np.float32)

def visible_geometry(prim):
    from pxr import UsdGeom
    if prim.GetTypeName() not in ("Mesh","Cube","Sphere","Capsule","Cylinder","Cone","Plane"):return False
    image=UsdGeom.Imageable(prim)
    return image.ComputeVisibility()!="invisible" and image.ComputePurpose() in ("default","render")

def collider_hidden_by_visual_sibling(prim, body):
    """Skip CollisionAPI shapes when the body already has a visual shape.

    Newton hides those colliders. Fourbar collision cubes stay USD-visible with
    no displayColor, so binding them draws white overlays on the authored links.
    A lone collider with no visual sibling stays visible, matching Newton.
    """
    from pxr import Usd, UsdPhysics
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        return False
    for other in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if other.GetPath() == prim.GetPath():
            continue
        if not visible_geometry(other):
            continue
        if other.HasAPI(UsdPhysics.CollisionAPI):
            continue
        return True
    return False

def display_color_materials(prim):
    """Return a Native base_color payload from authored displayColor, if any."""
    from pxr import UsdGeom
    gprim = UsdGeom.Gprim(prim)
    if not gprim:
        return None
    attr = gprim.GetDisplayColorAttr()
    if not attr:
        return None
    value = attr.Get()
    if not value:
        return None
    rgb = value[0]
    return [dict(slot="mesh", base_color=[float(rgb[0]), float(rgb[1]), float(rgb[2])])]

def apply_visual_materials(visual, materials, prim):
    """Keep mapping materials; otherwise fall back to the prim displayColor."""
    if materials:
        visual["materials"] = materials
        return
    payload = display_color_materials(prim)
    if payload:
        visual["materials"] = payload

def parse_newton_edge_body(path):
    marker="_edge_body_"
    if marker not in path:return None
    curve,index=path.rsplit(marker,1)
    if not curve or not index.isdecimal():return None
    return curve,int(index)

def cable_segment_triangles(radius,length,axis="Z"):
    import trimesh
    mesh=trimesh.creation.cylinder(radius=float(radius),height=float(length))
    if axis=="X":mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    elif axis=="Y":mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    # Catalog digests recover the kit's Z-up triangles (GLB export and import
    # matrices are involutions), so keep the authored cylinder frame.
    return np.asarray(mesh.vertices,dtype=np.float32)[mesh.faces]

class AssetCatalog:
    def __init__(self,project,task=None):
        self.project=Path(project).resolve();self.by_source={};self.records=[];self._geometry={};self._source_layers={}
        self.task=task if task is not None else argv_task()
        for file in sorted((self.project/"mappings_v2.7").glob("*.json")):
            m=json.loads(file.read_text(encoding="utf-8-sig"))
            if m.get("mapping_version")!=2 or m.get("units")!="meters" or m.get("quat_order")!="xyzw" or m.get("gltf_axis_conversion")!="zup_to_gltf_negx_z_y__o3de_net_identity":continue
            if m.get("source",{}).get("generator")!="isaaclab_o3de.scene_import.kit_manifest":continue
            assets={a["mesh_asset_id"]:a for a in m["mesh_assets"]};visuals=[]
            for robot in m.get("robots",[]):
                for link in robot["links"]:visuals+=link["visuals"]
            for obj in m.get("static_objects",[])+m.get("dynamic_objects",[]):
                visuals+=obj["visuals"]
                for vv in obj.get("env_visuals",{}).values():visuals+=vv
            for visual in visuals:
                a=assets[visual["mesh_asset_id"]];product=a.get("o3de_product","")
                if not product.endswith(".glb.azmodel") or any(x in ("", ".", "..") for x in product.split("/")) or "\\" in product or ":" in product:raise MappingError("unsafe/unsupported cached product: "+product)
                cache=self.project/"Cache/pc"/product;glb=self.project/product.removesuffix(".azmodel")
                if not cache.is_file() or not glb.is_file():continue
                r=dict(manifest=str(file),manifest_sha256=sha(file),export_source=visual["prim_path"],asset_id=a["mesh_asset_id"],export_hash=a["content_hash"],product=product,
                    glb=str(glb),implicit=a.get("implicit"),src_points=a.get("src_points"),src_faces=a.get("src_faces"))
                self.records.append(r);self.by_source.setdefault(visual["prim_path"],[]).append(r)
        if not self.records:raise MappingError("no existing local export catalog/products; no export/download/fallback attempted")

    def geometry(self,record):
        glb=Path(record["glb"])
        if glb not in self._geometry:
            triangles,doc=glb_triangles(glb)
            self._geometry[glb]=dict(triangles=triangles,triangle_sha256=triangle_digest(triangles),
                material_signature=json.dumps(doc.get("materials",[]),sort_keys=True),glb_sha256=sha(glb),
                product_sha256=sha(self.project/"Cache/pc"/record["product"]),uv_set=glb_uv_set(glb,doc))
        return self._geometry[glb]

    def preview_cube(self,size):
        if not any(cube_matches(self.geometry(r)["triangles"],size) for r in self.records if r["implicit"]=="Cube"):raise MappingError(f"unsupported procedural geometry Cube size={size}: no exact existing export; asset export is not automatic")

    def preview_mesh(self,spawn):
        import trimesh
        from isaaclab.sim.spawners.meshes.meshes import _axis_transform,_refine_surface_mesh
        name=type(spawn).__name__
        if name=="MeshCuboidCfg":mesh=trimesh.creation.box(spawn.size)
        elif name=="MeshSphereCfg":mesh=trimesh.creation.uv_sphere(radius=spawn.radius)
        elif name=="MeshCapsuleCfg":mesh=trimesh.creation.capsule(radius=spawn.radius,height=spawn.height,transform=_axis_transform(spawn.axis))
        elif name=="MeshCylinderCfg":mesh=trimesh.creation.cylinder(radius=spawn.radius,height=spawn.height,transform=_axis_transform(spawn.axis))
        elif name=="MeshConeCfg":mesh=trimesh.creation.cone(radius=spawn.radius,height=spawn.height,transform=_axis_transform(spawn.axis))
        else:raise MappingError("unsupported procedural geometry "+name)
        mesh=_refine_surface_mesh(mesh,spawn)
        digest=triangle_digest(np.asarray(mesh.vertices,dtype=np.float32)[mesh.faces])
        matches=[r for r in self.records if r["implicit"] is None and r["src_points"]==len(mesh.vertices) and r["src_faces"]==len(mesh.faces) and self.geometry(r)["triangle_sha256"]==digest]
        if not matches:raise MappingError("procedural geometry has no exact existing exported mesh: "+name)
        return dict(geometry=name,triangle_sha256=digest,binding_pending_runtime=True)

    def composition_identities(self,prim):
        """Follow Pcp's actual namespace maps, including non-authoring reference nodes."""
        target=prim.GetPath();identities={str(target),*(str(s.path) for s in prim.GetPrimStack())};arcs=[]
        # Shared instance prototypes keep one Pcp index whose mapToRoot is authored
        # against the first composed instance. Later instance proxies must walk
        # that representative composed path or source identities are dropped.
        query=prim.GetPrimIndex().rootNode.path
        pending=[prim.GetPrimIndex().rootNode]
        while pending:
            node=pending.pop();pending.extend(reversed(node.children))
            mapped=node.mapToRoot.MapTargetToSource(query)
            if mapped.isEmpty or node.mapToRoot.MapSourceToTarget(mapped)!=query:continue
            layer=node.layerStack.identifier.rootLayer;record=dict(source_path=str(mapped),target_path=str(target),
                arc_type=str(node.arcType),namespace_map=str(node.mapToRoot),source_layer=layer.identifier,roundtrip_verified=True)
            if layer.realPath:
                file=Path(layer.realPath).resolve();workspace=Path(__file__).resolve().parents[5]
                if not file.is_relative_to(workspace) or not file.is_file():raise MappingError("composition source outside existing Workspace or missing: "+str(file))
                st=file.stat();stamp=(st.st_size,st.st_mtime_ns)
                if file not in self._source_layers:self._source_layers[file]=(stamp,sha(file))
                if self._source_layers[file][0]!=stamp:raise MappingError("USD composition source changed while binding: "+str(file))
                record["source_layer_sha256"]=self._source_layers[file][1]
            identities.add(str(mapped));arcs.append(record)
        return identities,arcs

    def match(self,prim):
        from pxr import UsdGeom
        identities,arcs=self.composition_identities(prim)
        candidates={}
        for identity in identities:
            for r in self.by_source.get(identity,[]):candidates[(r["product"],r["export_source"])]=r
        kind=prim.GetTypeName();digest=None;n_points=0;n_faces=0
        if kind=="Mesh":
            mesh=UsdGeom.Mesh(prim)
            n_points=len(mesh.GetPointsAttr().Get() or [])
            n_faces=len(mesh.GetFaceVertexCountsAttr().Get() or [])
        matched=[]
        for record in candidates.values():
            # Generated terrain identity is shared across seeds; reject a
            # different authored point count before hashing 1e6-triangle GLBs.
            if kind=="Mesh" and record.get("src_points") not in (None,n_points):continue
            r=record|self.geometry(record)
            if kind=="Mesh":
                if digest is None:digest=triangle_digest(usd_triangles(prim))
                valid=r["triangle_sha256"]==digest
            elif kind=="Cube":valid=cube_matches(r["triangles"],float(UsdGeom.Cube(prim).GetSizeAttr().Get()))
            elif kind=="Sphere":valid=r.get("implicit")=="Sphere" and sphere_matches(r["triangles"],float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
            elif kind=="Capsule":
                cap=UsdGeom.Capsule(prim);axis=cap.GetAxisAttr().Get() or "Z"
                valid=r.get("implicit")=="Capsule" and capsule_matches(r["triangles"],float(cap.GetRadiusAttr().Get()),float(cap.GetHeightAttr().Get()),axis)
            elif kind=="Cylinder":
                cyl=UsdGeom.Cylinder(prim);axis=cyl.GetAxisAttr().Get() or "Z"
                valid=r.get("implicit")=="Cylinder" and cylinder_matches(r["triangles"],float(cyl.GetRadiusAttr().Get()),float(cyl.GetHeightAttr().Get()),axis)
            else:valid=False
            if valid:matched.append(r)
        if not matched and kind=="Mesh":
            # Heterogeneous spawn can author a mesh whose digest was exported
            # under another env identity. Keep the join exact on triangle digest.
            # Skip catalog meshes with more authored points than the live prim so
            # a 4-point GroundPlane does not hash 1e6-triangle terrain products.
            if digest is None:digest=triangle_digest(usd_triangles(prim))
            duplicated_triangle_vertices=bool(n_faces) and n_points==3*n_faces
            for record in self.records:
                src_points=record.get("src_points")
                if src_points not in (None,) and n_points:
                    if src_points>n_points:continue
                    # Shared-vertex meshes (generated terrain) must keep the
                    # authored point count; digest probes expand one vertex
                    # per triangle corner and still need the looser join.
                    if not duplicated_triangle_vertices and src_points!=n_points:continue
                try:r=record|self.geometry(record)
                except MappingError:continue
                if r["triangle_sha256"]==digest:matched.append(r)
        if not matched:
            fallback=self.match_generated_terrain_export(prim,identities,arcs)
            if fallback is not None:return fallback
            raise MappingError(f"unmapped/unsupported geometry {prim.GetPath()} type={kind}; authored identities={sorted(identities)}; require exact existing export and cached product")
        equivalence={(r["export_hash"],r["material_signature"]) for r in matched}
        if len(equivalence)!=1 and kind=="Mesh":
            # Same triangle digest can still be different GroundPlane exports
            # (UV tile size). Keep the join exact on the live st primvar.
            live_uv=usd_uv_set_gltf(prim)
            if live_uv:
                uv_matched=[r for r in matched if r.get("uv_set")==live_uv]
                if uv_matched:
                    matched=uv_matched
                    equivalence={(r["export_hash"],r["material_signature"]) for r in matched}
        if len(equivalence)!=1:raise MappingError("ambiguous exported geometry/material identities: "+str(prim.GetPath()))
        r=sorted(matched,key=lambda x:(x["product"],x["manifest"]))[0]
        if sha(r["glb"])!=r["glb_sha256"] or sha(self.project/"Cache/pc"/r["product"])!=r["product_sha256"]:raise MappingError("export/product changed during preflight/binding")
        return {k:v for k,v in r.items() if k not in ("triangles","material_signature","uv_set")}|dict(geometry_verified=True,usd_path=str(prim.GetPath()),authored_identities=sorted(identities),composition_arcs=arcs)

    def match_generated_terrain_export(self,prim,identities,arcs):
        """Bind this task's existing O3DE terrain when live generated mesh is not an exact export."""
        if str(prim.GetPath())!=GENERATED_TERRAIN_PATH:return None
        task=self.task or argv_task()
        if not task:return None
        scene=GENERATED_TERRAIN_TASK_SCENES.get(task)
        mapping=self.project/"mappings_v2.7"/f"{scene}.json" if scene else None
        if not scene or mapping is None or not mapping.is_file():
            raise MappingError(f"missing existing O3DE terrain export for task {task}: no mapping file for {GENERATED_TERRAIN_PATH}")
        hits=[record for record in self.records if Path(record["manifest"]).resolve()==mapping.resolve() and record["export_source"]==GENERATED_TERRAIN_PATH]
        if not hits:
            raise MappingError(f"missing existing O3DE terrain export for task {task}: {mapping.name} has no cached product for {GENERATED_TERRAIN_PATH}")
        record=sorted(hits,key=lambda item:(item["product"],item["manifest"]))[0]
        bound=record|self.geometry(record)
        if sha(bound["glb"])!=bound["glb_sha256"] or sha(self.project/"Cache/pc"/bound["product"])!=bound["product_sha256"]:
            raise MappingError("export/product changed during preflight/binding")
        return {k:v for k,v in bound.items() if k not in ("triangles","material_signature","uv_set")}|dict(
            geometry_verified=True,usd_path=str(prim.GetPath()),authored_identities=sorted(identities),
            composition_arcs=arcs,generated_terrain_export=True)

    def match_cable_segment(self,curve_prim,index):
        from pxr import UsdGeom
        curve=UsdGeom.BasisCurves(curve_prim)
        points=list(curve.GetPointsAttr().Get() or [])
        widths=list(curve.GetWidthsAttr().Get() or [])
        if index<0 or index+1>=len(points) or not widths:raise MappingError("cable segment is outside authored BasisCurves: "+str(curve_prim.GetPath()))
        p0,p1=points[index],points[index+1]
        length=float(((p1[0]-p0[0])**2+(p1[1]-p0[1])**2+(p1[2]-p0[2])**2)**0.5)
        width=float(widths[0] if len(widths)==1 else widths[min(index,len(widths)-1)])
        radius=width/2.0
        identities,_arcs=self.composition_identities(curve_prim)
        unit=triangle_digest(cable_segment_triangles(1.0,1.0,"Z"))
        exact=triangle_digest(cable_segment_triangles(radius,length,"Z"))
        matched=[]
        for record in self.records:
            if record.get("implicit") not in (None,"Cylinder"):continue
            try:r=record|self.geometry(record)
            except MappingError:continue
            if r["triangle_sha256"] in (exact,unit):
                matched.append(r|dict(_cable_exact=r["triangle_sha256"]==exact))
        if not matched:raise MappingError(f"unmapped/unsupported geometry {curve_prim.GetPath()} type=BasisCurves segment={index}; require exact existing export and cached product")
        exact_hits=[r for r in matched if r["_cable_exact"]]
        pool=exact_hits or matched
        equivalence={(r["export_hash"],r["material_signature"]) for r in pool}
        if len(equivalence)!=1:raise MappingError("ambiguous exported cable geometry/material identities: "+str(curve_prim.GetPath()))
        r=sorted(pool,key=lambda x:(x["product"],x["manifest"]))[0]
        if sha(r["glb"])!=r["glb_sha256"] or sha(self.project/"Cache/pc"/r["product"])!=r["product_sha256"]:raise MappingError("export/product changed during preflight/binding")
        scale=[1.0,1.0,1.0] if r["_cable_exact"] else [radius,radius,length]
        return {k:v for k,v in r.items() if k not in ("triangles","material_signature","_cable_exact")}|dict(geometry_verified=True,usd_path=str(curve_prim.GetPath()),authored_identities=sorted(identities),composition_arcs=[],cable_segment=index,cable_scale=scale)

def build_auto_objects(provider,stage,env_count,project,plan,catalog=None):
    from pxr import Usd,UsdGeom
    from isaaclab_o3de.visualizers.clone_source_visuals import SourceResolutionError,resolve_published_body_source,decompose
    if plan is None or len(plan.topology.world_prototype_layout)!=env_count:raise MappingError("official clone plan/world count required")
    paths=list(provider.backend.transform_paths)
    if not paths or len(paths)!=len(set(paths)):raise MappingError("nonempty unique provider layout required")
    resolutions={}
    for p in paths:
        try:resolutions[p]=resolve_published_body_source(plan,p)
        except SourceResolutionError:
            # Physics-only publications such as Pour SpillFloor are absent from
            # both the clone plan and the authored USD stage. Keep fail-closed
            # when a USD prim exists but was never entered into the clone plan.
            if stage.GetPrimAtPath(p):raise
            continue
    sources={r.source_path for r in resolutions.values()};catalog=catalog or AssetCatalog(project);cache=UsdGeom.XformCache();bound={};objects=[];proof=[];mapping_by_manifest={}
    for path,r in resolutions.items():
        body=stage.GetPrimAtPath(r.source_path)
        if not body:
            parsed=parse_newton_edge_body(r.source_path)
            curve=stage.GetPrimAtPath(parsed[0]) if parsed else None
            if not parsed or not curve or curve.GetTypeName()!="BasisCurves":
                raise MappingError("missing official authored body: "+r.source_path)
            if r.source_path not in bound:
                match=catalog.match_cable_segment(curve,parsed[1])
                local=[[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]]
                visual=dict(product=match["product"],**decompose(local))
                if match.get("cable_scale"):visual["scale"]=list(match["cable_scale"])
                mapping=mapping_by_manifest.get(match["manifest"])
                if mapping is None:
                    from isaaclab_o3de.scene_import.native_material_payload import load_robot_mapping
                    mapping=load_robot_mapping(match["manifest"]);mapping_by_manifest[match["manifest"]]=mapping
                from isaaclab_o3de.scene_import.native_material_payload import require_aligned_materials
                identities=set(match.get("authored_identities") or ())
                identities.update({match.get("export_source"),match.get("usd_path"),str(curve.GetPath())})
                materials=require_aligned_materials(mapping,identities,context="build_auto_objects "+str(curve.GetPath()))
                apply_visual_materials(visual, materials, curve)
                bound[r.source_path]=([visual],[match|dict(local_rows=local)])
            cached=bound[r.source_path]
            visuals,evidence=cached
            objects.append(dict(path=path,visuals=visuals));proof.append(dict(path=path,source_path=r.source_path,source_root=r.source_root,env_id=r.env_id,visuals=evidence))
            continue
        if r.source_path not in bound:
            visuals=[];evidence=[]
            for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
                if not visible_geometry(prim):continue
                if collider_hidden_by_visual_sibling(prim, body):continue
                owner=prim
                while owner and str(owner.GetPath()) not in sources:owner=owner.GetParent()
                if not owner or str(owner.GetPath())!=r.source_path:continue
                match=catalog.match(prim);local,_=cache.ComputeRelativeTransform(prim,body)
                visual=dict(product=match["product"],**decompose(local))
                # A published rigid-body mesh is its own body, so the relative
                # transform is identity and authored xformOp:scale would be
                # dropped. Keep the identity local pose (the body already
                # carries world translation/rotation) and take scale from the
                # prim world transform.
                if prim.GetPath()==body.GetPath():
                    visual["scale"]=list(decompose(cache.GetLocalToWorldTransform(prim))["scale"])
                mapping=mapping_by_manifest.get(match["manifest"])
                if mapping is None:
                    from isaaclab_o3de.scene_import.native_material_payload import load_robot_mapping
                    mapping=load_robot_mapping(match["manifest"]);mapping_by_manifest[match["manifest"]]=mapping
                from isaaclab_o3de.scene_import.native_material_payload import require_aligned_materials
                identities=set(match.get("authored_identities") or ())
                identities.update({match.get("export_source"),match.get("usd_path"),str(prim.GetPath())})
                materials=require_aligned_materials(mapping,identities,context="build_auto_objects "+str(prim.GetPath()))
                apply_visual_materials(visual, materials, prim)
                visuals.append(visual)
                evidence.append(match|dict(local_rows=[[float(x) for x in row] for row in local]))
            if not visuals:
                # NativeSceneBinding allows object paths to be a subset of the
                # published layout and gathers poses by path, so omitting a body
                # that the author USD never gave visible geometry cannot shift
                # object ids relative to publication rows. Keep fail-closed when
                # this body owns authored visible geometry that simply failed to
                # produce a mapped/cached product (match would normally raise
                # first; this guard covers empty-visual edge cases).
                authored_visible=False
                for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
                    if not visible_geometry(prim):continue
                    owner=prim
                    while owner and str(owner.GetPath()) not in sources:owner=owner.GetParent()
                    if owner and str(owner.GetPath())==r.source_path:
                        authored_visible=True
                        break
                if authored_visible:
                    raise MappingError("published body has no supported visible export; refusing omission: "+path)
                bound[r.source_path]=None
            else:
                bound[r.source_path]=(visuals,evidence)
        cached=bound[r.source_path]
        if cached is None:
            continue
        visuals,evidence=cached
        objects.append(dict(path=path,visuals=visuals));proof.append(dict(path=path,source_path=r.source_path,source_root=r.source_root,env_id=r.env_id,visuals=evidence))
    # GroundPlane / generated terrain are global static prims, not Newton
    # published bodies. Bind each visible mesh as a spawn-once owner whose
    # visual local TM is the prim world transform; NativeHost keeps identity.
    from isaaclab_o3de.native.provider import is_static_scene_path
    published=set(paths)
    for root_path in ("/World/ground","/World/Ground","/World/GroundPlane"):
        root=stage.GetPrimAtPath(root_path)
        if not root:continue
        for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            if not visible_geometry(prim):continue
            path=str(prim.GetPath())
            if path in published or not is_static_scene_path(path):continue
            match=catalog.match(prim)
            visual=dict(product=match["product"],**decompose(cache.GetLocalToWorldTransform(prim)))
            mapping=mapping_by_manifest.get(match["manifest"])
            if mapping is None:
                from isaaclab_o3de.scene_import.native_material_payload import load_robot_mapping
                mapping=load_robot_mapping(match["manifest"]);mapping_by_manifest[match["manifest"]]=mapping
            from isaaclab_o3de.scene_import.native_material_payload import require_aligned_materials
            identities=set(match.get("authored_identities") or ())
            identities.update({match.get("export_source"),match.get("usd_path"),path})
            materials=require_aligned_materials(mapping,identities,context="build_auto_objects "+path)
            apply_visual_materials(visual, materials, prim)
            objects.append(dict(path=path,visuals=[visual]))
            proof.append(dict(path=path,source_path=path,source_root=root_path,env_id=None,visuals=[match|dict(local_rows=[[float(x) for x in row] for row in cache.GetLocalToWorldTransform(prim)])]))
    # Other authored visibles that Newton never publishes, such as a static
    # work table, are spawn-once owners. Skip meshes already bound to a
    # published body; NativeHost keeps identity and the visual carries the
    # prim world transform.
    mapped_usd=set()
    for item in proof:
        for ev in item.get("visuals") or []:
            usd_path=ev.get("usd_path")
            if usd_path:mapped_usd.add(usd_path)
    object_paths_now={x["path"] for x in objects}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        if not visible_geometry(prim):continue
        if collider_hidden_by_visual_sibling(prim, prim.GetParent() or prim):continue
        path=str(prim.GetPath())
        if path in object_paths_now or path in mapped_usd or path in published:continue
        owner=prim;owned=False
        while owner:
            if str(owner.GetPath()) in sources:
                owned=True
                break
            owner=owner.GetParent()
        if owned:continue
        match=catalog.match(prim)
        visual=dict(product=match["product"],**decompose(cache.GetLocalToWorldTransform(prim)))
        mapping=mapping_by_manifest.get(match["manifest"])
        if mapping is None:
            from isaaclab_o3de.scene_import.native_material_payload import load_robot_mapping
            mapping=load_robot_mapping(match["manifest"]);mapping_by_manifest[match["manifest"]]=mapping
        from isaaclab_o3de.scene_import.native_material_payload import require_aligned_materials
        identities=set(match.get("authored_identities") or ())
        identities.update({match.get("export_source"),match.get("usd_path"),path})
        materials=require_aligned_materials(mapping,identities,context="build_auto_objects "+path)
        apply_visual_materials(visual, materials, prim)
        objects.append(dict(path=path,visuals=[visual]))
        proof.append(dict(path=path,source_path=path,source_root=path,env_id=None,visuals=[match|dict(local_rows=[[float(x) for x in row] for row in cache.GetLocalToWorldTransform(prim)])]))
        object_paths_now.add(path)
        mapped_usd.add(path)
    object_paths={x["path"] for x in objects}
    static_paths={p for p in object_paths if p not in published}
    if not object_paths or not (object_paths-static_paths).issubset(set(paths)):
        raise MappingError("incomplete provider mapping")
    from isaaclab_o3de.renderers.visual_material_writer import build_visual_material_atom_targets
    path_map={}; textured=set()
    for mapping in mapping_by_manifest.values():
        for key, vals in build_visual_material_atom_targets(mapping).items():
            path_map.setdefault(key, []); path_map[key].extend(vals)
        for mat in mapping.materials:
            if getattr(mat, 'base_color_texture', None):
                textured.add(mat.path)
    return objects, proof, path_map, frozenset(textured)
