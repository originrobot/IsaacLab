* Added scene mapping version 2 (real meshes): links and objects carry ``visuals`` that reference
  shared, content-hashed ``mesh_assets`` (AssetProcessor ``o3de_product`` paths) with per-visual
  ``local_to_link``/``local_to_world`` transforms (non-uniform scale allowed) and per-slot
  materials. ``gltf_axis_conversion`` selects the kit axis handling (no correction for the kit v2
  value, ``Rz(180°)`` per visual for the v1 value, anything else rejected).
* Added :mod:`isaaclab_o3de.scene_import.kit_manifest` to assemble a version 2 mapping from
  USD→glTF kit asset manifests (``manifest_version`` 2), deriving each mesh's ``o3de_product``.
