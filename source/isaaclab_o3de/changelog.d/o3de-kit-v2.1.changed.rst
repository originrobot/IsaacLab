* Switched scene-mapping assembly to USD→glTF kit v2.1 fixtures (``manifest_version`` is still 2).
  Kit v2.1 only normalizes ``-0.0`` to ``0.0`` and repairs zero-length normals; the Seattle lab
  table's ``mesh_asset_id`` is now ``table_instanceable/1746ee45b46cd369`` (the other 85 ids are
  unchanged). Audit fields ``normals_repaired`` and ``normals_fallback_default`` are accepted.
