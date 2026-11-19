* Fixed USD→glTF kit meshes without UVs rendering grey in O3DE (StandardPBR requires ``UV0`` and
  AssetProcessor only derives ``TANGENT0`` from it): kit v2.2 box-projects ``TEXCOORD_0`` for them
  and marks the mesh with ``uv_generated``, which scene-mapping parsing now accepts.
