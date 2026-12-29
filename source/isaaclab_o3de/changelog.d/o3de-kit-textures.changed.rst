* Changed the kit-manifest assembly to rewrite kit v2.4 material textures (copied into the export's
  ``textures/`` folder and listed in ``textures[]`` as ``textures/<name>``) to project paths under the
  asset's product root. Texture files that are not relative ``textures/<name>`` paths, or material
  textures missing from the table, are rejected; textures the kit could not find are warned about.
