* Added kit v2.2 scene manifests (``manifest_version`` 3, ``kind: "scene"``) to
  :mod:`isaaclab_o3de.scene_import.kit_manifest` (``--scene``): procedural geometry of a composed
  Isaac Lab stage (``CuboidCfg`` and other shape spawners, ``MultiAssetSpawnerCfg``, terrain,
  ground plane) becomes dynamic objects and statics. Scene mapping v2 gains optional per-env
  variation with no protocol change: ``env_visuals`` on dynamic objects (each mirrored env gets the
  geometry it actually spawned) and ``env`` on statics (spawned only when that env is mirrored).
  ``--root-scale NAME=S`` applies a uniform robot or dynamic-asset spawn scale.
