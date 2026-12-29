* Fixed the model products of kit exports copied into the O3DE project the way the kit README says (the whole
  export folder, ``meshes/`` and ``textures/``, under ``Assets/UsdRouteB/<export folder>/``): ``o3de_product`` now
  keeps the glb's ``meshes/`` folder (``<product root>/meshes/<hash>.glb.azmodel``) instead of only its file name,
  which O3DE reported as "not found in the asset catalog" while textures resolved. ``kit_manifest --project`` and
  :attr:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEVisualizerCfg.o3de_project_path` (or
  ``ISAACLAB_O3DE_PROJECT_PATH``) check every model product (and, in the CLI, texture) against the project and fail
  naming each missing path and where a file of that name is instead.
