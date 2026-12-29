* Changed the O3DE visualizer's generated-terrain check to fail initialization when the terrain cannot
  be compared (no USD stage, or no mesh points at the terrain's prim path) instead of only warning.
  :attr:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEVisualizerCfg.strict_terrain_check`
  (default ``True``) set to ``False`` restores the warning; a mismatching mesh is always refused.
