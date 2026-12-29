* Fixed the O3DE visualizer mirroring only ``env_0``: every visible environment now gets its own
  copy of the env-scoped objects (``<name>@env_<k>``, ids offset per env slot). The new
  :attr:`~isaaclab_o3de.visualizers.O3DEVisualizerCfg.max_visible_envs` default of 16 (and the
  ``--max_visible_envs`` CLI flag) caps the count; ``visible_env_indices`` picks specific envs.
