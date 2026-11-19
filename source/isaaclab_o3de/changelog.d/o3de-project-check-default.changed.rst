Changed
^^^^^^^

* The O3DE visualizer now checks the mapping's model products against the O3DE project by default. Without
  :attr:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEVisualizerCfg.o3de_project_path` (or
  ``ISAACLAB_O3DE_PROJECT_PATH``) it uses the project of the O3DE process listening on the bridge port, else the only
  ``IsaacLabO3DEProject*`` folder next to the checkout; several candidates without a running O3DE fail initialization,
  none logs a warning that nothing was checked. Turn the check off with
  :attr:`~isaaclab_o3de.visualizers.o3de_visualizer_cfg.O3DEVisualizerCfg.check_o3de_project` or
  ``ISAACLAB_O3DE_PROJECT_CHECK=0`` (``isaaclab-menu.ps1 -NoProjectCheck``); the menu passes the running (or
  ``-O3DEProjectPath``) project.
