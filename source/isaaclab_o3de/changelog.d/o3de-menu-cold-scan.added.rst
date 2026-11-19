* Added an opt-in test of the launch menu's real cold preset scan (no cache; about 5 minutes on
  Windows): set ``ISAACLAB_O3DE_RUN_SLOW=1``. It checks that the scan runs, writes the cache with the
  full task registry, and that the next run is served from it.
