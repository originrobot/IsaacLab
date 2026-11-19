* Fixed generated terrain differing between the kit export and the live run: Isaac Lab's
  sub-terrains draw from NumPy's global random state, so only the environment seed pins them. Kit
  v2.3 exports with a fixed seed (default 42) and records it with a float32-points fingerprint of the
  terrain mesh; scene mappings carry it as ``terrain`` on the static object, and the O3DE visualizer
  refuses to mirror a live terrain that does not match, naming the ``--seed`` / ``env.seed`` to run with.
