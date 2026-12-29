* Fixed Kamino solver construction against the pinned Newton 1.9 package, which still
  exports ``DVISolverConfig`` and ``dynamics_solver="dvi"``. ``KaminoDVISolverCfg`` now
  accepts either that API or the later SCC rename.
