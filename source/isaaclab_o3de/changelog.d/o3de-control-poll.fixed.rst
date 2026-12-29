* Fixed the O3DE visualizer's per-step control poll sleeping on quiet steps: the poll now passes a
  zero budget and the control channel waits for readability with ``select``, so an idle channel
  costs microseconds instead of a 1 ms timeout that Windows rounds up to a ~15.6 ms tick.
