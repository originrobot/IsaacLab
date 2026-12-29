* Aligned remaining per-task O3DE sky and light gaps: DistantLight world
  direction now drives the Sun entity rotation, dome and directional
  effective intensity (``intensity * 2 ** exposure``) map onto IBL/sky EV
  and Sun intensity, mapped HDR skies and continuous untextured dome colors
  are accepted, and renderer/visualizer re-read stage lights after reset
  when the fingerprint changes.
