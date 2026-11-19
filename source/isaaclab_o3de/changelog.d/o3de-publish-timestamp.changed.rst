* Changed the O3DE state-frame protocol to version 2: the header's trailing ``pad`` word now carries
  ``publish_time_ms``, the publisher's wall-clock stamp, so the O3DE side can report
  publish-to-apply latency. The matching ``IsaacLabBridge`` gem must be rebuilt in step.
