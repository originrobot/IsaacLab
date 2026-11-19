* Changed the O3DE wire protocol to version 3 (frame layout unchanged from 2): the handshake
  request carries ``mapping_version``, the O3DE side answers with its own ``protocol_version``
  and ``mapping_versions`` and rejects a mismatch, and the client refuses a response without
  ``mapping_versions`` (an older gem that would silently drop every frame). ``load_scene`` now
  carries ``mapping_version``. The matching ``IsaacLabBridge`` gem must be rebuilt in step.
