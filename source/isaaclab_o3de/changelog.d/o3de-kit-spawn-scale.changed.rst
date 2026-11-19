* Changed the kit-manifest assembly to take a robot's root scale from the scene manifest: a robot
  named like a ``scene.articulations[]`` entry gets its ``spawn_scale`` when it is set
  (``--root-scale`` / ``KitAsset.root_scale`` still override it, with a warning). A non-uniform or
  malformed ``spawn_scale``, or one set on an articulation no robot is named after, is rejected.
