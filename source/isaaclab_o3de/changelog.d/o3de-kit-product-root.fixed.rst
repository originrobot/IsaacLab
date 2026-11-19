* Fixed the kit-manifest CLI's default ``product_root``: it is now
  ``assets/usdrouteb/<export folder>`` (``export_name``, else the manifest's folder or file stem)
  instead of ``<asset_id>``, which missed the franka, table, and DexCube products.
