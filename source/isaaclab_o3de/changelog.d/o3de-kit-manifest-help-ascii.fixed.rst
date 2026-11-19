* Fixed ``python -m isaaclab_o3de.scene_import.kit_manifest --help`` raising ``UnicodeEncodeError``
  when Windows redirects its output (cp1252): the help text, taken from the module docstring, is
  now ASCII.
