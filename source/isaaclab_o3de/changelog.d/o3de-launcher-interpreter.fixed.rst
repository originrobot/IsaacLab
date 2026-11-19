* Fixed ``isaaclab.bat -p`` (and ``isaaclab.sh -p``) without an activated venv importing another checkout's
  sources: the launchers checked the sources with the Python that runs the CLI (the system Python), while the CLI
  ran the script with the repo-local ``.venv``. They now ask the CLI which interpreter it will use and check with
  that one.
