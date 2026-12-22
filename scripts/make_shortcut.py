"""(Re)create the "Shorts Pipeline" shortcut on the Windows Desktop.

The app creates it by itself the first time it starts; run this only if you deleted it and want it back:
    python scripts/make_shortcut.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shorts_pipeline.app.api import default_ui_dir  # noqa: E402
from shorts_pipeline.app.backend import ensure_desktop_shortcut, find_project_root, resolve_data_dir  # noqa: E402

if __name__ == "__main__":
    root = find_project_root()
    ok = ensure_desktop_shortcut(root, resolve_data_dir(root), default_ui_dir(), force=True)
    print("Desktop shortcut created." if ok else "Shortcuts are only made on Windows." if ok is None else
          "Could not create the shortcut.")
    sys.exit(0 if ok is not False else 1)
