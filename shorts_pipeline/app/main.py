"""Entry point: ``python -m shorts_pipeline.app`` / ``shorts-app``."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .api import Api, default_ui_dir
from .backend import ensure_desktop_shortcut, find_project_root, sync_dependencies

INSTALL_HINT = (
    "The app window needs the 'pywebview' package. Install it with:\n"
    "    pip install pywebview\n"
    "(or, from the project folder:  pip install -e \".[app]\")\n"
    "On Windows 11 it uses Microsoft Edge WebView2, which is already installed."
)


def _windowed() -> bool:
    """Started from the desktop shortcut with pythonw: there is no console to print to."""
    return sys.stdout is None or sys.stderr is None


def _setup_logging(data_dir: Path) -> None:
    import logging

    handlers: list = [logging.StreamHandler(sys.stderr)]  # app.log when started from the shortcut
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def _alert(text: str) -> None:
    """Show an error when there is no console (Windows message box); print otherwise."""
    if os.name == "nt" and _windowed():
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, "Shorts Pipeline", 0x10)
            return
        except Exception:  # noqa: BLE001
            pass
    print(text, file=sys.stderr)


def _early_log() -> None:
    """pythonw (desktop shortcut) has no console: send output to data/logs/app.log from the very first line, so
    a failed start is never silent. The shortcut starts the app in the project folder."""
    if not _windowed():
        return
    try:
        logs = Path.cwd() / "data" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        f = open(logs / "app.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stderr = f
        import datetime

        print(f"--- start {datetime.datetime.now():%Y-%m-%d %H:%M:%S} cwd={Path.cwd()} python={sys.executable}")
    except Exception:  # noqa: BLE001
        pass


def main(argv: list[str] | None = None) -> int:
    _early_log()
    try:
        return _main(argv)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - last resort: never vanish silently from a desktop shortcut
        import traceback

        traceback.print_exc()
        _alert(f"Shorts Pipeline could not start:\n\n{e}\n\nDetails: data\\logs\\app.log")
        return 1


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="shorts-app", description="Desktop app for the Shorts pipeline")
    ap.add_argument("--project", help="project folder (default: the folder that contains pyproject.toml)")
    ap.add_argument("--debug", action="store_true", help="enable the web inspector (right-click > Inspect)")
    ap.add_argument("--check", action="store_true", help="start the backend, print its URL and exit (no window)")
    args = ap.parse_args(argv)

    root = Path(args.project).resolve() if args.project else find_project_root()
    os.chdir(root)  # relative paths (config.yaml, data/) must match what the CLI sees
    api = Api(root, default_ui_dir())
    _setup_logging(api._data)
    import logging

    log = logging.getLogger("shorts_pipeline.app")
    if not args.check:
        try:  # an update that added a package: install it once, silently (code changes need nothing)
            if sync_dependencies(root, api._data) is False:
                log.warning("dependency install failed; run: pip install -e \".[app]\"")
        except Exception as e:  # noqa: BLE001
            log.warning("dependency check skipped: %s", e)
        try:
            ensure_desktop_shortcut(root, api._data, default_ui_dir())
        except Exception as e:  # noqa: BLE001
            log.warning("desktop shortcut not created: %s", e)
    if args.check:
        print(f"project: {root}\ndata:    {api._data}\nui:      {api._start_url}")
        api._close()
        return 0
    try:
        import webview  # lazy import: the rest of the backend works without it
    except ImportError:
        _alert(INSTALL_HINT)
        api._close()
        return 1
    window = webview.create_window("Shorts Pipeline", api._start_url, js_api=api, width=1360, height=900,
                                   min_size=(1000, 680), background_color="#0f1115")
    api._set_window(window)
    window.events.closed += api._close
    webview.start(debug=args.debug)
    api._close()
    return 0
