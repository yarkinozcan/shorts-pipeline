"""The object pywebview exposes to the page (``window.pywebview.api``). Every method returns a JSON-able dict
``{"ok": True, ...}`` or ``{"ok": False, "error": "..."}``; the page never sees a Python traceback."""
from __future__ import annotations

import functools
import logging
import os
import sys
from pathlib import Path

from . import backend as bk
from .server import FileServer

log = logging.getLogger("shorts_pipeline.app")


def _safe(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        try:
            res = fn(self, *a, **kw)
            return res if isinstance(res, dict) else {"ok": True, "result": res}
        except bk.AppError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001 - never leak a traceback into the page
            log.exception("api call %s failed", fn.__name__)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return wrapper


class Api:
    """Public methods = callable from JS. Everything else starts with an underscore (pywebview skips those)."""

    def __init__(self, root: Path, ui_dir: Path):
        self._root = Path(root)
        self._data = bk.resolve_data_dir(self._root)
        self._data.mkdir(parents=True, exist_ok=True)
        self._server = FileServer(self._data, ui_dir).start()
        self._jobs = bk.JobRunner()
        self._settings = bk.Settings(self._root)
        self._window = None

    # ---- lifecycle (underscore: not exposed)
    def _set_window(self, window) -> None:
        self._window = window

    def _close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._jobs.stop_all()
        self._server.stop()

    @property
    def _start_url(self) -> str:
        return self._server.base_url + "/ui/index.html"

    # ---- info
    @_safe
    def app_info(self):
        from ..config import load_config  # noqa: F401  (imported lazily: pydantic only)
        cfg_name, test_mode = None, False
        try:
            cfg = load_config(self._root / "config.yaml" if (self._root / "config.yaml").is_file() else None)
            key_env = cfg.youtube_api_key_env
            cfg_name = cfg.language
            test_mode = cfg.test_mode
        except Exception:  # noqa: BLE001
            key_env = "YOUTUBE_API_KEY"
        return {"ok": True, "data_dir": str(self._data), "project_dir": str(self._root),
                "playbooks": [p["name"] for p in bk.list_playbooks(self._data)],
                "youtube_key_env": key_env, "youtube_key_set": bk.env_status([key_env])[key_env],
                "default_language": cfg_name or "en", "layouts": bk._layout_choices(),
                "stages": bk.STAGES, "platform": sys.platform, "has_config": (self._root / "config.yaml").is_file(),
                "test_mode": test_mode}

    @_safe
    def browse_video(self):
        import webview  # lazy: only when the real window exists
        if self._window is None:
            raise bk.AppError("File dialog is only available inside the app window.")
        dialog = getattr(getattr(webview, "FileDialog", None), "OPEN", None) or webview.OPEN_DIALOG
        res = self._window.create_file_dialog(
            dialog, allow_multiple=False,
            file_types=("Video files (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.m4v)", "All files (*.*)"))
        return {"ok": True, "path": res[0] if res else None}

    # ---- jobs
    def _submit(self, kind, label, argv, fmt="clips", meta=None):
        return self._jobs.submit(kind, label, argv, self._root, fmt=fmt, meta=meta)

    @_safe
    def generate(self, opts):
        opts = opts or {}
        fmt = opts.get("format") or "clips"
        argv = bk.build_try_cmd(self._root, opts.get("target", ""), opts.get("language"), opts.get("playbook"),
                                fmt, bool(opts.get("fake")), opts.get("topic"), opts.get("start"),
                                test_mode=bool(opts.get("test_mode")))
        target = opts["target"].strip().strip('"')
        label = "Generate: " + (target if len(target) < 60 else target[:57] + "...")
        return {"ok": True, "job": self._submit("render", label, argv, fmt, {"type": "generate"})}

    @_safe
    def recut(self, key, opts):
        opts = opts or {}
        argv = bk.build_recut_cmd(self._root, key, opts.get("question"), opts.get("answer"),
                                  opts.get("question_layout") or None, opts.get("answer_layout") or None,
                                  opts.get("hook"), bool(opts.get("no_photos")), bool(opts.get("fake")))
        return {"ok": True, "job": self._submit("render", f"Re-cut {key}", argv, meta={"type": "recut", "key": key})}

    @_safe
    def approve(self, key):
        return {"ok": True, "job": self._submit("quick", f"Approve {key}", bk.build_approve_cmd(self._root, key),
                                                meta={"type": "approve", "key": key})}

    @_safe
    def reject(self, key, reason):
        return {"ok": True, "job": self._submit("quick", f"Reject {key}", bk.build_reject_cmd(self._root, key, reason),
                                                meta={"type": "reject", "key": key})}

    @_safe
    def publish(self, key):
        return {"ok": True, "job": self._submit("quick", f"Publish {key}", bk.build_publish_cmd(self._root, key),
                                                meta={"type": "publish", "key": key})}

    @_safe
    def job_status(self, job_id, offset=0):
        st = self._jobs.status(job_id, int(offset or 0))
        if st is None:
            raise bk.AppError("unknown job")
        return {"ok": True, "job": st}

    @_safe
    def jobs(self):
        return {"ok": True, "jobs": self._jobs.list()}

    @_safe
    def stop_job(self, job_id):
        return {"ok": self._jobs.stop(job_id)}

    # ---- library
    @_safe
    def library(self, status=None, run=None):
        items = bk.read_library(self._data, self._server.url_for, status or None, run or None)
        return {"ok": True, "items": items}

    @_safe
    def transcript(self, key):
        return {"ok": True, "text": bk.read_transcript(self._data, key)}

    @_safe
    def open_folder(self, what="data"):
        if what == "data":
            p = self._data
        elif what == "project":
            p = self._root
        else:
            p = self._data / "review" / bk._check_key(what)
        bk.open_in_file_manager(p)
        return {"ok": True}

    # ---- playbooks
    @_safe
    def playbooks(self):
        return {"ok": True, "items": bk.list_playbooks(self._data)}

    @_safe
    def playbook_read(self, name):
        return {"ok": True, "text": bk.read_playbook(self._data, name)}

    @_safe
    def playbook_save(self, name, text):
        bk.write_playbook(self._data, name, text)
        return {"ok": True}

    @_safe
    def playbook_build(self, opts):
        o = opts or {}
        argv = bk.build_playbook_cmd(self._root, o.get("name", ""), o.get("language"), o.get("region"),
                                     o.get("queries") or [], bool(o.get("captions")), o.get("niche"),
                                     o.get("hashtags") or [], o.get("recent"), o.get("study"))
        return {"ok": True, "job": self._submit("playbook", f"Playbook {o.get('name')}", argv,
                                                meta={"type": "playbook", "name": o.get("name")})}

    # ---- settings
    @_safe
    def settings_get(self):
        res = self._settings.get()
        res["ok"] = True
        res["data_dir"] = str(self._data)
        env = bk.env_status(["YOUTUBE_API_KEY"])
        try:
            from ..config import load_config
            name = load_config(self._root / "config.yaml" if res["exists"] else None).youtube_api_key_env
            env = bk.env_status([name])
        except Exception:  # noqa: BLE001
            pass
        res["env"] = env
        return res

    @_safe
    def settings_save(self, values):
        self._settings.save_values(values or {})
        return {"ok": True}

    @_safe
    def set_test_mode(self, on):
        self._settings.save_values({"test_mode": bool(on)})
        return {"ok": True, "test_mode": bool(on)}

    @_safe
    def settings_save_raw(self, text):
        self._settings.save_raw(text or "")
        return {"ok": True}


def default_ui_dir() -> Path:
    return Path(__file__).resolve().parent / "ui"
