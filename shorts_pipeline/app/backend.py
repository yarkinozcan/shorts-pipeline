"""Plain-Python backend of the desktop app: command builders, job runner, library reader, settings, playbooks.

Nothing here imports pywebview or the pipeline's heavy modules. Pipeline work always happens in a subprocess of
the real CLI (``python -m shorts_pipeline.main ...``).
"""
from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import yaml

KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
LAYOUTS = ["auto", "speaker", "stack", "split", "wide"]
STAGES = {
    "clips": ["discover", "acquire", "transcribe", "speakers", "plan", "clips"],
    "commentary": ["discover", "acquire", "transcribe", "script", "assets", "render", "review"],
}
STAGE_RE = re.compile(r"\[(\w+)\] (starting|already completed|failed)")
DONE_RE = re.compile(r"DONE: \d+ Short\(s\) from ([A-Za-z0-9_.-]+)")
DONE1_RE = re.compile(r"^DONE: ([A-Za-z0-9_.-]+)\s*$")


class AppError(ValueError):
    """User-facing error (shown in the UI as-is)."""


# --------------------------------------------------------------------------------------------- project paths
def find_project_root(start: Path | None = None) -> Path:
    """The folder that holds pyproject.toml (the app's working directory, like the CLI's)."""
    here = Path(start) if start else Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").is_file() and (p / "shorts_pipeline").is_dir():
            return p
    return Path.cwd()


def config_path(root: Path) -> Path:
    return Path(root) / "config.yaml"


def resolve_data_dir(root: Path) -> Path:
    """Same rule as the CLI: $SHORTS_DATA_DIR, else config.yaml's data_dir, else <root>/data."""
    root = Path(root)
    env = os.environ.get("SHORTS_DATA_DIR")
    if env:
        p = Path(env)
        return (p if p.is_absolute() else root / p).resolve()
    cp = config_path(root)
    if cp.is_file():
        try:
            from ..config import load_config
            return Path(load_config(cp).data_dir).resolve()
        except Exception:  # noqa: BLE001 - a broken config must not stop the app opening
            pass
    return (root / "data").resolve()


# --------------------------------------------------------------------------------------------- CLI command builders
def cli_base(root: Path) -> list[str]:
    cmd = [sys.executable, "-m", "shorts_pipeline.main"]
    if config_path(root).is_file():
        cmd += ["--config", "config.yaml"]
    return cmd


def _check_key(key: str) -> str:
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise AppError(f"invalid Short key: {key!r}")
    return key


def build_try_cmd(root: Path, target: str, language: str | None = None, playbook: str | None = None,
                  fmt: str | None = None, fake: bool = False, topic: str | None = None,
                  start: float | str | None = None, test_mode: bool = False) -> list[str]:
    target = (target or "").strip().strip('"')
    if not target:
        raise AppError("Paste a YouTube URL or choose a video file first.")
    if target.startswith("-"):
        raise AppError("That does not look like a URL or a file path.")
    cmd = cli_base(root) + ["try", target]
    if language:
        if language not in ("tr", "en"):
            raise AppError("language must be tr or en")
        cmd += ["--language", language]
    if playbook and playbook != "none":
        if not NAME_RE.match(playbook):
            raise AppError("invalid playbook name")
        cmd += ["--playbook", playbook]
    if fmt:
        if fmt not in ("clips", "commentary"):
            raise AppError("format must be clips or commentary")
        cmd += ["--format", fmt]
    if fake:
        cmd.append("--fake")
    if test_mode:
        cmd.append("--test-mode")
    if topic and topic.strip():
        cmd += ["--topic", topic.strip()]
    if start not in (None, ""):
        try:
            s = float(start)
        except (TypeError, ValueError):
            raise AppError("Start second must be a number") from None
        if s < 0:
            raise AppError("Start second must be 0 or more")
        cmd += ["--start", f"{s:g}"]
    return cmd


def build_recut_cmd(root: Path, key: str, question: str | None = None, answer: str | None = None,
                    question_layout: str | None = None, answer_layout: str | None = None,
                    hook: str | None = None, no_photos: bool = False, fake: bool = False) -> list[str]:
    cmd = cli_base(root) + ["recut", _check_key(key)]
    rng = re.compile(r"^[sS]?\d+(-[sS]?\d+)?$")
    if answer and answer.strip():
        if not rng.match(answer.strip()):
            raise AppError("Answer range must look like 23-30")
        cmd += ["--answer", answer.strip()]
    if question and question.strip():
        q = question.strip()
        if q.lower() not in ("none", "-", "0") and not rng.match(q):
            raise AppError("Question range must look like 21-22 (or 'none')")
        cmd += ["--question", q]
    for flag, val in (("--question-layout", question_layout), ("--answer-layout", answer_layout)):
        if val:
            if val not in LAYOUTS:
                raise AppError(f"unknown layout {val!r}")
            cmd += [flag, val]
    if hook and hook.strip():
        cmd += ["--hook", hook.strip()]
    if no_photos:
        cmd.append("--no-photos")
    if fake:
        cmd.append("--fake")
    return cmd


def build_approve_cmd(root: Path, key: str) -> list[str]:
    return cli_base(root) + ["approve", _check_key(key)]


def build_reject_cmd(root: Path, key: str, reason: str) -> list[str]:
    if not (reason or "").strip():
        raise AppError("Please give a reason for rejecting.")
    return cli_base(root) + ["reject", _check_key(key), "--reason", reason.strip()]


def build_publish_cmd(root: Path, key: str) -> list[str]:
    return cli_base(root) + ["publish", "--key", _check_key(key)]


def build_playbook_cmd(root: Path, name: str, language: str | None, region: str | None, queries: list[str],
                       captions: bool = False, niche: str | None = None, hashtags: list[str] | None = None,
                       recent: int | str | None = 0, study: int | str | None = 0) -> list[str]:
    if not NAME_RE.match(name or ""):
        raise AppError("Playbook name: letters, digits, - and _ only (max 40).")
    queries = [q.strip() for q in queries if q and q.strip()]
    tags = [t.strip() for t in (hashtags or []) if t and t.strip()]
    if not queries and not tags:
        raise AppError("Add at least one hashtag or search query.")
    cmd = cli_base(root) + ["playbook", "--name", name]
    for q in queries:
        cmd += ["--query", q]
    for t in tags:
        if t.startswith("-") or len(t) > 300:
            raise AppError(f"That does not look like a hashtag: {t[:40]}")
        cmd += ["--hashtag", t]
    for flag, val, hi in (("--recent", recent, 50), ("--study", study, 100)):
        try:
            n = int(float(val or 0))
        except (TypeError, ValueError) as e:
            raise AppError(f"{flag[2:]} must be a number") from e
        if not 0 <= n <= hi:
            raise AppError(f"{flag[2:]} must be between 0 and {hi}")
        if n:
            cmd += [flag, str(n)]
    if niche and niche.strip():
        cmd += ["--niche", niche.strip()]
    if region and region.strip():
        if not re.fullmatch(r"[A-Za-z]{2}", region.strip()):
            raise AppError("Region is a 2-letter code like TR or US.")
        cmd += ["--region", region.strip().upper()]
    if language:
        if language not in ("tr", "en"):
            raise AppError("language must be tr or en")
        cmd += ["--language", language]
    if captions:
        cmd.append("--captions")
    return cmd


# --------------------------------------------------------------------------------------------- job runner
def kill_tree(proc: subprocess.Popen) -> None:
    """Terminate a process and everything it started."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=15)
        except Exception:  # noqa: BLE001
            proc.kill()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class Job:
    def __init__(self, job_id: str, kind: str, label: str, argv: list[str], cwd: Path, env: dict[str, str],
                 fmt: str = "clips", meta: dict | None = None):
        self.id, self.kind, self.label, self.argv, self.cwd, self.env = job_id, kind, label, argv, cwd, env
        self.state = "queued"  # queued | running | done | failed | stopped
        self.exit_code: int | None = None
        self.lines: list[str] = []
        self.stages: dict[str, str] = {}  # stage -> running | done | failed
        self.stage_order = STAGES.get(fmt, STAGES["clips"])
        self.result_run: str | None = None
        self.meta = meta or {}
        self.created = time.time()
        self.started: float | None = None
        self.ended: float | None = None
        self.proc: subprocess.Popen | None = None
        self.stop_requested = False
        self.lock = threading.Lock()

    def feed(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)
            if len(self.lines) > 20000:
                del self.lines[:5000]
                self.meta["log_trimmed"] = self.meta.get("log_trimmed", 0) + 5000
        m = STAGE_RE.search(line)
        if m:
            stage, what = m.groups()
            with self.lock:
                if what == "starting":
                    for s, v in self.stages.items():
                        if v == "running":
                            self.stages[s] = "done"
                    self.stages[stage] = "running"
                elif what == "already completed":
                    self.stages[stage] = "done"
                else:
                    self.stages[stage] = "failed"
        m = DONE_RE.search(line) or DONE1_RE.search(line)
        if m:
            self.result_run = m.group(1)

    def snapshot(self, offset: int = 0) -> dict[str, Any]:
        with self.lock:
            trimmed = self.meta.get("log_trimmed", 0)
            idx = max(offset - trimmed, 0)
            return {
                "id": self.id, "kind": self.kind, "label": self.label, "state": self.state,
                "exit_code": self.exit_code, "stages": dict(self.stages), "stage_order": self.stage_order,
                "lines": self.lines[idx:], "offset": trimmed + len(self.lines), "result_run": self.result_run,
                "meta": {k: v for k, v in self.meta.items() if k != "log_trimmed"},
                "created": self.created, "started": self.started, "ended": self.ended,
            }


class JobRunner:
    """Runs subprocess jobs in threads; one at a time per kind, the rest wait in a queue."""

    def __init__(self, on_finish: Callable[[Job], None] | None = None):
        self._jobs: dict[str, Job] = {}
        self._queues: dict[str, deque[Job]] = {}
        self._workers: set[str] = set()
        self._mu = threading.Lock()
        self._n = 0
        self.on_finish = on_finish

    def submit(self, kind: str, label: str, argv: list[str], cwd: Path, env: dict[str, str] | None = None,
               fmt: str = "clips", meta: dict | None = None) -> str:
        full_env = dict(os.environ)
        full_env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
        full_env.update(env or {})
        with self._mu:
            self._n += 1
            job = Job(f"j{self._n}", kind, label, list(argv), Path(cwd), full_env, fmt, meta)
            self._jobs[job.id] = job
            self._queues.setdefault(kind, deque()).append(job)
            if kind not in self._workers:
                self._workers.add(kind)
                threading.Thread(target=self._worker, args=(kind,), name=f"job-{kind}", daemon=True).start()
        return job.id

    def _worker(self, kind: str) -> None:
        while True:
            with self._mu:
                q = self._queues[kind]
                if not q:
                    self._workers.discard(kind)
                    return
                job = q.popleft()
            if job.stop_requested:
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        job.state, job.started = "running", time.time()
        kw: dict[str, Any] = {}
        if os.name == "nt":
            kw["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        else:
            kw["start_new_session"] = True
        try:
            job.proc = subprocess.Popen(job.argv, cwd=str(job.cwd), env=job.env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", bufsize=1, **kw)
        except OSError as e:
            job.feed(f"could not start: {e}")
            job.state, job.exit_code, job.ended = "failed", -1, time.time()
            self._finished(job)
            return
        if job.stop_requested:
            kill_tree(job.proc)
        assert job.proc.stdout is not None
        for raw in job.proc.stdout:
            line = raw.rstrip("\r\n")
            if line.strip():
                job.feed(line)
        job.exit_code = job.proc.wait()
        job.ended = time.time()
        with job.lock:
            if job.stop_requested:
                job.state = "stopped"
            elif job.exit_code == 0:
                job.state = "done"
                for s, v in job.stages.items():
                    if v == "running":
                        job.stages[s] = "done"
            else:
                job.state = "failed"
                for s, v in job.stages.items():
                    if v == "running":
                        job.stages[s] = "failed"
        self._finished(job)

    def _finished(self, job: Job) -> None:
        if self.on_finish:
            try:
                self.on_finish(job)
            except Exception:  # noqa: BLE001
                pass

    # ---- queries / control
    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def status(self, job_id: str, offset: int = 0) -> dict | None:
        j = self._jobs.get(job_id)
        return j.snapshot(offset) if j else None

    def list(self, limit: int = 30) -> list[dict]:
        jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:limit]
        out = []
        for j in jobs:
            s = j.snapshot(10 ** 9)  # no lines
            ahead = 0
            if j.state == "queued":
                q = list(self._queues.get(j.kind, ()))
                busy = any(x.state == "running" and x.kind == j.kind for x in self._jobs.values())
                ahead = (q.index(j) if j in q else 0) + (1 if busy else 0)
            s["ahead"] = ahead
            out.append(s)
        return out

    def stop(self, job_id: str) -> bool:
        j = self._jobs.get(job_id)
        if not j or j.state not in ("queued", "running"):
            return False
        j.stop_requested = True
        if j.state == "queued":
            with self._mu:
                q = self._queues.get(j.kind)
                if q and j in q:
                    q.remove(j)
            j.state, j.ended = "stopped", time.time()
            self._finished(j)
        elif j.proc is not None:
            kill_tree(j.proc)
        return True

    def stop_all(self) -> None:
        for j in list(self._jobs.values()):
            self.stop(j.id)

    def wait(self, job_id: str, timeout: float = 60) -> Job:
        j = self._jobs[job_id]
        end = time.time() + timeout
        while j.state in ("queued", "running") and time.time() < end:
            time.sleep(0.02)
        return j


# --------------------------------------------------------------------------------------------- library
def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_of(key: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(.+)-c(\d+)", key)
    return (m.group(1), int(m.group(2))) if m else (key, None)


def _db_rows(data_dir: Path) -> list[dict] | None:
    db = data_dir / "shorts.db"
    if not db.is_file():
        return None
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute("SELECT * FROM videos")]
        finally:
            con.close()
    except sqlite3.Error:
        return None


def read_library(data_dir: Path, url_for: Callable[[Path], str | None], status: str | None = None,
                 run: str | None = None) -> list[dict]:
    """All Shorts that have a video in review/, newest first. ``status``: review|approved|rejected|published."""
    from ..review import is_test_only
    data_dir = Path(data_dir)
    review = data_dir / "review"
    rows = _db_rows(data_dir)
    if rows is None:  # no database: show whatever is in review/
        rows = []
        if review.is_dir():
            for d in review.iterdir():
                if d.is_dir() and (d / "final.mp4").is_file():
                    rows.append({"video_key": d.name, "niche": "", "status": "review", "title": d.name,
                                 "created_at": d.stat().st_mtime})
    children_cache: dict[str, dict[str, dict]] = {}
    out = []
    for r in rows:
        key = r["video_key"]
        if r["status"] in ("split", "running", "failed"):
            continue
        d = review / key
        final = d / "final.mp4"
        if not final.is_file():
            continue
        parent, rank = _run_of(key)
        if run and key != run and parent != run:
            continue
        if status and r["status"] != status:
            continue
        if parent not in children_cache:
            kids = _read_json(data_dir / "work" / parent / "children.json")
            children_cache[parent] = {k.get("key"): k for k in kids} if isinstance(kids, list) else {}
        kid = children_cache[parent].get(key, {})
        clip = _read_json(d / "clip.json") or {}
        caps = _read_json(d / "captions.json") or {}
        q = clip.get("question") or {}
        q_ids = kid.get("question_ids") or q.get("sentence_ids") or clip.get("question_ids") or []
        a_ids = kid.get("sentence_ids") or clip.get("sentence_ids") or []
        start, end = clip.get("start", kid.get("start")), clip.get("end", kid.get("end"))
        duration = kid.get("duration")
        if duration is None and start is not None and end is not None:
            duration = float(end) - float(start)
            if q and q.get("start") is not None and q.get("end") is not None:
                duration += float(q["end"]) - float(q["start"])
        mtime = int(final.stat().st_mtime)
        base = url_for(final)
        out.append({
            "key": key, "run": parent, "rank": clip.get("rank", rank), "of": clip.get("of"),
            "status": r["status"], "niche": r.get("niche"), "created_at": r.get("created_at") or 0,
            "title": r.get("title") or caps.get("youtube_title") or key,
            "video_url": f"{base}?v={mtime}" if base else None,
            "score": kid.get("score", clip.get("score")), "llm_score": kid.get("llm_score", clip.get("llm_score")),
            "replay_heat": kid.get("replay_heat", clip.get("replay_heat")),
            "hook_title": kid.get("hook_title") or clip.get("hook_title") or "",
            "reason": kid.get("reason") or clip.get("reason") or "",
            "sentence_ids": a_ids, "question_ids": q_ids, "start": start, "end": end, "duration": duration,
            "question_layout": clip.get("question_layout"), "answer_layout": clip.get("answer_layout"),
            "captions": {k: caps.get(k) for k in ("youtube_title", "youtube_description", "tiktok_caption",
                                                  "instagram_caption") if caps.get(k)},
            "test_only": is_test_only(data_dir / "review", key),
            "recuttable": (data_dir / "work" / parent / "clip_plan.json").is_file() and rank is not None,
            "folder": str(d),
        })
    newest: dict[str, float] = {}
    for s_ in out:  # newest run first; inside a run, best (rank 1) first
        newest[s_["run"]] = max(newest.get(s_["run"], 0), s_["created_at"] or 0)
    out.sort(key=lambda s_: (-newest[s_["run"]], s_["run"], s_["rank"] or 0))
    return out


def read_transcript(data_dir: Path, key: str) -> str:
    p = Path(data_dir) / "review" / _check_key(key) / "transcript.txt"
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# --------------------------------------------------------------------------------------------- playbooks
def list_playbooks(data_dir: Path) -> list[dict]:
    d = Path(data_dir) / "playbooks"
    if not d.is_dir():
        return []
    return [{"name": p.stem, "size": p.stat().st_size, "modified": p.stat().st_mtime}
            for p in sorted(d.glob("*.md"), key=lambda p: p.stem.lower())]


def _playbook_path(data_dir: Path, name: str) -> Path:
    if not NAME_RE.match(name or ""):
        raise AppError("Playbook name: letters, digits, - and _ only.")
    return Path(data_dir) / "playbooks" / f"{name}.md"


def read_playbook(data_dir: Path, name: str) -> str:
    p = _playbook_path(data_dir, name)
    if not p.is_file():
        raise AppError(f"playbook {name!r} not found")
    return p.read_text(encoding="utf-8", errors="replace")


def write_playbook(data_dir: Path, name: str, text: str) -> None:
    p = _playbook_path(data_dir, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------------------------- settings
def _layout_choices() -> list[str]:
    out = list(LAYOUTS)
    try:
        from typing import get_args

        from ..config import ClipsCfg
        for v in get_args(ClipsCfg.model_fields["question_layout"].annotation):
            if v not in out:
                out.append(v)
    except Exception:  # noqa: BLE001
        pass
    return out


def settings_schema(effective: dict) -> list[dict]:
    """Form fields for the common settings. Subtitle fields are discovered from the config model itself."""
    layouts = _layout_choices()
    f: list[dict] = [
        {"key": "language", "label": "Language", "type": "select", "options": ["en", "tr"], "group": "General"},
        {"key": "format", "label": "Format", "type": "select", "options": ["clips", "commentary"],
         "group": "General"},
        {"key": "test_mode", "label": "Any channel (testing)", "type": "bool", "group": "General",
         "help": "skip the sources.yaml allowlist; those Shorts are marked TEST and can never be approved or published"},
        {"key": "whisper_model", "label": "Whisper model", "type": "text", "group": "General",
         "help": "large-v3 (best), large-v3-turbo or medium if you have little VRAM"},
        {"key": "ollama.model", "label": "Ollama model", "type": "text", "group": "General"},
        {"key": "clips.min_s", "label": "Shortest Short (s)", "type": "number", "group": "Clips"},
        {"key": "clips.max_s", "label": "Longest Short (s)", "type": "number", "group": "Clips"},
        {"key": "clips.max_shorts", "label": "Max Shorts per video", "type": "int", "group": "Clips"},
        {"key": "clips.question_layout", "label": "Question layout", "type": "select", "options": layouts,
         "group": "Clips"},
        {"key": "clips.answer_layout", "label": "Answer layout", "type": "select", "options": layouts,
         "group": "Clips"},
    ]
    for k, v in (effective.get("subtitles") or {}).items():
        t = "bool" if isinstance(v, bool) else "int" if isinstance(v, int) else "number" if isinstance(v, float) \
            else "text"
        f.append({"key": f"subtitles.{k}", "label": k.replace("_", " ").capitalize(), "type": t,
                  "group": "Subtitles"})
    return f


def _get_path(d: dict, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def _set_path(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    for part in parts[:-1]:
        nxt = d.get(part)
        if not isinstance(nxt, dict):
            nxt = d[part] = {}
        d = nxt
    d[parts[-1]] = value


def validate_config_text(root: Path, text: str) -> None:
    """Load ``text`` with the real config loader (in the config's own folder so relative paths behave)."""
    from ..config import ConfigError, load_config
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as e:
        raise AppError(f"This is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise AppError("The config must be a YAML mapping (key: value lines).")
    tmp = Path(root) / ".config.check.yaml"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    try:
        load_config(tmp)
    except ConfigError as e:
        raise AppError(str(e)) from e
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


class Settings:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = config_path(self.root)
        self.example = self.root / "config.example.yaml"

    def ensure(self) -> bool:
        """Create config.yaml from config.example.yaml when missing. Returns True when it was created."""
        if self.path.is_file() or not self.example.is_file():
            return False
        self.path.write_text(self.example.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        return True

    def _effective(self) -> dict:
        from ..config import load_config
        cfg = load_config(self.path if self.path.is_file() else None)
        return json.loads(cfg.model_dump_json())

    def get(self) -> dict:
        created = self.ensure()
        raw = self.path.read_text(encoding="utf-8") if self.path.is_file() else ""
        error, eff = None, {}
        try:
            eff = self._effective()
        except Exception as e:  # noqa: BLE001
            error = str(e)
        schema = settings_schema(eff)
        values = {f["key"]: _get_path(eff, f["key"]) for f in schema} if eff else {}
        return {"exists": self.path.is_file(), "created": created, "path": str(self.path), "raw": raw,
                "schema": schema, "values": values, "error": error}

    def _write(self, text: str) -> None:
        validate_config_text(self.root, text)
        if self.path.is_file():
            self.path.with_suffix(".yaml.bak").write_text(self.path.read_text(encoding="utf-8"),
                                                          encoding="utf-8", newline="\n")
        tmp = self.path.with_suffix(".yaml.tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, self.path)

    def save_values(self, values: dict[str, Any]) -> None:
        """Apply form values on top of the file (only keys whose value differs from the effective value)."""
        self.ensure()
        raw_text = self.path.read_text(encoding="utf-8") if self.path.is_file() else ""
        try:
            raw = yaml.safe_load(raw_text) or {}
        except yaml.YAMLError as e:
            raise AppError(f"config.yaml is not valid YAML; fix it in the raw editor first ({e})") from e
        eff = self._effective()
        schema = {f["key"]: f for f in settings_schema(eff)}
        for key, val in values.items():
            f = schema.get(key)
            if f is None:
                raise AppError(f"unknown setting {key}")
            if f["type"] == "int":
                val = int(float(val))
            elif f["type"] == "number":
                val = float(val)
            elif f["type"] == "bool":
                val = bool(val)
            else:
                val = str(val)
            cur = _get_path(eff, key)
            if val == cur and _get_path(raw, key) is None:
                continue
            _set_path(raw, key, val)
        self._write(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))

    def save_raw(self, text: str) -> None:
        self._write(text)


def env_status(names: list[str]) -> dict[str, bool]:
    """Whether each environment variable is set (never its value)."""
    return {n: bool(os.environ.get(n)) for n in names}


def open_in_file_manager(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        raise AppError(f"{path} does not exist yet")
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- self-maintenance (Windows desktop app)
def _no_window() -> dict:
    """subprocess kwargs that keep a console window from flashing up on Windows."""
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}


def sync_dependencies(root: Path, data_dir: Path, python: str | None = None, runner=None) -> bool | None:
    """Updates land straight in the project folder, so code changes are live on the next start. When an update
    also changes pyproject.toml (a new package), reinstall the project into the venv once, silently.
    Returns None when nothing was needed, True/False for the install result."""
    pp = Path(root) / "pyproject.toml"
    if not pp.is_file():
        return None
    import hashlib

    digest = hashlib.sha256(pp.read_bytes()).hexdigest()
    marker = Path(data_dir) / ".installed-pyproject.sha256"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == digest:
        return None
    cmd = [python or sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-e", ".[app]"]
    run = runner or (lambda c: subprocess.run(c, cwd=str(root), capture_output=True, text=True, encoding="utf-8",
                                              errors="replace", **_no_window()))
    res = run(cmd)
    ok = getattr(res, "returncode", 1) == 0
    if ok:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(digest, encoding="utf-8")
    return ok


def gui_python(python: str | None = None) -> Path:
    """pythonw.exe next to python.exe (no console window); python itself elsewhere."""
    exe = Path(python or sys.executable)
    w = exe.with_name("pythonw.exe")
    return w if os.name == "nt" and w.is_file() else exe


def shortcut_powershell(link_dir_expr: str, target: Path, args: str, workdir: Path, icon: Path) -> str:
    """PowerShell that writes '<Desktop>\\Shorts Pipeline.lnk' (paths passed via env vars, no quoting issues)."""
    return ("$d=" + link_dir_expr + ";"
            "$s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Shorts Pipeline.lnk'));"
            "$s.TargetPath=$env:SP_TARGET;$s.Arguments=$env:SP_ARGS;$s.WorkingDirectory=$env:SP_DIR;"
            "$s.IconLocation=$env:SP_ICON;$s.Description='Shorts Pipeline';$s.Save()")


def ensure_desktop_shortcut(root: Path, data_dir: Path, ui_dir: Path, python: str | None = None,
                            runner=None, force: bool = False, windows: bool | None = None) -> bool | None:
    """Windows: put a 'Shorts Pipeline' shortcut on the Desktop (once; if the user deletes it, it stays deleted
    unless ``force``). It opens the app with pythonw (no console) from the project folder, so every update to
    the project is picked up the next time it is opened. Returns None when nothing was done."""
    marker = Path(data_dir) / ".desktop-shortcut-created"
    windows = os.name == "nt" if windows is None else windows
    done = marker.is_file() and marker.read_text(encoding="utf-8", errors="replace").strip() == "native"
    if not windows or (done and not force):
        return None
    env = dict(os.environ, SP_TARGET=str(gui_python(python)), SP_ARGS="-m shorts_pipeline.app",
               SP_DIR=str(root), SP_ICON=str(Path(ui_dir) / "icon.ico"))
    ps = shortcut_powershell("[Environment]::GetFolderPath('Desktop')", gui_python(python),
                             "-m shorts_pipeline.app", Path(root), Path(ui_dir) / "icon.ico")
    run = runner or (lambda c: subprocess.run(c, env=env, capture_output=True, text=True, **_no_window()))
    res = run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps])
    ok = getattr(res, "returncode", 1) == 0
    if ok:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("native\n", encoding="utf-8")  # made by Windows itself (WScript.Shell)
    return ok
