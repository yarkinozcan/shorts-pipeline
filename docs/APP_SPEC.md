# Desktop app spec (shorts_pipeline.app)

A local desktop app (Windows first, Linux/macOS should also work) that drives the existing pipeline so the user
never types commands. It must not expose anything to the network: no server reachable from other machines.

## Tech (fixed)
- **pywebview** (>=5; on Windows it uses Edge WebView2) showing a single-page UI written in plain
  **HTML + CSS + vanilla JS** (no npm, no build step, no CDN: everything ships inside the package so it works
  offline). Files: `shorts_pipeline/app/ui/index.html`, `app.css`, `app.js`.
- Python ↔ JS via pywebview's `js_api` (a Python class whose methods JS calls with `window.pywebview.api.x()`).
- Videos/images are served to the page by a tiny **stdlib HTTP server bound to 127.0.0.1 on a random free port**
  (with HTTP Range support so `<video>` can seek), serving ONLY the data dir (review/, work/) read-only, with
  a random URL token prefix so other local programs can't guess paths. Refuse paths outside the data dir.
- Pipeline actions run as **subprocesses of the existing CLI** (`sys.executable -m shorts_pipeline.main ...`),
  never by importing pipeline internals into the UI thread. Stream stdout/stderr lines to the UI live
  (job log panel). One job at a time per kind is fine; show a queue if a second is started.
- Entry points: `python -m shorts_pipeline.app` and console script `shorts-app` (add to pyproject
  `[project.scripts]` and an optional dependency group `app = ["pywebview>=5"]`). Also a
  `make_shortcut` helper / `scripts/Shorts Pipeline.bat` that activates `..\.venv` (the user's venv is one folder
  ABOVE the project: `C:\Users\USER\Desktop\code\shorts-pipeline\.venv`, project in `...\shorts-pipeline\shorts-pipeline`)
  and launches the app, so the user can double-click it. Make the .bat find the venv in either `.venv` or `..\.venv`.

## Look
Dark theme like the user's reference (OpenShorts-style dashboard): near-black background (#0f1115/#15181e cards),
thin borders, orange accent (#ff8a1f) for primary buttons, monospace small-caps labels for meta
(e.g. `CLIP 3  ·  VIRAL 65/99`), rounded cards, left sidebar with numbered sections. Clean, modern, readable.

Sidebar sections:
1. **Clip generator** (home): URL/file input (paste a YouTube URL, or Browse… for a local video file), options:
   language (tr/en), playbook (dropdown of `data/playbooks/*.md`, plus "none"), format (clips/commentary),
   "fake/test mode" checkbox, advanced: topic, start second. **Generate** button → runs
   `try <target> [--language] [--playbook] [--format] [--fake] [--topic] [--start]`. While running: a "live
   analysis" panel with the stage list (discover, acquire, transcribe, speakers, plan, clips) lighting up
   from the log lines (`[stage] starting` / `already completed`), plus a collapsible system log.
   When done: the **generated shorts** grid for that run.
2. **Library / Review**: all Shorts from `data/review/*/` (newest first), filter by status
   (review / approved / rejected / published). Uses `python -m shorts_pipeline.main status` output or reads
   the SQLite DB `data/shorts.db` read-only (table `videos`: video_key, niche, status, title, final_path, ...).
3. **Playbooks**: list `data/playbooks/*.md`, view/edit the markdown in a textarea and save; "Build new
   playbook" form → `playbook --name --language --region --query (repeatable) [--captions]`.
4. **Settings**: edit `config.yaml` (create from `config.example.yaml` if missing) for the common fields
   (language, clips.min_s, clips.max_s, clips.max_shorts, clips.question_layout, clips.answer_layout,
   subtitles.* fields, ollama.model, whisper_model) with a raw YAML editor fallback; validate by loading it
   with `shorts_pipeline.config.load_config` before saving. Show where the data dir is; button to open it in
   Explorer. Read the YouTube API key env var presence (never show the key).

## Short card (grid item)
Each Short card shows: vertical `<video controls>` preview (final.mp4), `CLIP n · VIRAL score/10`
(from `data/work/<run>/children.json` or `data/review/<key>/clip.json`: fields score, llm_score, replay_heat,
hook_title, reason, sentence_ids, question_ids, start, end, duration), duration, status chip, the YouTube
title and TikTok/IG caption from `captions.json` with copy buttons, and actions:
- **Re-cut…** opens a dialog showing `transcript.txt` (full numbered transcript with `Q`/`>>` markers and
  `spk=` labels) with inputs for question range, answer range, question layout, answer layout, hook text;
  runs `recut <key> [--question] [--answer] [--question-layout] [--answer-layout] [--hook]`; then reloads
  the card (bust the video cache with a query param).
  Layout choices: `auto`, `speaker`, `stack`, `split`, `wide` (the CLI is getting `split` and `auto`;
  pass through whatever is chosen).
- **Approve** (`approve <key>`), **Reject** (asks reason, `reject <key> --reason`), **Open folder**,
  **Publish** (`publish --key <key>`, disabled unless approved; manual packet by default).

## Data locations
Data dir = `SHORTS_DATA_DIR` env or `data_dir` from config (default `data` relative to the project folder). The
app's working directory must be the project folder (where `pyproject.toml` is) so relative paths match the CLI.
Pass `--config config.yaml` to every CLI call when that file exists.

## Robustness
- Never block the UI thread; jobs in threads; JS polls `api.job_status(id)` (or uses `evaluate_js` pushes).
- Kill a running job from the UI (Stop button) — terminate the process tree.
- Windows paths and non-ASCII (Turkish) text everywhere: always UTF-8 (`PYTHONIOENCODING=utf-8`,
  `encoding="utf-8", errors="replace"` on pipes).
- No new network calls in the app itself.

## Tests (must run headless, offline, no pywebview installed)
Keep the backend in plain modules (`app/backend.py`: job runner, library reader, settings read/write,
recut/approve command builders; `app/server.py`: the file server) and test them in `tests/test_app.py`:
command lines built correctly, job runner streams + exit codes (use a tiny python -c subprocess), file server
serves files with Range and refuses `..` traversal and wrong tokens, library reader parses a fake data dir,
settings round-trip. `pywebview` is imported only inside the function that opens the window.

## Do not change
Do not modify files outside `shorts_pipeline/app/`, `tests/test_app.py`, `scripts/`, `pyproject.toml`
(only add the `app` extra + `shorts-app` script) and a new `APP_README.md`. Another engineer is changing the
render/subtitle/layout code at the same time.
