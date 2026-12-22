# Shorts Pipeline desktop app

A window for everything you used to type: paste a link, press **Generate**, watch progress, browse the Shorts,
re-cut / approve / reject / publish. It runs the normal pipeline commands for you and nothing is reachable from
other computers (it only listens on `127.0.0.1`, with a random port and a random secret in every URL).

## Start it (Windows 11)

**Easiest:** double-click `scripts\Shorts Pipeline.bat` (it finds your `.venv` in the project folder or one folder
above, installs the small window component `pywebview` the first time, then opens the app).
If the window closes with an error, the black console stays open so you can read it.

**Desktop icon (optional):** once, in a terminal inside the project folder with the venv active:
```
python scripts\make_shortcut.py
```
**From a terminal:**
```
.\.venv\Scripts\activate        (or ..\.venv\Scripts\activate)
pip install -e ".[app]"         (one time; or: pip install pywebview)
python -m shorts_pipeline.app   (or: shorts-app)
```
Linux/macOS: `pip install pywebview` then `python -m shorts_pipeline.app` (Linux also needs GTK or Qt for pywebview).

## The four tabs
1. **Clip generator** - link or *Browse...* for a file, language, playbook, format, test mode. Advanced: topic,
   start second. Runs `try ...`. Stages light up as they run; *System log* shows the raw output; *Stop* ends it.
2. **Library / Review** - all Shorts, filter by status. Each card: preview, `CLIP n - VIRAL x/10`, titles/captions with
   Copy buttons, **Re-cut...** (transcript with Q / >> markers, click lines to fill the ranges; layouts auto, speaker,
   stack, split, wide), **Approve**, **Reject** (asks why), **Open folder**, **Publish** (only after approving; makes the
   manual posting packet unless API publishing is enabled in `config.yaml`).
3. **Playbooks** - view/edit `data/playbooks/*.md`; *Build a new playbook* runs `playbook ...` (needs the YouTube API key
   and Ollama).
4. **Settings** - common `config.yaml` options (created from `config.example.yaml` the first time), a raw YAML editor,
   where the data folder is, and whether `YOUTUBE_API_KEY` is set (never its value). Saves are checked with the
   pipeline's own config loader first and the old file is kept as `config.yaml.bak`.

A **Jobs** box in the corner shows everything running or queued (one render at a time; the rest wait).

## Notes
- Layout names `auto` and `split` are offered everywhere; `config.yaml` only accepts a layout once the pipeline's
  config model knows it (a clear error is shown otherwise).
- Closing the window stops running jobs.
- Backend code is plain Python in `shorts_pipeline/app/` (`backend.py`, `server.py`, `api.py`); tests are in
  `tests/test_app.py` and need neither pywebview nor a display.
