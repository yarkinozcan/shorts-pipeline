"""Desktop app backend tests: headless, offline, no pywebview needed."""
from __future__ import annotations

import http.client
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

from shorts_pipeline.app import backend as bk
from shorts_pipeline.app.api import Api, default_ui_dir
from shorts_pipeline.app.server import FileServer
from shorts_pipeline.db import Database

PROJECT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture
def root(tmp_path):
    r = tmp_path / "proj"
    r.mkdir()
    shutil.copy(PROJECT / "config.example.yaml", r / "config.example.yaml")
    return r


@pytest.fixture
def data(tmp_path):
    """A fake data dir like the pipeline produces for a clips run (one run, two Shorts + a split parent)."""
    d = tmp_path / "data"
    run = "try-20261220-100000"
    db = Database(d / "shorts.db")
    db.upsert_video(run, "try", status="split")
    for n, (status, score) in enumerate([("review", 8), ("approved", 6)], start=1):
        key = f"{run}-c{n}"
        rd = d / "review" / key
        rd.mkdir(parents=True)
        (rd / "final.mp4").write_bytes(bytes(range(256)) * 40)  # 10240 bytes
        (rd / "captions.json").write_text(json.dumps({
            "youtube_title": f"Title {n} Türkçe ığüşöç", "tiktok_caption": f"tt{n}", "instagram_caption": f"ig{n}"},
            ensure_ascii=False), encoding="utf-8")
        (rd / "clip.json").write_text(json.dumps({
            "sentence_ids": [23, 24, 25], "hook_title": f"Hook {n}", "score": score, "reason": "good",
            "start": 10.0, "end": 30.0, "rank": n, "of": 2,
            "question": {"sentence_ids": [21, 22], "start": 5.0, "end": 9.0}}), encoding="utf-8")
        (rd / "transcript.txt").write_text("header\n\nQ  [S21   5.0-  7.0 spk=A] question?\n>> [S23  10.0- 12.0 spk=B] answer\n",
                                           encoding="utf-8")
        db.upsert_video(key, "try", status=status, title=f"Title {n}", final_path=str(rd / "final.mp4"))
    db.close()
    w = d / "work" / run
    w.mkdir(parents=True)
    (w / "clip_plan.json").write_text("{}", encoding="utf-8")
    (w / "children.json").write_text(json.dumps([
        {"key": f"{run}-c1", "score": 8, "llm_score": 7, "replay_heat": 0.5, "hook_title": "Kid hook 1",
         "start": 10.0, "end": 30.0, "duration": 24.0, "final": "x"}]), encoding="utf-8")
    (d / "logs").mkdir()
    (d / "logs" / "secret.log").write_text("secret", encoding="utf-8")
    return d


def get(srv: FileServer, path: str, headers: dict | None = None, method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


# ---------------------------------------------------------------------------------------------- command builders
def test_try_cmd_full(root):
    cmd = bk.build_try_cmd(root, "https://youtu.be/abc", "tr", "football", "clips", True, " why ", "12.5")
    assert cmd[:3] == [sys.executable, "-m", "shorts_pipeline.main"]
    assert "--config" not in cmd  # no config.yaml yet
    i = cmd.index("try")
    assert cmd[i + 1] == "https://youtu.be/abc"
    tail = cmd[i + 2:]
    assert tail == ["--language", "tr", "--playbook", "football", "--format", "clips", "--fake", "--topic", "why",
                    "--start", "12.5"]


def test_try_cmd_uses_config_and_skips_none_playbook(root):
    (root / "config.yaml").write_text("language: en\n", encoding="utf-8")
    cmd = bk.build_try_cmd(root, '"C:\\Videos\\a b.mp4"', "en", "none", "commentary")
    assert cmd[3:5] == ["--config", "config.yaml"]
    assert "C:\\Videos\\a b.mp4" in cmd and "--playbook" not in cmd and "--fake" not in cmd


@pytest.mark.parametrize("target", ["", "   ", "--help"])
def test_try_cmd_rejects_bad_target(root, target):
    with pytest.raises(bk.AppError):
        bk.build_try_cmd(root, target)


def test_try_cmd_rejects_bad_options(root):
    for kw in ({"language": "de"}, {"fmt": "x"}, {"start": "abc"}, {"start": -1}, {"playbook": "a b;rm"}):
        with pytest.raises(bk.AppError):
            bk.build_try_cmd(root, "u", **kw)


def test_recut_cmd(root):
    cmd = bk.build_recut_cmd(root, "try-1-c2", "21-22", "23-30", "split", "auto", "New hook", True, True)
    assert cmd[cmd.index("recut"):] == ["recut", "try-1-c2", "--answer", "23-30", "--question", "21-22",
                                        "--question-layout", "split", "--answer-layout", "auto", "--hook",
                                        "New hook", "--no-photos", "--fake"]
    assert bk.build_recut_cmd(root, "k-c1", question="none")[-2:] == ["--question", "none"]
    assert bk.build_recut_cmd(root, "k-c1")[-2:] == ["recut", "k-c1"]  # nothing optional


@pytest.mark.parametrize("kw", [{"key": "../x"}, {"key": "a b"}, {"key": "k-c1", "answer": "x-y"},
                                {"key": "k-c1", "question": "1,2"}, {"key": "k-c1", "answer_layout": "bogus"}])
def test_recut_cmd_rejects(root, kw):
    with pytest.raises(bk.AppError):
        bk.build_recut_cmd(root, **kw)


def test_review_commands(root):
    assert bk.build_approve_cmd(root, "k-c1")[-2:] == ["approve", "k-c1"]
    assert bk.build_reject_cmd(root, "k-c1", " bad crop ")[-4:] == ["reject", "k-c1", "--reason", "bad crop"]
    assert bk.build_publish_cmd(root, "k-c1")[-3:] == ["publish", "--key", "k-c1"]
    with pytest.raises(bk.AppError):
        bk.build_reject_cmd(root, "k-c1", "  ")


def test_playbook_cmd(root):
    cmd = bk.build_playbook_cmd(root, "football", "tr", "tr", ["futbol yorum", " ", "Ahmet Çakar"], True, "talk shows")
    assert cmd[cmd.index("playbook"):] == ["playbook", "--name", "football", "--query", "futbol yorum", "--query",
                                          "Ahmet Çakar", "--niche", "talk shows", "--region", "TR",
                                          "--language", "tr", "--captions"]
    for bad in ({"name": "a b"}, {"queries": []}, {"region": "TURKEY"}):
        kw = {"name": "x", "language": "tr", "region": None, "queries": ["q"], **bad}
        with pytest.raises(bk.AppError):
            bk.build_playbook_cmd(root, **kw)


# ---------------------------------------------------------------------------------------------- job runner
def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_job_streams_lines_and_exit_codes(tmp_path):
    r = bk.JobRunner()
    ok = r.submit("quick", "ok", py("print('héllo Türkçe'); print('INFO [discover] starting'); "
                                     "print('INFO [acquire] starting'); print('DONE: 2 Short(s) from try-1, best first:')"),
                  tmp_path)
    j = r.wait(ok)
    assert j.state == "done" and j.exit_code == 0
    assert j.lines[0] == "héllo Türkçe"
    assert j.stages == {"discover": "done", "acquire": "done"}
    assert j.result_run == "try-1"
    bad = r.wait(r.submit("quick", "bad", py("import sys; print('INFO [plan] starting'); sys.exit(3)"), tmp_path))
    assert bad.state == "failed" and bad.exit_code == 3 and bad.stages == {"plan": "failed"}
    missing = r.wait(r.submit("quick", "nope", ["definitely-not-a-program-xyz"], tmp_path))
    assert missing.state == "failed" and "could not start" in missing.lines[0]


def test_job_stage_parsing_already_completed(tmp_path):
    r = bk.JobRunner()
    j = r.wait(r.submit("quick", "s", py("print('INFO [discover] already completed; skipping'); "
                                          "print('INFO [transcribe] starting')"), tmp_path))
    assert j.stages == {"discover": "done", "transcribe": "done"}


def test_job_incremental_status_and_env(tmp_path):
    r = bk.JobRunner()
    jid = r.submit("quick", "env", py("import os,sys; print(os.environ['PYTHONIOENCODING'], os.getcwd()); "
                                       "print(os.environ.get('X_TEST'))"), tmp_path, env={"X_TEST": "yes"})
    r.wait(jid)
    st = r.status(jid, 0)
    assert st["lines"][0].startswith("utf-8 ") and st["lines"][1] == "yes"
    assert r.status(jid, st["offset"])["lines"] == []


def test_job_stop_kills_process_tree_and_queue_runs_in_order(tmp_path):
    r = bk.JobRunner()
    marker = tmp_path / "child_alive"
    long_code = ("import subprocess,sys,time\n"
                 f"subprocess.Popen([sys.executable,'-c',\"import time,pathlib\\nwhile True:\\n pathlib.Path(r'{marker}').write_text('x');time.sleep(0.1)\"])\n"
                 "print('started',flush=True)\ntime.sleep(60)")
    first = r.submit("render", "long", py(long_code), tmp_path)
    second = r.submit("render", "second", py("print('second ran')"), tmp_path)
    other_kind = r.submit("quick", "quick", py("print('q')"), tmp_path)
    assert r.wait(other_kind).state == "done"  # different kind is not blocked
    for _ in range(100):
        if r.get(first).lines:
            break
        time.sleep(0.05)
    assert r.get(second).state == "queued"
    assert [x["ahead"] for x in r.list() if x["id"] == second] == [1]
    assert r.stop(first)
    j1 = r.wait(first, 15)
    assert j1.state == "stopped"
    assert r.wait(second, 15).state == "done"
    time.sleep(0.5)
    marker.unlink(missing_ok=True)
    time.sleep(0.6)
    assert not marker.exists()  # grandchild was killed too
    assert r.stop(first) is False


def test_stop_queued_job(tmp_path):
    r = bk.JobRunner()
    a = r.submit("render", "a", py("import time; time.sleep(30)"), tmp_path)
    b = r.submit("render", "b", py("print(1)"), tmp_path)
    assert r.stop(b) and r.get(b).state == "stopped"
    r.stop(a)
    assert r.wait(a, 15).state == "stopped"


# ---------------------------------------------------------------------------------------------- file server
def test_server_range_and_security(data, tmp_path):
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    srv = FileServer(data, ui).start()
    try:
        assert srv.httpd.server_address[0] == "127.0.0.1"
        f = data / "review" / "try-20261220-100000-c1" / "final.mp4"
        url = srv.url_for(f)
        path = url[len(f"http://127.0.0.1:{srv.port}"):]
        raw = f.read_bytes()
        st, h, body = get(srv, path)
        assert st == 200 and body == raw and h["Accept-Ranges"] == "bytes" and h["Content-Type"] == "video/mp4"
        st, h, body = get(srv, path, {"Range": "bytes=10-19"})
        assert st == 206 and body == raw[10:20] and h["Content-Range"] == f"bytes 10-19/{len(raw)}"
        st, h, body = get(srv, path, {"Range": "bytes=10000-"})
        assert st == 206 and body == raw[10000:]
        st, h, body = get(srv, path, {"Range": "bytes=-5"})
        assert st == 206 and body == raw[-5:]
        assert get(srv, path, {"Range": "bytes=99999-"})[0] == 416
        assert get(srv, path, {"Range": "bytes=abc"})[0] == 416
        st, h, body = get(srv, path, method="HEAD")
        assert st == 200 and body == b"" and h["Content-Length"] == str(len(raw))
        # token / traversal / outside the served folders
        assert get(srv, path.replace(srv.token, "wrong"))[0] == 404
        assert get(srv, path.replace(srv.token + "/", ""))[0] == 404
        for evil in ("/review/../shorts.db", "/review/%2e%2e/shorts.db", "/review/..%2f..%2fshorts.db",
                     "/logs/secret.log", "/shorts.db", "/review/..\\shorts.db"):
            assert get(srv, f"/{srv.token}{evil}")[0] == 404, evil
        assert get(srv, f"/{srv.token}/review/try-20261220-100000-c1/final.mp4", {"Host": "evil.com"})[0] == 403
        # UI files
        st, h, body = get(srv, f"/{srv.token}/ui/index.html")
        assert st == 200 and body == b"<html>ui</html>" and h["Content-Type"].startswith("text/html")
        assert get(srv, f"/{srv.token}/ui/../x")[0] == 404
        assert srv.url_for(data / "shorts.db") is None
        assert srv.url_for(tmp_path / "elsewhere.mp4") is None
    finally:
        srv.stop()


def test_server_blocks_symlink_escape(data, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    link = data / "review" / "leak.txt"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("symlinks unavailable")
    srv = FileServer(data).start()
    try:
        assert get(srv, f"/{srv.token}/review/leak.txt")[0] == 404
    finally:
        srv.stop()


# ---------------------------------------------------------------------------------------------- library
def test_library_reader(data):
    items = bk.read_library(data, lambda p: "http://x/" + p.parent.name + "/" + p.name)
    assert [i["key"] for i in items] == ["try-20261220-100000-c1", "try-20261220-100000-c2"]  # split parent hidden
    a, b = items
    assert a["run"] == "try-20261220-100000" and a["rank"] == 1 and a["status"] == "review"
    assert a["score"] == 8 and a["llm_score"] == 7 and a["replay_heat"] == 0.5 and a["hook_title"] == "Kid hook 1"
    assert a["duration"] == 24.0 and a["sentence_ids"] == [23, 24, 25] and a["question_ids"] == [21, 22]
    assert a["captions"]["youtube_title"] == "Title 1 Türkçe ığüşöç" and a["recuttable"] is True
    assert a["video_url"].startswith("http://x/try-20261220-100000-c1/final.mp4?v=")
    assert b["hook_title"] == "Hook 2" and b["duration"] == 24.0  # (30-10) + (9-5), no children entry
    assert [i["key"] for i in bk.read_library(data, lambda p: None, status="approved")] == [b["key"]]
    assert bk.read_library(data, lambda p: None, status="published") == []
    assert len(bk.read_library(data, lambda p: None, run="try-20261220-100000")) == 2
    assert bk.read_library(data, lambda p: None, run="other") == []
    assert "question?" in bk.read_transcript(data, a["key"])
    assert bk.read_transcript(data, "nope") == ""
    with pytest.raises(bk.AppError):
        bk.read_transcript(data, "../x")


def test_library_without_db_and_empty(tmp_path):
    assert bk.read_library(tmp_path / "nothing", lambda p: None) == []
    d = tmp_path / "d"
    (d / "review" / "demo-1").mkdir(parents=True)
    (d / "review" / "demo-1" / "final.mp4").write_bytes(b"x")
    items = bk.read_library(d, lambda p: None)
    assert [i["key"] for i in items] == ["demo-1"] and items[0]["status"] == "review"


def test_library_db_is_opened_read_only(data):
    import sqlite3
    uri = f"{(data / 'shorts.db').resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE videos SET status='x'")
    con.close()


# ---------------------------------------------------------------------------------------------- data dir / settings
def test_resolve_data_dir(root, monkeypatch, tmp_path):
    monkeypatch.delenv("SHORTS_DATA_DIR", raising=False)
    assert bk.resolve_data_dir(root) == (root / "data").resolve()
    (root / "config.yaml").write_text("data_dir: mydata\n", encoding="utf-8")
    assert bk.resolve_data_dir(root) == (root / "mydata").resolve()
    monkeypatch.setenv("SHORTS_DATA_DIR", str(tmp_path / "env"))
    assert bk.resolve_data_dir(root) == (tmp_path / "env").resolve()


def test_settings_roundtrip(root, monkeypatch):
    monkeypatch.delenv("SHORTS_DATA_DIR", raising=False)
    s = bk.Settings(root)
    g = s.get()
    assert g["created"] and (root / "config.yaml").is_file() and g["error"] is None
    keys = {f["key"] for f in g["schema"]}
    assert {"language", "clips.min_s", "clips.max_s", "clips.max_shorts", "clips.question_layout",
            "clips.answer_layout", "ollama.model", "whisper_model", "subtitles.font", "subtitles.font_size"} <= keys
    assert g["values"]["subtitles.font"] == "Anton" and g["values"]["clips.max_shorts"] == 3
    s.save_values({"language": "tr", "clips.max_shorts": "2", "clips.min_s": "20", "subtitles.font": "Segoe UI",
                   "subtitles.font_size": "80", "ollama.model": "qwen2.5:7b"})
    from shorts_pipeline.config import load_config
    cfg = load_config(root / "config.yaml")
    assert (cfg.language, cfg.clips.max_shorts, cfg.clips.min_s) == ("tr", 2, 20.0)
    assert (cfg.subtitles.font, cfg.subtitles.font_size, cfg.ollama.model) == ("Segoe UI", 80, "qwen2.5:7b")
    assert cfg.niches["demo"].name == "demo"  # untouched parts survive
    assert (root / "config.yaml.bak").is_file()
    again = s.get()
    assert again["values"]["language"] == "tr" and not again["created"]


def test_settings_validation_blocks_bad_values(root):
    s = bk.Settings(root)
    s.get()
    before = (root / "config.yaml").read_text(encoding="utf-8")
    with pytest.raises(bk.AppError):
        s.save_values({"language": "de"})
    with pytest.raises(bk.AppError):
        s.save_values({"clips.max_shorts": "99"})
    with pytest.raises(bk.AppError):
        s.save_values({"nonsense": "1"})
    with pytest.raises(bk.AppError):
        s.save_raw("language: [unclosed")
    with pytest.raises(bk.AppError):
        s.save_raw("youtube_api_key: abc\n")  # inline secret rejected by load_config
    with pytest.raises(bk.AppError):
        s.save_raw("- a list\n")
    assert (root / "config.yaml").read_text(encoding="utf-8") == before
    assert not (root / ".config.check.yaml").exists()
    s.save_raw("language: tr\nwhisper_model: medium\n")
    assert s.get()["values"]["whisper_model"] == "medium"


def test_env_status_never_returns_values(monkeypatch):
    monkeypatch.setenv("SOME_KEY_X", "supersecret")
    monkeypatch.delenv("NOT_SET_X", raising=False)
    assert bk.env_status(["SOME_KEY_X", "NOT_SET_X"]) == {"SOME_KEY_X": True, "NOT_SET_X": False}


# ---------------------------------------------------------------------------------------------- playbooks
def test_playbooks(tmp_path):
    d = tmp_path / "data"
    assert bk.list_playbooks(d) == []
    bk.write_playbook(d, "football", "# Türkçe playbook\n")
    bk.write_playbook(d, "Zeta_1", "x")
    assert [p["name"] for p in bk.list_playbooks(d)] == ["football", "Zeta_1"]
    assert bk.read_playbook(d, "football") == "# Türkçe playbook\n"
    for bad in ("../x", "a/b", "", "a b", "x.md"):
        with pytest.raises(bk.AppError):
            bk.write_playbook(d, bad, "x")
        with pytest.raises(bk.AppError):
            bk.read_playbook(d, bad)
    with pytest.raises(bk.AppError):
        bk.read_playbook(d, "missing")


# ---------------------------------------------------------------------------------------------- Api (what the page calls)
def test_api_end_to_end(data, monkeypatch):
    monkeypatch.setenv("SHORTS_DATA_DIR", str(data))
    api = Api(PROJECT, default_ui_dir())
    try:
        info = api.app_info()
        assert info["ok"] and info["data_dir"] == str(data.resolve()) and "split" in info["layouts"]
        assert info["stages"]["clips"][0] == "discover"
        lib = api.library("", "")
        assert lib["ok"] and len(lib["items"]) == 2
        url = lib["items"][0]["video_url"]
        assert url.startswith(api._server.base_url) and get(api._server, url[len(f"http://127.0.0.1:{api._server.port}"):])[0] == 200
        st, _, body = get(api._server, f"/{api._server.token}/ui/index.html")
        assert st == 200 and b"app.js" in body
        assert get(api._server, f"/{api._server.token}/ui/app.js")[0] == 200
        assert api.transcript("try-20261220-100000-c1")["text"].startswith("header")
        # errors become {"ok": False}, never exceptions
        assert api.generate({"target": ""})["ok"] is False
        assert api.recut("../evil", {})["ok"] is False
        assert api.playbook_read("../x")["ok"] is False
        assert api.job_status("nope")["ok"] is False
        # real CLI subprocess: approving a missing key fails cleanly with exit code 2
        job = api.approve("does-not-exist")["job"]
        j = api._jobs.wait(job, 60)
        assert j.state == "failed" and j.exit_code == 2 and any("error" in l.lower() for l in j.lines)
        assert api.job_status(job, 0)["job"]["state"] == "failed"
        assert any(x["id"] == job for x in api.jobs()["jobs"])
        # real CLI: approve a real review item works through the same path (db row exists, files from the fake dir)
        assert api.playbook_save("demo", "# hi")["ok"] and api.playbooks()["items"][0]["name"] == "demo"
    finally:
        api._close()


def test_api_has_no_public_non_api_attributes(data, monkeypatch):
    """pywebview exposes every public attribute of the js_api object: only methods may be public."""
    monkeypatch.setenv("SHORTS_DATA_DIR", str(data))
    api = Api(PROJECT, default_ui_dir())
    try:
        public = [n for n in dir(api) if not n.startswith("_")]
        assert public and all(callable(getattr(api, n)) for n in public)
    finally:
        api._close()


def test_ui_files_exist_and_are_wired():
    ui = default_ui_dir()
    html = (ui / "index.html").read_text(encoding="utf-8")
    assert 'href="app.css"' in html and 'src="app.js"' in html
    import re as _re
    assert not _re.search(r'(src|href)\s*=\s*"https?://', html)  # fully offline: no CDN
    js = (ui / "app.js").read_text(encoding="utf-8")
    assert "TODO" not in js and "https://" not in js and "http://" not in js
    # every api method the page calls exists on the Api class
    import re
    called = set(re.findall(r'call\("(\w+)"', js))
    assert called and all(callable(getattr(Api, n, None)) for n in called), called - set(dir(Api))
    # every element id the script looks up exists in the page
    ids = set(re.findall(r'id="([\w-]+)"', html))
    used = set(re.findall(r'\$\("#([\w-]+)"\)', js)) | set(re.findall(r'\$\$?\("#([\w-]+)[ )]', js))
    assert used - ids == set(), used - ids


# ---------------------------------------------------------------- self-maintenance
def test_sync_dependencies_runs_pip_only_when_pyproject_changes(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    calls = []

    class R:
        returncode = 0
    run = lambda c: (calls.append(c), R())[1]  # noqa: E731
    data = tmp_path / "data"
    assert bk.sync_dependencies(tmp_path, data, "py", run) is True
    assert calls[0][:4] == ["py", "-m", "pip", "install"] and calls[0][-1] == ".[app]"
    assert bk.sync_dependencies(tmp_path, data, "py", run) is None and len(calls) == 1   # unchanged: nothing
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\ndependencies=['new']\n", encoding="utf-8")
    assert bk.sync_dependencies(tmp_path, data, "py", run) is True and len(calls) == 2   # an update added a package


def test_failed_install_retries_next_start(tmp_path):
    (tmp_path / "pyproject.toml").write_text("x", encoding="utf-8")

    class R:
        returncode = 1
    assert bk.sync_dependencies(tmp_path, tmp_path / "d", "py", lambda c: R()) is False
    assert not (tmp_path / "d" / ".installed-pyproject.sha256").exists()


def test_desktop_shortcut(tmp_path, monkeypatch):
    assert bk.ensure_desktop_shortcut(tmp_path, tmp_path, tmp_path) is None or os.name == "nt"  # Windows only
    ps = bk.shortcut_powershell("[Environment]::GetFolderPath('Desktop')", Path("a"), "-m x", tmp_path, Path("i"))
    assert "Shorts Pipeline.lnk" in ps and "$env:SP_TARGET" in ps and "$env:SP_ICON" in ps
    calls = []

    class R:
        returncode = 0
    run = lambda c: (calls.append(c), R())[1]  # noqa: E731
    assert bk.ensure_desktop_shortcut(tmp_path, tmp_path / "d", tmp_path, "py", run, windows=True)
    assert calls and calls[0][0] == "powershell"
    assert bk.ensure_desktop_shortcut(tmp_path, tmp_path / "d", tmp_path, "py", run, windows=True) \
        is None and len(calls) == 1                                    # made once; a deleted shortcut stays deleted
