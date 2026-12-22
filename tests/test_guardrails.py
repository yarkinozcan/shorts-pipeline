"""Regression guards for the non-negotiable rules and for CLI/dry-run behaviour."""
import re
from pathlib import Path

import pytest

from shorts_pipeline.main import main
from shorts_pipeline.render import ffmpeg as ff

PKG = Path(__file__).parent.parent / "shorts_pipeline"

FORBIDDEN = [r"playwright", r"selenium", r"pyppeteer", r"webdriver", r"asetrate", r"rubberband", r"atempo", r"pitch",
             r"warm[-_ ]?up", r"shell\s*=\s*True", r"os\.system", r"phash|imagehash|frame[-_ ]?hash",
             r"duckduckgo", r"google_images|googleimages", r"mimic", r"stagger"]


def test_no_forbidden_features_in_source():
    text = {p: p.read_text(encoding="utf-8") for p in PKG.rglob("*.py")}
    hits = [(p.name, pat) for p, t in text.items() for pat in FORBIDDEN if re.search(pat, t, re.IGNORECASE)]
    assert hits == []


def test_every_subprocess_goes_through_the_wrapper():
    # Pipeline code shells out only via render/ffmpeg.py. The desktop app's job runner is the one other place:
    # it launches the pipeline CLI itself (list args, no shell; checked in tests/test_app.py).
    allowed = {PKG / "render" / "ffmpeg.py", PKG / "app" / "backend.py"}
    for p in PKG.rglob("*.py"):
        if p in allowed:
            continue
        assert "subprocess" not in p.read_text(encoding="utf-8"), p.name


def test_dry_run_cli_end_to_end(tmp_path, capsys):
    rc = main(["run", "--niche", "demo", "--dry-run", "--small", "--data-dir", str(tmp_path / "d"), "--seed", "1",
               "--format", "commentary"])
    out = capsys.readouterr().out
    assert rc == 0 and "DONE:" in out
    key = re.search(r"DONE: (\S+)", out).group(1)
    review = tmp_path / "d" / "review" / key
    assert (review / "final.mp4").is_file() and (review / "index.html").is_file()
    assert 35 <= ff.stream_summary(review / "final.mp4")["duration"] <= 55
    # nothing was published or approved by the run itself
    assert not (tmp_path / "d" / "packets").exists()
    assert main(["--config", str(tmp_path / "missing.yaml"), "status"]) == 2
