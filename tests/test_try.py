"""`try` command: one URL (allowlisted channels only) or one local file."""
from __future__ import annotations

import json
import types

import pytest

from shorts_pipeline import main as cli
from shorts_pipeline import trial
from shorts_pipeline.config import NicheCfg
from shorts_pipeline.fakes import make_synthetic_source
from shorts_pipeline.render import ffmpeg as ff
from shorts_pipeline.sources import Source, SourceRegistry


@pytest.mark.parametrize("url,vid", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://youtube.com/watch?feature=share&v=dQw4w9WgXcQ&t=10", "dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://example.com/watch?v=nothing", None),
])
def test_youtube_id(url, vid):
    assert trial.youtube_id(url) == vid


def _fake_ytdlp(monkeypatch, channel_id="UC_other"):
    info = {"channel_id": channel_id, "channel": "Some Channel", "title": "T", "duration": 600,
            "heatmap": [{"start_time": i * 6.0, "end_time": (i + 1) * 6.0, "value": 1.0 if i == 50 else 0.1}
                        for i in range(100)]}
    calls = []

    def run_cmd(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(stdout=json.dumps(info).encode())
    monkeypatch.setattr(trial.ff, "run_cmd", run_cmd)
    return calls


def test_url_from_non_allowlisted_channel_is_refused_before_download(monkeypatch):
    calls = _fake_ytdlp(monkeypatch)
    with pytest.raises(trial.TryError, match="not in sources.yaml"):
        trial.target_from_url("https://youtu.be/dQw4w9WgXcQ", SourceRegistry([]), None, NicheCfg(name="try"))
    assert len(calls) == 1 and "--skip-download" in calls[0]  # metadata only, nothing downloaded


def test_url_from_allowlisted_channel_uses_heatmap_peak(monkeypatch):
    _fake_ytdlp(monkeypatch, "UC_mine")
    reg = SourceRegistry([Source(channel_id="UC_mine", name="Mine", rights_basis="own",
                                 evidence="my own channel, verified", credit_text="Mine")])
    t = trial.target_from_url("https://youtu.be/dQw4w9WgXcQ", reg, None, NicheCfg(name="try"))
    assert t.candidate.channel_id == "UC_mine"
    assert t.window == (270.0, 360.0)  # peak at 300 s: 30 s before, 60 s after


def test_local_file_needs_evidence_for_permission(tmp_path):
    src = make_synthetic_source(tmp_path / "in.mp4", seconds=5.0, size="160x90")
    with pytest.raises(trial.TryError, match="needs --evidence"):
        trial.target_from_file(src, "permission", None, None, None, NicheCfg(name="try"))


def test_try_fake_on_local_file_end_to_end(tmp_path, monkeypatch):
    src = make_synthetic_source(tmp_path / "talk.mp4", seconds=60.0, size="320x180")
    monkeypatch.setenv("SHORTS_DATA_DIR", str(tmp_path / "data"))
    rc = cli.main(["try", str(src), "--fake", "--small", "--seed", "1", "--credit", "My Talk", "--format", "commentary"])
    assert rc == 0
    finals = list((tmp_path / "data" / "review").glob("try-*/final.mp4"))
    assert len(finals) == 1
    s = ff.stream_summary(finals[0])
    assert (s["video"]["width"], s["video"]["height"]) == (540, 960)
    assert 35.0 <= s["duration"] <= 56.0
