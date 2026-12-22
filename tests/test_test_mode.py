"""Test mode: any channel may be used for a private test, but such Shorts can never be approved or published."""
import json
import types

import pytest

from shorts_pipeline import trial
from shorts_pipeline.config import NicheCfg
from shorts_pipeline.publish import NotApprovedError, check_gate
from shorts_pipeline.review import ReviewError, approve, is_test_only
from shorts_pipeline.sources import Source, SourceRegistry

INFO = {"channel_id": "UCtest123", "channel": "Some Channel", "duration": 600, "title": "t", "view_count": 5}
URL = "https://www.youtube.com/watch?v=abcdefghijk"


@pytest.fixture
def fake_ytdlp(monkeypatch):
    monkeypatch.setattr(trial.ff, "run_cmd", lambda *a, **k: types.SimpleNamespace(stdout=json.dumps(INFO).encode()))


def test_unlisted_channel_refused_without_test_mode(fake_ytdlp):
    with pytest.raises(trial.TryError, match="test mode"):
        trial.target_from_url(URL, SourceRegistry([]), None, NicheCfg(name="try"))


def test_test_mode_accepts_and_marks_test_only(fake_ytdlp):
    t = trial.target_from_url(URL, SourceRegistry([]), None, NicheCfg(name="try"), test_mode=True)
    src = t.sources.require("UCtest123")
    assert src.rights_basis == "test_only" and "never be approved" in src.evidence


def test_listed_channel_keeps_its_real_rights(fake_ytdlp):
    real = Source(channel_id="UCtest123", name="x", rights_basis="own", evidence="my own channel ok", credit_text="x")
    t = trial.target_from_url(URL, SourceRegistry([real]), None, NicheCfg(name="try"), test_mode=True)
    assert t.sources.require("UCtest123").rights_basis == "own"


def _review(tmp_path, basis):
    d = tmp_path / "k1"
    d.mkdir()
    (d / "licenses.json").write_text(json.dumps({"clip_sources": [{"rights_basis": basis}]}))
    (d / "final.mp4").write_bytes(b"x")
    return tmp_path


class _DB:
    def get_video(self, key):
        return {"status": "review", "niche": "try"}

    def get_approval(self, key):  # pretend a stale approval exists
        return {"status": "approved", "final_sha256": None, "edited_captions": '{"a": 1}'}


def test_test_only_cannot_be_approved_or_published(tmp_path):
    root = _review(tmp_path, "test_only")
    assert is_test_only(root, "k1")
    with pytest.raises(ReviewError, match="test mode"):
        approve(_DB(), root, "k1")
    with pytest.raises(NotApprovedError, match="test mode"):
        check_gate(_DB(), root, "k1")


def test_real_source_not_flagged(tmp_path):
    assert not is_test_only(_review(tmp_path, "own"), "k1")
