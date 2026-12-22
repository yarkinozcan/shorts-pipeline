"""Viral-Shorts playbook (research -> stats -> LLM patterns -> markdown) and replay-heat clip scoring."""
from __future__ import annotations

import json

import pytest

from shorts_pipeline import main as cli
from shorts_pipeline.clipplan import build_clip_messages, generate_clip_plan, heat_between, sentence_heat
from shorts_pipeline.config import ClipsCfg, Config, NicheCfg
from shorts_pipeline.fakes import FakeLLM, fake_words, make_synthetic_source
from shorts_pipeline.pipeline import PipelineError, find_playbook
from shorts_pipeline.playbook import (ShortsResearcher, build_playbook, compute_stats, load_for_prompt,
                                      parse_vtt_opening)
from shorts_pipeline.transcribe import group_sentences


class FakeResp:
    def __init__(self, data):
        self.status_code, self._d, self.text = 200, data, json.dumps(data)

    def json(self):
        return self._d


class FakeSession:
    """search.list -> 8 ids; videos.list -> details (one is a 10-minute video that must be filtered out)."""

    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url.rsplit("/", 1)[-1], params))
        if url.endswith("/search"):
            return FakeResp({"items": [{"id": {"videoId": f"v{i}"}} for i in range(8)]})
        items = []
        for vid in params["id"].split(","):
            n = int(vid[1:])
            items.append({"id": vid, "snippet": {"title": f"Hoca neden böyle dedi? #{n} #futbol", "channelTitle": "C",
                                                 "publishedAt": "2026-06-01T00:00:00Z", "description": "#futbol"},
                          "statistics": {"viewCount": str(1_000_000 - n * 1000), "likeCount": "50000",
                                         "commentCount": "900"},
                          "contentDetails": {"duration": "PT10M" if n == 7 else f"PT{20 + n}S"}})
        return FakeResp({"items": items})


def test_research_filters_long_videos_and_sorts_by_views():
    s = ShortsResearcher("KEY", FakeSession()).research(["futbol yorum"], "TR", "tr", 365, 8)
    assert [x.video_id for x in s] == [f"v{i}" for i in range(7)]
    assert all(x.duration_s <= 180 for x in s)


def test_search_params_ask_for_short_videos_by_views():
    sess = FakeSession()
    ShortsResearcher("KEY", sess).search_ids("futbol", "TR", "tr", 30, 8)
    p = sess.calls[0][1]
    assert p["videoDuration"] == "short" and p["order"] == "viewCount" and p["regionCode"] == "TR"


def test_stats():
    s = ShortsResearcher("KEY", FakeSession()).research(["x"], None, None, 365, 8)
    st = compute_stats(s)
    assert st["count"] == 7 and st["titles_with_question_pct"] == 100 and "#futbol" in st["top_hashtags"]
    assert st["duration_s"]["median"] == 23.0


def test_vtt_opening_dedupes_and_stops_early():
    vtt = ("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nBu adam <c>neden</c> böyle\n\n"
           "00:00:01.500 --> 00:00:03.000\nBu adam neden böyle\n\n00:00:09.000 --> 00:00:10.000\ngeç")
    assert parse_vtt_opening(vtt) == "Bu adam neden böyle"


def test_build_playbook_writes_markdown_and_prompt_excludes_sources(tmp_path):
    path = build_playbook(FakeLLM(), ShortsResearcher("KEY", FakeSession()), tmp_path, "football",
                          "Türk futbol yorumu", ["futbol yorum"], "TR", "en", "English", 365, 8, captions=False)
    md = path.read_text(encoding="utf-8")
    assert "## Hook patterns" in md and "## Sources" in md and "youtube.com/shorts/v0" in md
    assert (tmp_path / "football.json").is_file()
    prompt = load_for_prompt(path)
    assert "Hook patterns" in prompt and "youtube.com/shorts" not in prompt


def test_too_few_shorts_is_an_error(tmp_path):
    class Empty(FakeSession):
        def get(self, url, params, timeout):
            return FakeResp({"items": []})
    with pytest.raises(RuntimeError, match="only 0 Shorts"):
        build_playbook(FakeLLM(), ShortsResearcher("K", Empty()), tmp_path, "x", "x", ["x"], None, "en", "English",
                       30, 5, False)


# ---------------- replay heat ----------------
HEAT = [{"start_time": float(i), "end_time": float(i + 1), "value": 1.0 if 110 <= i < 115 else 0.2}
        for i in range(200)]


def test_heat_between_scales_to_peak():
    assert heat_between(HEAT, 110, 115) == pytest.approx(1.0)
    assert heat_between(HEAT, 0, 10) == pytest.approx(0.2)
    assert heat_between(None, 0, 10) is None


def test_replay_heat_reranks_clips():
    sents = group_sentences(fake_words(10))  # clips: S0-S3 (~0-15 s) and S4-S7 (~15-30 s)
    offset = 100.0                            # the hot zone 110-115 s falls in the FIRST clip; make AI prefer the 2nd

    class PreferSecond(FakeLLM):
        def complete(self, messages, schema):
            plan = json.loads(super().complete(messages, schema))
            plan["clips"][0]["score"], plan["clips"][1]["score"] = 6, 8
            return json.dumps(plan)
    by_id = {s.id: s for s in sents}
    plan = generate_clip_plan(PreferSecond(), sents, ClipsCfg(heat_weight=0.6), "x", "Turkish",
                              heat=sentence_heat(sents, HEAT, offset),
                              heat_of_clip=lambda ids: heat_between(HEAT, offset + by_id[ids[0]].start,
                                                                    offset + by_id[ids[-1]].end))
    best = plan["clips"][0]
    assert best["sentence_ids"][0] == 0 and best["llm_score"] == 6 and best["replay_heat"] > 0.4
    assert best["score"] > plan["clips"][1]["score"]


def test_prompt_carries_playbook_and_replay():
    sents = group_sentences(fake_words(6))
    user = build_clip_messages(sents, ClipsCfg(), "spor", "Turkish", playbook="## Hook patterns\n- Soru ile aç",
                               heat=sentence_heat(sents, HEAT, 100.0))[1]["content"]
    assert "PLAYBOOK" in user and "Soru ile aç" in user and "replay=" in user


def test_find_playbook(tmp_path):
    cfg = Config(data_dir=tmp_path)
    assert find_playbook(cfg, NicheCfg(name="football")) is None
    (tmp_path / "playbooks").mkdir()
    (tmp_path / "playbooks" / "football.md").write_text("# pb", encoding="utf-8")
    assert find_playbook(cfg, NicheCfg(name="football")).name == "football.md"   # niche default
    cfg.clips.playbook = "missing"
    with pytest.raises(PipelineError, match="playbook not found"):
        find_playbook(cfg, NicheCfg(name="football"))


def test_try_uses_playbook_end_to_end(tmp_path, monkeypatch):
    src = make_synthetic_source(tmp_path / "talk.mp4", seconds=45.0, size="320x180")
    data = tmp_path / "data"
    (data / "playbooks").mkdir(parents=True)
    (data / "playbooks" / "football.md").write_text("# pb\n## Hook patterns\n- Soru ile aç\n", encoding="utf-8")
    monkeypatch.setenv("SHORTS_DATA_DIR", str(data))
    assert cli.main(["try", str(src), "--fake", "--small", "--playbook", "football"]) == 0
    plan = json.loads(next((data / "work").glob("try-*/clip_plan.json")).read_text(encoding="utf-8"))
    assert plan["playbook"].endswith("football.md")


def _pb(item="Kısa ve öz bir kanca ile aç", hooks=None):
    from shorts_pipeline.playbook import SECTIONS
    pb = {k: [f"{item} {i}" for i in range(6)] for k, _ in SECTIONS}
    if hooks:
        pb["example_hooks"] = hooks
    return pb


def test_playbook_validation_rejects_english_thin_and_copied():
    from shorts_pipeline.playbook import validate_playbook
    assert validate_playbook(_pb(), "tr", ["Başka bir başlık"]) == []
    assert any("not in Turkish" in e for e in validate_playbook(_pb("Open with a bold claim"), "tr"))
    thin = _pb(); thin["principles"] = ["tek madde için"]
    assert any("at least 4" in e for e in validate_playbook(thin, "tr"))
    copied = _pb(hooks=["Osimhen'i derinden kıran olay yaşandı! #gs"] + [f"Yeni kanca için {i}" for i in range(5)])
    errs = validate_playbook(copied, "tr", ["🚨 “Osimhen'i derinden kıran olay yaşandı!” #galatasaray #futbol"])
    assert any("copies a real title" in e for e in errs)
