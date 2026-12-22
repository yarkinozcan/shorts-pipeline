"""Cut study: subtitles -> alignment -> measurements; learned length; finishing the speaker's thought."""
import json
import random

from shorts_pipeline import cutstudy as cs
from shorts_pipeline.clipplan import _finish_thought, target_len
from shorts_pipeline.config import ClipsCfg
from shorts_pipeline.pipeline import learned_clips_cfg
from shorts_pipeline.playbook import ShortInfo, build_playbook, hashtag_query, load_length
from shorts_pipeline.transcribe import Sentence

random.seed(3)
VOCAB = [f"kelime{n}" for n in range(400)]


def words(n, t0=0.0, step=0.35, pause_at=()):
    out, t = [], t0
    for k in range(n):
        w = random.choice(VOCAB)
        out.append((t, w, w))
        t += step + (1.5 if k in pause_at else 0)
    return out


def json3(ws):
    return {"events": [{"tStartMs": int(ws[0][0] * 1000), "dDurationMs": 2000,
                        "segs": [{"utf8": w[2], "tOffsetMs": int((w[0] - ws[0][0]) * 1000)} for w in ws]}]}


def test_parse_json3_word_times_and_turkish_norm():
    data = {"events": [{"tStartMs": 1000, "dDurationMs": 900, "segs": [{"utf8": "İSTANBUL'da"}, {"utf8": " maç",
                                                                                            "tOffsetMs": 500}]},
                       {"tStartMs": 1900, "segs": [{"utf8": "\n"}]}]}
    ws = cs.parse_json3(data)
    assert [(round(t, 2), n) for t, n, _ in ws] == [(1.0, "istanbulda"), (1.5, "maç")]


def _shift(ws, src_slice, t0):
    base = src_slice[0][0]
    return [(t0 + t - base, n, o) for t, n, o in src_slice]


def test_align_continuous_clip():
    src = words(600, pause_at=(199,))
    short = _shift(None, src[200:300], 0.0)
    pieces = cs.merge_pieces(cs.align(short, src))
    assert len(pieces) == 1 and abs(pieces[0].src_start - src[200][0]) < 0.01
    r = cs.measure(short, src, cs.align(short, src), "tr", cs.CutResult("s", "t", 1, 35.0))
    assert r.jump_cuts == 0 and r.starts_at_pause and not r.question_first


def test_align_question_then_jump_to_answer():
    src = words(900)
    q = [(t, n, o) for t, n, o in src[100:115]]
    q[-1] = (q[-1][0], "mi", "mi?")
    src[114] = q[-1]
    short = _shift(None, q, 0.0) + _shift(None, src[300:380], 6.0)
    r = cs.measure(short, src, cs.align(short, src), "tr", cs.CutResult("s", "t", 1, 40.0))
    assert r.jump_cuts == 1 and r.question_first and not r.reordered


def test_unrelated_video_does_not_match():
    assert sum(p.i1 - p.i0 + 1 for p in cs.align(words(80), words(500))) / 80 < cs.MIN_COVERAGE


class FakeFetch:
    def __init__(self, videos, search=()):
        self.videos, self.search_hits = videos, list(search)

    def video(self, vid):
        return self.videos.get(vid, ({}, []))

    def search(self, q, n=6):
        return self.search_hits

    def channel_uploads(self, cid, n=12):
        return []


def test_study_short_finds_source_via_description_link():
    src = words(700)
    short = _shift(None, src[50:150], 0.0)
    f = FakeFetch({"SHORT000001": ({"id": "SHORT000001", "description": "full: https://youtu.be/LONG0000001"}, short),
                   "LONG0000001": ({"duration": 1800, "title": "Full show"}, src)})
    r = cs.study_short(f, "SHORT000001", "title", 10, 35.0, "tr")
    assert r.source_id == "LONG0000001" and r.coverage > 0.9
    s = cs.summarize([r, cs.CutResult("x", "y", 1, 20.0)])
    assert s["matched"] == 1 and s["studied"] == 2 and "source just before" in cs.examples_text([r])


def test_hashtag_query_accepts_links_and_hash():
    assert hashtag_query("[#beşiktaş](https://www.youtube.com/hashtag/be%C5%9Fikta%C5%9F/shorts)") == "#beşiktaş"
    assert hashtag_query("süperlig") == "#süperlig" and hashtag_query("#gündem") == "#gündem"


def test_learned_length_raises_min_and_sets_target():
    c = learned_clips_cfg(ClipsCfg(), {"min_s": 24, "target_s": 41, "long_s": 55})
    assert c.min_s == 24 and c.target_s == 41 and c.max_s == 59
    assert learned_clips_cfg(ClipsCfg(target_s=30), {"min_s": 24, "target_s": 41}).target_s == 30
    assert learned_clips_cfg(ClipsCfg(learn_length=False), {"min_s": 24, "target_s": 41}).min_s == 15
    assert target_len(ClipsCfg()) == 35


def _sents(spec):
    out, t = [], 0.0
    for n, (dur, gap, text) in enumerate(spec):
        out.append(Sentence(n, t, t + dur, text, []))
        t += dur + gap
    return out


def test_finish_thought_runs_to_target_then_pause():
    s = _sents([(4, 0.1, "a.")] * 12 + [(4, 1.0, "end.")] + [(4, 0.1, "more.")] * 5)
    cfg = ClipsCfg(target_s=40)
    j = _finish_thought(s, 0, 3, 0.0, cfg, {})
    assert s[j].end - s[0].start >= 40 and s[j].end - s[0].start <= 59


def test_finish_thought_stops_when_someone_else_talks():
    s = _sents([(4, 0.1, "a.")] * 10)
    spk = {n: ("A" if n < 4 else "B") for n in range(10)}
    assert _finish_thought(s, 0, 1, 0.0, ClipsCfg(target_s=40), spk) == 3


def test_build_playbook_writes_length_and_cut_section(tmp_path):
    shorts = [ShortInfo(f"v{n:010d}", f"Başlık {n}", "kanal", 30.0 + n, 1000 * (20 - n), 10, 1,
                        f"2026-12-{n + 1:02d}T00:00:00Z") for n in range(12)]

    class R:
        def research(self, *a, **k):
            R.kw = k
            return shorts

    src = words(500)
    vids = {s.video_id: ({"id": s.video_id, "description": "https://youtu.be/LONG0000001"},
                         _shift(None, src[10 * n:10 * n + 60], 0.0)) for n, s in enumerate(shorts)}
    vids["LONG0000001"] = ({"duration": 3600, "title": "Program"}, src)

    class LLM:
        def complete(self, messages, schema):
            assert "CUT STUDY" in messages[-1]["content"]
            tr = "bu bir kural ve çok önemli"
            return json.dumps({k: [tr] * 6 for k in ["principles", "hook_patterns", "title_patterns",
                                                       "length_and_pacing", "avoid", "cut_patterns"]}
                              | {"example_hooks": [f"yeni kanca {n} için" for n in range(6)]})

    md = build_playbook(LLM(), R(), tmp_path, "tags", "futbol", [], "TR", "tr", "Turkish", 365, 25, False,
                        hashtags=["#beşiktaş"], recent=10, study_count=4, fetcher=FakeFetch(vids))
    text = md.read_text(encoding="utf-8")
    assert "How the clips are cut" in text and "Target length" in text and "Cut study numbers" in text
    assert R.kw["recent"] == [("#beşiktaş", 30, 10)]
    L = load_length(md)
    assert L and 30 <= L["target_s"] <= 45


def test_fetcher_retries_rate_limit_and_stops_on_bot_check():
    from shorts_pipeline.render.ffmpeg import CommandError
    calls = []

    def run(args, timeout):
        calls.append(args)
        if len(calls) == 1:
            raise CommandError(["yt"], 1, "WARNING: x\nERROR: Unable to download: HTTP Error 429: Too Many Requests")
        if len(calls) == 2:
            return "{}"
        raise CommandError(["yt"], 1, "WARNING: y\nERROR: [youtube] abc: Sign in to confirm you're not a bot")

    slept = []
    f = cs.YtFetcher("tr", run=run, sleep=slept.append)
    assert f.search("q") == [] and slept == [60]
    import pytest
    with pytest.raises(cs.StudyBlocked):
        f.search("q2")
    f.close()


def test_error_reason_picks_error_line():
    from shorts_pipeline.render.ffmpeg import CommandError
    e = CommandError(["python", "-m", "yt_dlp"], 1, "WARNING: nsig\nERROR: [youtube] x: Video unavailable")
    assert cs.error_reason(e) == "ERROR: [youtube] x: Video unavailable"


def test_playbook_assembled_from_partial_drafts():
    from shorts_pipeline.playbook import analyze
    tr = "bu çok önemli bir kural için"
    drafts = iter([
        {"principles": [tr + " 1", tr + " 2", tr + " 3"], "hook_patterns": [tr + f" h{n}" for n in range(3)],
         "title_patterns": [tr + f" t{n}" for n in range(3)], "length_and_pacing": [tr + f" l{n}" for n in range(2)],
         "avoid": [tr + f" a{n}" for n in range(3)], "example_hooks": [f"yeni kanca {n} için" for n in range(4)]},
        {"principles": [tr + " 4", "english only text"], "hook_patterns": [], "title_patterns": [],
         "length_and_pacing": [], "avoid": [], "example_hooks": ["başka bir kanca için şimdi"]},
    ])

    class LLM:
        def complete(self, messages, schema):
            return json.dumps(next(drafts))
    shorts = [ShortInfo(f"v{n:010d}", f"Gerçek başlık {n}", "k", 30, 10, 1, 1, "2026-12-01T00:00:00Z") for n in range(6)]
    pb = analyze(LLM(), "futbol", shorts, {}, "Turkish", language_code="tr")
    assert len(pb["principles"]) == 4 and len(pb["example_hooks"]) == 5


def test_study_results_are_reused(tmp_path):
    shorts = [ShortInfo(f"v{n:010d}", f"Başlık {n}", "kanal", 30.0 + n, 1000 * (20 - n), 10, 1,
                        f"2026-12-{n + 1:02d}T00:00:00Z") for n in range(8)]

    class R:
        n = 0

        def research(self, *a, **k):
            R.n += 1
            return shorts

    class LLM:
        def complete(self, messages, schema):
            tr = "bu bir kural ve çok önemli"
            return json.dumps({k: [tr + str(n) for n in range(6)] for k in schema["required"]}
                              | {"example_hooks": [f"yeni kanca {n} için" for n in range(6)]})
    for _ in range(2):
        build_playbook(LLM(), R(), tmp_path, "c", "futbol", ["q"], "TR", "tr", "Turkish", 365, 25, False)
    assert R.n == 1 and (tmp_path / "c.study.json").is_file()
