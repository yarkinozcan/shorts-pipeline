"""format: clips (default): the LLM picks moments, each becomes its own Short with original audio + subtitles."""
from __future__ import annotations

import json

import pytest

from shorts_pipeline import main as cli
from shorts_pipeline.clipplan import build_clip_messages, generate_clip_plan, validate_clip_plan
from shorts_pipeline.config import ClipsCfg
from shorts_pipeline.db import Database
from shorts_pipeline.fakes import FakeLLM, fake_words, make_synthetic_source
from shorts_pipeline.render import ffmpeg as ff
from shorts_pipeline.transcribe import group_sentences


@pytest.fixture
def sents():
    return group_sentences(fake_words(10))  # ~3.7 s per sentence


def _clip(ids, score=7):
    return {"sentence_ids": ids, "hook_title": "Hook", "score": score, "reason": "r",
            "metadata": {"youtube_title": "t", "youtube_description": "d", "tiktok_caption": "c",
                         "instagram_caption": "c", "hashtags": ["a"]}}


def test_valid_plan(sents):
    assert validate_clip_plan({"clips": [_clip([0, 1, 2, 3]), _clip([5, 6, 7, 8])]}, sents, ClipsCfg()) == []


@pytest.mark.parametrize("clips,msg", [
    ([_clip([0, 2, 3, 4])], "consecutive"),
    ([_clip([0, 1])], "lasts"),                       # too short
    ([_clip([0, 1, 2, 3]), _clip([3, 4, 5, 6])], "overlap"),
    ([_clip([0, 1, 2, 3], score=11)], "score"),
    ([_clip([0, 1, 2, 99])], "unknown"),
])
def test_invalid_plans(sents, clips, msg):
    assert any(msg in e for e in validate_clip_plan({"clips": clips}, sents, ClipsCfg()))


def test_too_many_clips(sents):
    errs = validate_clip_plan({"clips": [_clip([0, 1, 2, 3]), _clip([4, 5, 6, 7])]}, sents, ClipsCfg(max_shorts=1))
    assert any("at most 1" in e for e in errs)


def test_plan_sorted_best_first(sents):
    class Swapped(FakeLLM):
        def complete(self, messages, schema):
            plan = json.loads(super().complete(messages, schema))
            for c in plan["clips"]:
                c["score"] = 10 - c["score"]  # make the later clip the better one
            return json.dumps(plan)
    plan = generate_clip_plan(Swapped(), sents, ClipsCfg(), "x", "English")
    assert [c["score"] for c in plan["clips"]] == sorted((c["score"] for c in plan["clips"]), reverse=True)


def test_prompt_never_asks_for_narration(sents):
    user = build_clip_messages(sents, ClipsCfg(), "spor", "Turkish")[1]["content"]
    assert user.startswith("CLIP PLAN") and "in Turkish" in user and "narration" not in user.lower()


def test_try_clips_end_to_end(tmp_path, monkeypatch):
    src = make_synthetic_source(tmp_path / "talk.mp4", seconds=45.0, size="320x180")
    monkeypatch.setenv("SHORTS_DATA_DIR", str(tmp_path / "data"))
    assert cli.main(["try", str(src), "--fake", "--small", "--seed", "1"]) == 0
    db = Database(tmp_path / "data" / "shorts.db")
    try:
        kids = db.list_videos(status="review")
        parents = db.list_videos(status="split")
    finally:
        db.close()
    assert len(parents) == 1 and len(kids) == 2
    for k in kids:
        d = tmp_path / "data" / "review" / k["video_key"]
        s = ff.stream_summary(d / "final.mp4")
        assert (s["video"]["width"], s["video"]["height"]) == (540, 960)
        assert 15.0 <= s["duration"] <= 59.0
        caps = json.loads((d / "captions.json").read_text(encoding="utf-8"))
        assert "AI-generated voice" not in caps["youtube_description"]  # no narration in clips mode
        assert "Clip:" in caps["youtube_description"]                    # source credit still required
    # each clip goes through the normal approval gate
    assert cli.main(["approve", kids[0]["video_key"]]) == 0


# ---------------- repair of small-model mistakes (seen in a real run) ----------------
from shorts_pipeline.clipplan import repair_plan  # noqa: E402


@pytest.fixture
def many():
    return group_sentences(fake_words(30))  # ~3.7 s per sentence, ~110 s


def _se(a, b, score=7):
    c = _clip([0], score)
    c.pop("sentence_ids")
    c.update(start_sentence=a, end_sentence=b)
    return c


def test_too_short_clip_is_extended_to_min_length(many):
    plan = {"clips": [_se(12, 13)]}                     # ~7 s, like "S12-S15 lasts 6.4s"
    repair_plan(plan, many, ClipsCfg())
    ids = plan["clips"][0]["sentence_ids"]
    assert ids[0] == 12 and many[ids[-1]].end - many[ids[0]].start >= 15.0
    assert validate_clip_plan(plan, many, ClipsCfg()) == []


def test_gappy_id_list_becomes_a_range(many):
    plan = {"clips": [_clip([22, 26])]}                 # like "got [26, 36]"
    repair_plan(plan, many, ClipsCfg())
    ids = plan["clips"][0]["sentence_ids"]
    assert ids[0] == 22 and ids == list(range(22, ids[-1] + 1)) and ids[-1] >= 26  # gap filled, maybe extended
    assert validate_clip_plan(plan, many, ClipsCfg()) == []


def test_too_long_clip_is_trimmed(many):
    plan = {"clips": [_se(0, 29)]}                      # ~110 s
    repair_plan(plan, many, ClipsCfg())
    ids = plan["clips"][0]["sentence_ids"]
    assert many[ids[-1]].end - many[ids[0]].start <= 59.0


def test_overlapping_later_clip_is_dropped(many):
    plan = {"clips": [_se(5, 10, 9), _se(8, 14, 6), _se(20, 25, 5)]}
    notes = repair_plan(plan, many, ClipsCfg())
    assert [c["sentence_ids"][0] for c in plan["clips"]] == [5, 20]
    assert any("dropped" in n for n in notes)
    assert validate_clip_plan(plan, many, ClipsCfg()) == []


def test_prompt_gives_sentence_span_hint(many):
    user = build_clip_messages(many, ClipsCfg(), "spor", "Turkish")[1]["content"]
    assert "start_sentence" in user and "usually spans" in user


# ---------------- question first, then jump to the answer ----------------
from shorts_pipeline.transcribe import Sentence, Word  # noqa: E402


def _talk(texts, dur=3.0, gap=0.3):
    out, t = [], 0.0
    for i, tx in enumerate(texts):
        out.append(Sentence(i, t, t + dur, tx, [Word(w, t + k * 0.3, t + k * 0.3 + 0.25) for k, w in enumerate(tx.split())]))
        t += dur + gap
    return out


SHOW = _talk(["Hoş geldiniz.", "Bugün çok konu var.", "Önce maça bakalım.", "Hocam, en kötü hakem kim sizce?",
              "Şimdi şöyle.", "Bu sezon çok hata gördük.", "Ama bir isim var.", "Alişan Salan.",
              "Penaltıyı vermedi.", "Ofsaytı kaçırdı.", "Bence en kötüsü o.", "Başka soru?"] + [f"Cümle {i}." for i in range(10)])


def test_question_right_before_answer_becomes_one_clip():
    plan = {"clips": [_se(4, 9)]}
    notes = repair_plan(plan, SHOW, ClipsCfg())
    c = plan["clips"][0]
    assert c["sentence_ids"][0] == 3 and c["question_ids"] == []          # starts at the question
    assert any("starts at the question" in n for n in notes)
    assert validate_clip_plan(plan, SHOW, ClipsCfg()) == []


def test_earlier_question_is_played_first_then_jump():
    plan = {"clips": [_se(7, 11)]}                       # answer starts 4 sentences after the question
    notes = repair_plan(plan, SHOW, ClipsCfg())
    c = plan["clips"][0]
    assert c["question_ids"] == [3] and c["sentence_ids"][0] == 7
    assert any("then jump to the answer" in n for n in notes)
    assert validate_clip_plan(plan, SHOW, ClipsCfg()) == []


def test_model_choice_of_question_wins():
    c = _se(8, 12)
    c.update(question_start_sentence=2, question_end_sentence=3)
    plan = {"clips": [c]}
    repair_plan(plan, SHOW, ClipsCfg())
    assert plan["clips"][0]["question_ids"] == [2, 3]


def test_question_can_be_turned_off_and_total_length_respects_max():
    plan = {"clips": [_se(7, 11)]}
    repair_plan(plan, SHOW, ClipsCfg(include_question=False))
    assert plan["clips"][0]["question_ids"] == []
    plan = {"clips": [_se(7, 21)]}
    repair_plan(plan, SHOW, ClipsCfg(max_s=30))
    c = plan["clips"][0]
    total = sum(SHOW[i].end - SHOW[i].start for i in []) + (SHOW[c["sentence_ids"][-1]].end - SHOW[c["sentence_ids"][0]].start) \
        + (SHOW[c["question_ids"][-1]].end - SHOW[c["question_ids"][0]].start if c["question_ids"] else 0)
    assert total <= 30.0 and validate_clip_plan(plan, SHOW, ClipsCfg(max_s=30)) == []


def test_render_question_then_answer(tmp_path, synthetic_source):
    from shorts_pipeline.config import Config, Profile
    from shorts_pipeline.render.compose import ClipSpec, render_clip_short
    from shorts_pipeline.render.video import HaarFaceTracker
    cfg = Config(data_dir=tmp_path, profile=Profile(width=180, height=320, preset="ultrafast", crf=30))
    parts = [ClipSpec(1.0, 3.0, "Src", [Word("Neden?", 1.2, 1.8)]), ClipSpec(6.0, 10.0, "Src", [Word("Çünkü", 6.2, 6.8)])]
    tl = render_clip_short(parts, synthetic_source, tmp_path / "f.mp4", tmp_path / "w", cfg, HaarFaceTracker(), "Hook")
    s = ff.stream_summary(tmp_path / "f.mp4")
    assert abs(s["duration"] - 6.0) < 0.15 and len(tl.segments) == 2


def test_question_with_setup_line_close_to_answer_stays_continuous():
    # "Bir sonraki neymiş?" / "En kötü hakem." / answer...: the category line between must stay in
    show = _talk(["Önce maç.", "Bir sonraki neymiş bu ki?", "En kötü hakem.", "Alişan Salan.", "Çok kötüydü."]
                 + [f"Devam {i}." for i in range(8)])
    plan = {"clips": [_se(3, 8)]}
    repair_plan(plan, show, ClipsCfg())
    c = plan["clips"][0]
    assert c["sentence_ids"][0] == 1 and c["question_ids"] == []


def test_speaker_labels_from_lip_movement():
    from shorts_pipeline.render.video import assign_speakers
    # host on the left (x~0.2) asks S0; guest on the right (x~0.8) answers S1-S2; S3 nobody clearly leads
    samples = []
    for i in range(120):
        t = i / 10
        host = 6.0 if t < 3 else 0.5
        guest = 6.0 if 3 <= t < 9 else 0.5
        if t >= 9:
            host = guest = 4.0
        samples.append((t, [(0.2, host), (0.8, guest), (0.5, 0.05)], True))
    lab = assign_speakers(samples, [(0, 0.0, 2.9), (1, 3.0, 5.9), (2, 6.0, 8.9), (3, 9.0, 11.9)])
    assert lab == {0: "A", 1: "B", 2: "B"}


def test_answerers_own_question_is_not_the_question():
    show = _talk(["Hocam en kötü hakem kim?", "Ara.", "Uzun bir ara cümlesi burada.", "Başka bir ara cümle.",
                  "Bir ara daha geliyor.", "Ve bir ara daha.", "Neden mi?", "Çünkü penaltıyı vermedi."]
                 + [f"Devam {i}." for i in range(8)])
    spk = {0: "A", 6: "B", 7: "B", 8: "B", 9: "B", 10: "B"}
    plan = {"clips": [_se(7, 12)]}
    repair_plan(plan, show, ClipsCfg(question_join_s=1.0), spk)
    assert plan["clips"][0]["question_ids"] == [0]   # the host's question, not "Neden mi?" (the guest's own)


def test_question_inside_better_clip_is_dropped_not_the_clip():
    plan = {"clips": [_se(0, 5, 9), _se(8, 13, 7)]}    # 2nd clip's question S3 lies inside clip 1
    notes = repair_plan(plan, SHOW, ClipsCfg())
    assert len(plan["clips"]) == 2 and plan["clips"][1]["question_ids"] == []
    assert any("left out" in n for n in notes)


def test_recut_by_hand(tmp_path, monkeypatch):
    import json as _json
    src = make_synthetic_source(tmp_path / "talk.mp4", seconds=45.0, size="320x180")
    data = tmp_path / "data"
    monkeypatch.setenv("SHORTS_DATA_DIR", str(data))
    assert cli.main(["try", str(src), "--fake", "--small", "--seed", "1"]) == 0
    key = next(p.name for p in (data / "review").glob("try-*-c2"))
    assert (data / "review" / key / "transcript.txt").is_file()
    assert cli.main(["recut", key, "--question", "1", "--answer", "5-8", "--hook", "Yeni başlık", "--fake",
                     "--question-layout", "wide"]) == 0
    work = data / "work" / key.rsplit("-c", 1)[0]
    c = _json.loads((work / "clip_plan.json").read_text(encoding="utf-8"))["clips"][1]
    assert c["question_ids"] == [1] and c["sentence_ids"] == [5, 6, 7, 8] and c["hook_title"] == "Yeni başlık"
    assert "Q  [S1" in (data / "review" / key / "transcript.txt").read_text(encoding="utf-8")
    assert c["question_layout"] == "wide"
    assert cli.main(["recut", key, "--answer", "5-5", "--fake"]) == 2   # too short: refused, nothing changed



def test_stack_layout_and_photo_cards(tmp_path, synthetic_source):
    from shorts_pipeline.config import Config, Profile
    from shorts_pipeline.fakes import make_title_card
    from shorts_pipeline.render.compose import BrollItem, ClipSpec, render_clip_short
    from shorts_pipeline.render.video import HaarFaceTracker, stack_heights
    prof = Profile(width=180, height=320, preset="ultrafast", crf=30)
    cfg = Config(data_dir=tmp_path, profile=prof)
    img = make_title_card("Person", tmp_path / "p.png", 200, 200)
    parts = [ClipSpec(1.0, 3.0, "Src", [Word("Kim?", 1.2, 1.8)], "stack"),
             ClipSpec(6.0, 10.0, "Src", [Word("O", 6.2, 6.8)], "speaker")]
    tl = render_clip_short(parts, synthetic_source, tmp_path / "f.mp4", tmp_path / "w", cfg, HaarFaceTracker(), "Hook",
                           [BrollItem(img, "Person", 1, 6.5)])
    s = ff.stream_summary(tmp_path / "f.mp4")
    assert (s["video"]["width"], s["video"]["height"]) == (180, 320) and abs(s["duration"] - 6.0) < 0.15
    ass = (tmp_path / "w" / "captions.ass").read_text(encoding="utf-8")
    assert "Name,,0,0,0,,PERSON" in ass                       # label under the card, in the answer part
    assert (tmp_path / "w" / "video_broll.mp4").is_file()
    assert stack_heights(Profile(), 1920, 1080) == (608, 1312)
