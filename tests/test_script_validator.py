import copy
import json
import random

import pytest

from shorts_pipeline.config import Budget
from shorts_pipeline.fakes import FakeLLM
from shorts_pipeline.pipeline import choose_structure
from shorts_pipeline.script import (ScriptError, build_messages, generate_script, normalize_script, resolve_clip,
                                    validate_script)
from shorts_pipeline.structures import STRUCTURES
from shorts_pipeline.transcribe import format_for_llm

B = Budget()


def make(structure, sentences):
    raw = FakeLLM().complete(build_messages(structure, "n", sentences, B), {})
    return normalize_script(json.loads(raw))


@pytest.mark.parametrize("structure", sorted(STRUCTURES))
def test_fake_scripts_are_valid_for_every_structure(structure, sentences):
    assert validate_script(make(structure, sentences), sentences, B, structure) == []


def err(script, sentences, structure="claim_evidence"):
    return validate_script(script, sentences, B, structure)


def test_non_dict_and_garbage_do_not_raise(sentences):
    for junk in (None, [], "x", 5, {"segments": "no"}, {"structure": "claim_evidence", "segments": [1, 2]}):
        assert err(junk, sentences)


def test_wrong_segment_order(sentences):
    s = make("claim_evidence", sentences)
    s["segments"][0], s["segments"][1] = s["segments"][1], s["segments"][0]
    assert any("segment types" in e for e in err(s, sentences))


def test_structure_mismatch(sentences):
    s = make("claim_evidence", sentences)
    assert any("structure must be" in e for e in err(s, sentences, "explainer"))
    s["structure"] = "bogus"
    assert err(s, sentences)


def test_missing_and_noncontiguous_sentence_ids(sentences):
    s = make("claim_evidence", sentences)
    s["segments"][1]["sentence_ids"] = [0, 99]
    assert any("do not exist" in e for e in err(s, sentences))
    s["segments"][1]["sentence_ids"] = [0, 2]
    assert any("contiguous" in e for e in err(s, sentences))
    s["segments"][1]["sentence_ids"] = [2, 1]
    assert any("contiguous" in e for e in err(s, sentences))
    s["segments"][1]["sentence_ids"] = []
    assert any("non-empty" in e for e in err(s, sentences))
    s["segments"][1]["sentence_ids"] = [True, 1]
    assert err(s, sentences)


def test_clip_duration_bounds(sentences):
    s = make("claim_evidence", sentences)
    s["segments"][1]["sentence_ids"] = [0]  # ~3.8 s < 4
    assert any("clip lasts" in e for e in err(s, sentences))
    s["segments"][1]["sentence_ids"] = [0, 1, 2, 3]  # > 12 s
    assert any("clip lasts" in e for e in err(s, sentences))


def test_overlapping_clips(sentences):
    s = make("two_sides", sentences)
    s["segments"][3]["sentence_ids"] = s["segments"][1]["sentence_ids"]
    assert any("overlap" in e for e in err(s, sentences, "two_sides"))


def test_narration_word_limits(sentences):
    s = make("claim_evidence", sentences)
    s["segments"][0]["text"] = "too short"
    assert any("must be 6-45" in e for e in err(s, sentences))
    s = make("claim_evidence", sentences)
    s["segments"][2]["text"] = " ".join(["w"] * 46)
    assert any("must be 6-45" in e for e in err(s, sentences))
    s = make("claim_evidence", sentences)
    s["segments"][0]["image_query"] = " "
    assert any("image_query" in e for e in err(s, sentences))


def test_narration_must_outweigh_clips_and_runtime_window(sentences):
    # three narrations at 6 words vs. two ~8 s clips -> ratio and runtime both fail
    s = make("hook_quote_context_quote_take", sentences)
    for seg in s["segments"]:
        if seg["type"] == "narration":
            seg["text"] = "one two three four five six seven."
    e = err(s, sentences, "hook_quote_context_quote_take")
    assert any("1.5x" in x for x in e) and any("estimated runtime" in x for x in e)


def test_runtime_too_long(sentences):
    s = make("hook_quote_context_quote_take", sentences)
    for seg in s["segments"]:
        if seg["type"] == "narration":
            seg["text"] = " ".join(["w"] * 45)
    assert any("estimated runtime" in x for x in err(s, sentences, "hook_quote_context_quote_take"))


def test_two_sides_ends_with_question(sentences):
    s = make("two_sides", sentences)
    s["segments"][-1]["text"] = s["segments"][-1]["text"].rstrip("?") + "."
    assert any("'?'" in e for e in err(s, sentences, "two_sides"))


def test_metadata_limits(sentences):
    s = make("claim_evidence", sentences)
    s["metadata"]["youtube_title"] = "x" * 71
    assert any("youtube_title" in e for e in err(s, sentences))
    s = make("claim_evidence", sentences)
    del s["metadata"]["tiktok_caption"]
    assert any("tiktok_caption" in e for e in err(s, sentences))
    s = make("claim_evidence", sentences)
    s["metadata"]["hashtags"] = "nope"
    assert any("hashtags" in e for e in err(s, sentences))


def test_normalize_strips_whitespace_and_hashtags():
    s = normalize_script({"a": "  hi \n", "metadata": {"hashtags": [" #a b ", "c", "#c", 5], "x": [" y "]}})
    assert s["a"] == "hi" and s["metadata"]["hashtags"] == ["#ab", "#c"] and s["metadata"]["x"] == ["y"]


def test_clip_times_come_from_word_boundaries_not_llm(sentences):
    s = make("claim_evidence", sentences)
    s["segments"][1]["start"] = 999.0  # an LLM-supplied time must be ignored
    clip = next(x for x in s["segments"] if x["type"] == "clip")
    rc = resolve_clip(clip["sentence_ids"], sentences, 0.05, 0.15, source_duration=1000)
    first, last = sentences[clip["sentence_ids"][0]], sentences[clip["sentence_ids"][-1]]
    assert rc.start == pytest.approx(first.words[0].start - 0.05, abs=1e-3)
    assert rc.end == pytest.approx(last.words[-1].end + 0.15, abs=1e-3)
    assert resolve_clip([0], sentences, 0.0, 0.0, source_duration=1.0).end == 1.0  # clamped to the source


def test_retry_with_error_feedback(sentences):
    llm = FakeLLM(fail_first=True)
    script = generate_script(llm, "claim_evidence", "n", sentences, B)
    assert llm.calls == 2 and script["structure"] == "claim_evidence"
    retry_prompt = llm.last_messages[-1]["content"]
    assert "rejected" in retry_prompt and "structure must be" in retry_prompt


def test_gives_up_after_three_attempts(sentences):
    class Bad:
        calls = 0

        def complete(self, messages, schema):
            self.calls += 1
            return "not json at all"

    bad = Bad()
    with pytest.raises(ScriptError):
        generate_script(bad, "claim_evidence", "n", sentences, B)
    assert bad.calls == 3


def test_prompt_lists_numbered_sentences(sentences):
    msgs = build_messages("explainer", "n", sentences, B)
    assert "[S0 " in msgs[-1]["content"] and format_for_llm(sentences)[:10] in msgs[-1]["content"]


def test_choose_structure_never_repeats_previous():
    rng = random.Random(0)
    w = {k: 1.0 for k in STRUCTURES}
    for prev in STRUCTURES:
        assert all(choose_structure(w, prev, rng) != prev for _ in range(60))
    assert choose_structure({"explainer": 1.0}, "explainer", rng) != "explainer"  # only option excluded -> others
    counts = {k: 0 for k in STRUCTURES}
    heavy = {"explainer": 20.0, "two_sides": 1.0, "claim_evidence": 0.0, "hook_quote_context_quote_take": 0.0}
    for _ in range(200):
        counts[choose_structure(heavy, None, rng)] += 1
    assert counts["claim_evidence"] == 0 and counts["explainer"] > counts["two_sides"]
