import pytest

from shorts_pipeline.config import Budget
from shorts_pipeline.render.timeline import BudgetError, SegmentPart, build_timeline, quantize
from shorts_pipeline.transcribe import Word

B = Budget()
FPS = 30


def narr(dur, words=(), origin=0.0):
    return SegmentPart("narration", dur, list(words), origin, "t")


def clip(dur, words=(), start=10.0, credit="Chan"):
    return SegmentPart("clip", dur, list(words), start, "", clip_start=start, clip_end=start + dur, credit=credit)


def test_quantize():
    assert quantize(1.0, 30) == 1.0 and quantize(0.0, 30) == 1 / 30 and quantize(1.02, 30) == pytest.approx(1.0333, abs=1e-3)


def test_offsets_and_word_shifts():
    parts = [narr(14.0, [Word("a", 0.5, 0.9), Word("b", 1.0, 1.4)], origin=0.2),
             clip(8.0, [Word("x", 10.5, 11.0), Word("y", 17.9, 18.4), Word("out", 30.0, 31.0)], start=10.0),
             narr(14.0, [Word("c", 0.3, 0.7)], origin=0.0)]
    tl = build_timeline(parts, FPS, B)
    assert [s.start for s in tl.segments] == [0.0, 14.0, 22.0] and tl.total == 36.0
    a, b = tl.segments[0].words
    assert (a.start, a.end) == pytest.approx((0.3, 0.7)) and b.start == pytest.approx(0.8)   # minus lead trim 0.2
    x, y = tl.segments[1].words
    assert x.start == pytest.approx(14.0 + 0.5) and y.end == pytest.approx(14.0 + 8.0)       # shifted by seg_start - clip_start, clamped
    assert len(tl.segments[1].words) == 2                                                    # word outside the clip dropped
    assert tl.segments[2].words[0].start == pytest.approx(22.3)


def test_total_budget_enforced_not_silently_cut():
    with pytest.raises(BudgetError, match="total duration"):
        build_timeline([narr(20), clip(6), narr(40)], FPS, B)
    with pytest.raises(BudgetError, match="total duration"):
        build_timeline([narr(10), clip(5), narr(10)], FPS, B)


def test_narration_share_and_clip_share():
    with pytest.raises(BudgetError, match="narration is"):
        build_timeline([narr(10), clip(12), narr(8), clip(12)], FPS, B)
    with pytest.raises(BudgetError, match="clips are"):
        build_timeline([narr(12), clip(10), narr(12), clip(10)], FPS, Budget(min_narration_share=0.5))


def test_clip_length_and_credit_rules():
    with pytest.raises(BudgetError, match="lasts"):
        build_timeline([narr(20), clip(2), narr(20)], FPS, B)
    with pytest.raises(BudgetError, match="credit"):
        build_timeline([narr(20), clip(6, credit=None), narr(20)], FPS, B)


def test_bad_inputs():
    with pytest.raises(BudgetError):
        build_timeline([], FPS, B)
    with pytest.raises(ValueError):
        build_timeline([SegmentPart("weird", 5)], FPS, B)
