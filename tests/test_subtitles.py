import re

from shorts_pipeline.config import SubtitleCfg
from shorts_pipeline.render.subtitles import ass_colour, YELLOW, build_ass, escape_ass, fmt_time, group_words, header
from shorts_pipeline.render.timeline import TimedWord, Timeline, TimelineSegment


def tw(text, s, e):
    return TimedWord(text, s, e)


def make_tl(words, clip_credit="Test Channel"):
    segs = [TimelineSegment(0, "narration", 0.0, 3.0, "n", words),
            TimelineSegment(1, "clip", 3.0, 5.0, "", [], credit=clip_credit)]
    return Timeline(segs, 8.0, 30)


def test_escape_ass():
    assert escape_ass("a{b}c") == "a\\{b\\}c"
    assert "\\" not in escape_ass("back\\slash").replace("\\{", "")
    assert escape_ass("l1\nl2") == "l1 l2"


def test_fmt_time():
    assert fmt_time(0) == "0:00:00.00" and fmt_time(61.239) == "0:01:01.24" and fmt_time(3661.5) == "1:01:01.50"
    assert fmt_time(-1) == "0:00:00.00"


def test_group_sizes_and_breaks():
    words = [tw(f"w{i}", i * 0.3, i * 0.3 + 0.25) for i in range(9)]
    groups = group_words(words, 2, 4)
    assert all(2 <= len(g) <= 5 for g in groups) and sum(len(g) for g in groups) == 9
    words = [tw("Hello", 0, .3), tw("there.", .3, .6), tw("New", .7, 1.0), tw("start", 1.0, 1.3)]
    assert [[w.text for w in g] for g in group_words(words)] == [["Hello", "there."], ["New", "start"]]
    gap = [tw("a", 0, .2), tw("b", .2, .4), tw("c", 2.0, 2.2), tw("d", 2.2, 2.4)]
    assert len(group_words(gap)) == 2
    assert group_words([]) == []


def test_ass_structure_and_highlight():
    words = [tw("hello", 0.0, 0.4), tw("big", 0.4, 0.8), tw("{world}", 0.8, 1.2)]
    ass = build_ass(make_tl(words), 1080, 1920)
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass and "Style: Caption" in ass and "Style: Credit" in ass
    ev = [l for l in ass.splitlines() if l.startswith("Dialogue") and ",Caption," in l]
    assert len(ev) == 3                                    # one event per word
    hi = ass_colour(SubtitleCfg().highlight)
    assert all(hi in l for l in ev) and "HELLO" in ev[0] and "\\{WORLD\\}" in ev[2]
    assert ass.count("Clip: Test Channel") == 1            # credit overlay on the clip segment only
    credit = next(l for l in ass.splitlines() if ",Credit," in l)
    assert "0:00:03.00" in credit and "0:00:08.00" in credit


def test_style_geometry_scales_with_canvas_and_safe_zone():
    cfg = SubtitleCfg()
    h = header(1080, 1920, cfg)
    m = re.search(r"Style: Caption,[^,]+,(\d+),.*?,2,(\d+),(\d+),(\d+),1", h)
    fs, _, _, margin_v = (int(x) for x in m.groups())
    assert fs == 150 and abs((1920 - margin_v - fs / 2) / 1920 - 0.80) < 0.01  # caption centre ~80% from top
    small = header(540, 960, cfg)
    assert re.search(r"Style: Caption,[^,]+,75,", small)
    assert "Outline" in h and ",8,3,2," in h                                    # outline 8, shadow 3, bottom-centre
