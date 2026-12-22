from datetime import datetime, timezone

from shorts_pipeline.discover import (Candidate, YouTubeDiscoverer, choose_window, extract_keywords, fallback_window,
                                      parse_heatmap, parse_iso_duration, rank, score_candidate, select_peak_window)
from shorts_pipeline.sources import Source, SourceRegistry


def hm(*vals, dur=1000.0):
    n = len(vals)
    return [{"start_time": i * dur / n, "end_time": (i + 1) * dur / n, "value": v} for i, v in enumerate(vals)]


def test_peak_window_basic():
    h = hm(*([0.1] * 10 + [0.9] + [0.2] * 9))  # 20 bins of 50s; peak bin starts at 500
    assert select_peak_window(h, 1000) == (470.0, 560.0)


def test_peak_ignores_first_and_last_5_percent():
    h = [{"start_time": 0.0, "end_time": 50.0, "value": 1.0},      # first 5%: ignored although highest
         {"start_time": 500.0, "end_time": 550.0, "value": 0.5},
         {"start_time": 980.0, "end_time": 1000.0, "value": 1.0}]  # last 5%: ignored
    assert select_peak_window(h, 1000) == (470.0, 560.0)


def test_window_clamped_to_video():
    h = [{"start_time": 60.0, "end_time": 70.0, "value": 1.0}] + [{"start_time": 500.0, "end_time": 510.0, "value": 0.1}]
    assert select_peak_window(h, 100) == (30.0, 100.0)   # start-30 .. min(100, 60+60)


def test_missing_or_unusable_heatmap_returns_none():
    assert select_peak_window(None, 100) is None
    assert select_peak_window([], 100) is None
    assert select_peak_window([{"start_time": 1, "end_time": 2, "value": 1}], 100) is None  # inside first 5%
    assert select_peak_window(hm(1, 2), 0) is None


def test_malformed_entries_dropped():
    assert parse_heatmap([{"start_time": "x"}, {"start_time": 1, "end_time": 2, "value": 0.5}, None]) == \
        [{"start_time": 1.0, "end_time": 2.0, "value": 0.5}]


def test_fallback_middle_or_skip():
    assert fallback_window(300, 90) == (105.0, 195.0)
    assert fallback_window(60, 90) == (0.0, 60)
    assert choose_window(300, None, "middle", 30, 60) == (105.0, 195.0)
    assert choose_window(300, None, "skip") is None
    assert choose_window(1000, hm(*([0.1] * 10 + [0.9] + [0.2] * 9)), "skip") == (470.0, 560.0)


def test_iso_duration():
    assert parse_iso_duration("PT1H2M3S") == 3723 and parse_iso_duration("PT45S") == 45 and parse_iso_duration("PT10M") == 600


def test_keywords_and_scoring_and_rank():
    titles = ["Transit plan vote tonight", "Why the transit budget exploded", "Cooking pasta fast"]
    assert "transit" in extract_keywords(titles)
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    a = Candidate("a", "UC1", "Transit plan", 300, views=1000, published_at="2026-01-09T00:00:00Z")
    b = Candidate("b", "UC1", "Cooking", 300, views=1000, published_at="2026-01-09T00:00:00Z")
    assert score_candidate(a, ["transit"], now) > score_candidate(b, ["transit"], now)
    reg = SourceRegistry([Source(channel_id="UC1", name="n", rights_basis="own", evidence="evidence of ownership",
                                 credit_text="n")])
    c = Candidate("c", "UC_other", "Transit", 300, views=10**6)          # not allowlisted
    d = Candidate("d", "UC1", "Transit short", 30, views=10**6)          # too short
    e = Candidate("e", "UC1", "Transit used", 300, views=10**6)          # already used
    out = rank([a, b, c, d, e], ["transit"], reg, {"e"}, now=now)
    assert [x.video_id for x in out] == ["a", "b"]


def test_parse_youtube_api_payload():
    payload = {"items": [{"id": "v1", "snippet": {"title": "T", "channelId": "UC1", "publishedAt": "2026-01-01T00:00:00Z"},
                          "contentDetails": {"duration": "PT5M"}, "statistics": {"viewCount": "42"}},
                         {"id": "bad", "snippet": {}, "contentDetails": {}}]}
    got = YouTubeDiscoverer.parse_videos(payload, "UC1")
    assert len(got) == 1 and got[0].duration_s == 300 and got[0].views == 42 and "v1" in got[0].url
