"""Offline tests of the network/ML adapters' pure parts (request building, response parsing, gating)."""
import json
from pathlib import Path

import pytest

from shorts_pipeline.assets import (EdgeTTS, ImageResult, KokoroTTS, OpenverseProvider, WikimediaProvider,
                                    estimate_word_timings, fetch_image, license_ok, make_title_card)
from shorts_pipeline.config import ConfigError, load_config
from shorts_pipeline.publish import PublishRequest
from shorts_pipeline.publish.instagram_api import InstagramPublisher
from shorts_pipeline.publish.tiktok_api import TikTokPublisher
from shorts_pipeline.publish.youtube_api import YouTubePublisher
from shorts_pipeline.script import OllamaLLM, build_schema
from shorts_pipeline.transcribe import Word, group_sentences


# ---------------------------------------------------------------- sentences
def test_sentence_grouping_rules():
    w = lambda t, s, e: Word(t, s, e)  # noqa: E731
    words = [w("Hi", 0, .3), w("there.", .3, .6), w("Next", .7, 1.0), w("one", 1.0, 1.3),
             w("after", 3.0, 3.3), w("gap", 3.3, 3.6)]
    s = group_sentences(words)
    assert [x.text for x in s] == ["Hi there.", "Next one", "after gap"] and [x.id for x in s] == [0, 1, 2]
    long = [w(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(60)]  # 30 s without punctuation -> capped at 15 s
    assert all(x.end - x.start <= 15.5 for x in group_sentences(long)) and len(group_sentences(long)) >= 2
    assert group_sentences([]) == []


# ---------------------------------------------------------------- images / licences
@pytest.mark.parametrize("lic,ok", [("CC0", True), ("CC BY 4.0", True), ("CC BY-SA 3.0", True), ("Public domain", True),
                                    ("CC BY-NC 4.0", False), ("CC BY-ND 2.0", False), ("CC BY-NC-SA 2.0", False),
                                    ("All rights reserved", False), ("", False), (None, False), ("Pexels License", True)])
def test_license_filter(lic, ok):
    assert license_ok(lic) is ok


def test_wikimedia_parse():
    page = {"title": "File:Bus.jpg", "imageinfo": [{"mime": "image/jpeg", "thumburl": "http://t/x.jpg", "url": "http://t/o.jpg",
            "descriptionurl": "http://c/File:Bus.jpg", "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"},
            "Artist": {"value": '<a href="u">Jane <b>Doe</b></a>'}}}]}
    url, res = WikimediaProvider.parse_page(page)
    assert url == "http://t/x.jpg" and res.license == "CC BY-SA 4.0" and res.author == "Jane Doe" and res.source_url.endswith("Bus.jpg")
    page["imageinfo"][0]["extmetadata"]["LicenseShortName"]["value"] = "CC BY-NC 2.0"
    assert WikimediaProvider.parse_page(page) is None
    assert WikimediaProvider.parse_page({"imageinfo": [{"mime": "video/webm"}]}) is None


def test_openverse_parse():
    r = {"url": "http://i/1.jpg", "creator": "Bob", "license": "by", "license_version": "4.0",
         "foreign_landing_url": "http://f/1", "title": "T"}
    url, res = OpenverseProvider.parse_result(r)
    assert res.license == "CC BY 4.0" and res.author == "Bob" and res.source_url == "http://f/1"
    assert OpenverseProvider.parse_result({**r, "license": "by-nc"}) is None
    assert OpenverseProvider.parse_result({**r, "license": "cc0"})[1].license == "CC0"


def test_fetch_image_skips_failing_provider_and_returns_first_hit(tmp_path):
    class Fail:
        def find(self, q, d, s):
            raise OSError("down")

    class Hit:
        def find(self, q, d, s):
            return ImageResult(tmp_path / "x.jpg", "CC0", "a", "u", q, "hit")

    assert fetch_image([Fail(), Hit()], "q", tmp_path, "s").provider == "hit"
    assert fetch_image([Fail()], "q", tmp_path, "s") is None


def test_title_card_written(tmp_path):
    p = make_title_card("Some long topic title here", tmp_path / "c.png", 270, 480)
    assert p.stat().st_size > 1000


def test_estimated_word_timings_cover_span():
    ws = estimate_word_timings("a bb cccc", 3.0, lead=0.5, tail=0.5)
    assert ws[0].start == pytest.approx(0.5) and ws[-1].end == pytest.approx(2.5) and ws[0].end <= ws[1].start + 1e-9


def test_heavy_backends_import_lazily_and_fail_clearly(tmp_path):
    with pytest.raises(RuntimeError, match="not installed|install"):
        try:
            import edge_tts  # noqa: F401
            pytest.skip("edge-tts installed")
        except ImportError:
            EdgeTTS().synthesize("hi", tmp_path / "x")
    try:
        import kokoro  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="not installed"):
            KokoroTTS().synthesize("hi", tmp_path / "x")


# ---------------------------------------------------------------- Ollama
class Resp:
    def __init__(self, status=200, body=None, content=b"x", text=""):
        self.status_code, self._b, self.content, self.text = status, body or {}, content, text or json.dumps(body or {})

    def json(self):
        return self._b


class Sess:
    def __init__(self, *resps):
        self.resps, self.calls = list(resps), []
        self.headers = {}

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return self.resps.pop(0)

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return self.resps.pop(0)

    def put(self, url, **kw):
        self.calls.append(("PUT", url, kw))
        return self.resps.pop(0)


def test_ollama_request_shape():
    s = Sess(Resp(body={"message": {"content": "{}"}}))
    out = OllamaLLM("http://h:1/", "m", session=s).complete([{"role": "user", "content": "x"}], build_schema("explainer"))
    method, url, kw = s.calls[0]
    assert out == "{}" and url == "http://h:1/api/chat" and kw["json"]["format"]["type"] == "object" and kw["json"]["stream"] is False


# ---------------------------------------------------------------- publishers
def req(tmp_path):
    v = tmp_path / "v.mp4"
    v.write_bytes(b"0" * 1000)
    return PublishRequest("k1", v, {"youtube_title": "T", "youtube_description": "D", "tiktok_caption": "tc",
                                    "instagram_caption": "ic", "hashtags": ["#a", "#b"]}, tmp_path)


def test_youtube_body_has_privacy_and_disclosure():
    body = YouTubePublisher(Path("t.json"), "private", "25", True).build_body(req(Path("/tmp")).captions)
    assert body["status"]["privacyStatus"] == "private" and body["status"]["containsSyntheticMedia"] is True
    assert body["snippet"]["tags"] == ["a", "b"]


def test_tiktok_inbox_upload_flow(tmp_path):
    s = Sess(Resp(body={"data": {"upload_url": "http://up/1", "publish_id": "p9"}, "error": {"code": "ok"}}), Resp(200))
    res = TikTokPublisher("tok", s).publish(req(tmp_path))
    assert res.ref == "p9" and res.status == "posted"
    (m1, u1, k1), (m2, u2, k2) = s.calls
    assert "inbox/video/init" in u1 and k1["headers"]["Authorization"] == "Bearer tok" and k1["json"]["source_info"]["video_size"] == 1000
    assert m2 == "PUT" and u2 == "http://up/1" and k2["headers"]["Content-Range"] == "bytes 0-999/1000"


def test_tiktok_error_is_raised(tmp_path):
    with pytest.raises(RuntimeError, match="init failed"):
        TikTokPublisher("tok", Sess(Resp(400, {"error": {"code": "bad"}}))).publish(req(tmp_path))


def test_instagram_reel_flow_polls_until_finished(tmp_path):
    s = Sess(Resp(body={"id": "c1"}), Resp(body={"status_code": "IN_PROGRESS"}), Resp(body={"status_code": "FINISHED"}),
             Resp(body={"id": "m1"}))
    res = InstagramPublisher("tok", "u1", "https://media.example.com/x/", s, sleep=lambda _: None).publish(req(tmp_path))
    assert res.ref == "m1" and res.detail == "https://media.example.com/x/k1/final.mp4"
    assert s.calls[0][2]["data"]["media_type"] == "REELS" and s.calls[-1][1].endswith("/u1/media_publish")
    err = Sess(Resp(body={"id": "c1"}), Resp(body={"status_code": "ERROR"}))
    with pytest.raises(RuntimeError, match="ERROR"):
        InstagramPublisher("t", "u", "https://h", err, sleep=lambda _: None).publish(req(tmp_path))


def test_api_publishers_need_env_secrets(monkeypatch):
    cfg = load_config(None)
    monkeypatch.delenv("TIKTOK_ACCESS_TOKEN", raising=False)
    with pytest.raises(ConfigError, match="TIKTOK_ACCESS_TOKEN"):
        TikTokPublisher.from_config(cfg)
    with pytest.raises(ConfigError):
        InstagramPublisher.from_config(cfg)   # missing base url
