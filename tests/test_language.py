"""Language support: Turkish uppercase, prompt instruction, voice choice, speech-rate estimate, Whisper language."""
from __future__ import annotations

import types

from shorts_pipeline.config import Budget, Config
from shorts_pipeline.languages import get_language, upper
from shorts_pipeline.pipeline import apply_language, make_tts
from shorts_pipeline.script import build_messages
from shorts_pipeline.transcribe import FasterWhisperTranscriber, Sentence, Word


def test_turkish_uppercase():
    assert upper("istanbul ılık", "tr") == "İSTANBUL ILIK"
    assert upper("istanbul", "en") == "ISTANBUL"


def test_prompt_asks_for_turkish_and_english_image_queries():
    s = [Sentence(i, i * 2.0, i * 2.0 + 1.8, "merhaba dünya", [Word("merhaba", i * 2.0, i * 2.0 + 0.8)])
         for i in range(5)]
    user = build_messages("claim_evidence", "spor", s, Budget(), language="Turkish")[1]["content"]
    assert "in Turkish" in user and "image_query' in English" in user


def test_turkish_uses_edge_voice_even_when_kokoro_configured():
    cfg = Config()
    apply_language(cfg, "tr")
    tts = make_tts(cfg)
    assert type(tts).__name__ == "EdgeTTS" and tts.voice.startswith("tr-TR-")
    assert cfg.budget.narration_wps == get_language("tr").narration_wps


def test_explicit_turkish_edge_voice_is_kept():
    cfg = Config.model_validate({"language": "tr", "tts": {"provider": "edge", "voice": "tr-TR-AhmetNeural"}})
    assert make_tts(cfg).voice == "tr-TR-AhmetNeural"


def test_english_keeps_kokoro():
    cfg = Config()
    apply_language(cfg, None)
    assert type(make_tts(cfg)).__name__ == "KokoroTTS"


def test_whisper_gets_language(monkeypatch, tmp_path):
    seen = {}

    class FakeModel:
        def transcribe(self, path, **kw):
            seen.update(kw)
            seg = types.SimpleNamespace(words=[types.SimpleNamespace(word=" selam", start=0.0, end=0.4)])
            return [seg], None
    t = FasterWhisperTranscriber(language="tr")
    t._model = FakeModel()
    import wave
    with wave.open(str(tmp_path / "x.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 160)
    assert [w.text for w in t.transcribe(tmp_path / "x.wav")] == ["selam"]
    assert seen["language"] == "tr"


def test_read_wav_16k(tmp_path):
    import wave

    import numpy as np

    from shorts_pipeline.transcribe import read_wav_16k
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.array([0, 16384, -32768], dtype="<i2").tobytes())
    assert read_wav_16k(p).tolist() == [0.0, 0.5, -1.0]
