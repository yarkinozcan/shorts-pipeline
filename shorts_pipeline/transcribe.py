"""Transcription: Transcriber protocol, sentence grouping with ids."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class Word:
    text: str
    start: float
    end: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Sentence:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "start": self.start, "end": self.end, "text": self.text,
                "words": [w.to_dict() for w in self.words]}

    @classmethod
    def from_dict(cls, d: dict) -> "Sentence":
        return cls(d["id"], d["start"], d["end"], d["text"], [Word(**w) for w in d.get("words", [])])


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, audio_path: Path) -> list[Word]: ...


TERMINALS = (".", "?", "!", "…")


def group_sentences(words: list[Word], gap_s: float = 0.7, max_len_s: float = 15.0) -> list[Sentence]:
    """Group words into numbered sentences on terminal punctuation, gaps > gap_s, or when > max_len_s."""
    sentences: list[Sentence] = []
    cur: list[Word] = []

    def flush() -> None:
        if cur:
            text = " ".join(w.text.strip() for w in cur).strip()
            sentences.append(Sentence(len(sentences), cur[0].start, cur[-1].end, text, list(cur)))
            cur.clear()

    prev: Word | None = None
    for w in words:
        if not w.text.strip():
            continue
        if w.end < w.start:
            raise ValueError(f"word {w.text!r} ends before it starts")
        if cur and prev is not None and (w.start - prev.end) > gap_s:
            flush()
        if cur and (w.end - cur[0].start) > max_len_s:
            flush()
        cur.append(w)
        prev = w
        if w.text.strip().endswith(TERMINALS):
            flush()
    flush()
    return sentences


def format_for_llm(sentences: list[Sentence]) -> str:
    return "\n".join(f"[S{s.id} {s.start:.1f}\u2013{s.end:.1f}] {s.text}" for s in sentences)


def read_wav_16k(path: Path):
    """16 kHz mono PCM WAV -> float32 numpy array in [-1, 1] (stdlib only). Other rates/layouts are refused."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit WAV, got {w.getframerate()} Hz, "
                             f"{w.getnchannels()} ch, {8 * w.getsampwidth()}-bit")
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _add_nvidia_dll_dirs() -> None:
    """Windows: make the CUDA libraries from the pip packages nvidia-cublas-cu12 / nvidia-cudnn-cu12 findable
    by faster-whisper (CTranslate2), which otherwise fails with 'cublas64_12.dll not found'."""
    import os
    import sys

    if sys.platform != "win32":
        return
    import importlib.util

    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        for loc in (spec.submodule_search_locations or []) if spec else []:
            d = Path(loc) / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


class FasterWhisperTranscriber:
    """faster-whisper wrapper (word timestamps). UNTESTED against the real library in the build sandbox:
    models cannot be downloaded there. Needs ``pip install faster-whisper``; the model downloads on first use."""

    def __init__(self, model: str = "large-v3", device: str = "auto", compute_type: str | None = None,
                 language: str | None = None):
        self.model_name, self.device, self.compute_type = model, device, compute_type
        self.language = language  # None = auto-detect
        self._model = None

    def _load(self):
        if self._model is None:
            _add_nvidia_dll_dirs()
            try:
                from faster_whisper import WhisperModel  # lazy
            except ImportError as e:
                raise RuntimeError("faster-whisper is not installed: pip install 'shorts-pipeline[ml]'") from e
            ct = self.compute_type or ("float16" if self.device == "cuda" else "default")
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=ct)
        return self._model

    def transcribe(self, audio_path: Path) -> list[Word]:
        model = self._load()
        # Pass decoded samples, not a path: faster-whisper's own decoder (PyAV) breaks across PyAV versions
        # ("open() got an unexpected keyword argument 'metadata_errors'"). Our input is already 16 kHz mono.
        segments, _info = model.transcribe(read_wav_16k(audio_path), word_timestamps=True, vad_filter=True,
                                         language=self.language)
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                words.append(Word(w.word.strip(), float(w.start), float(w.end)))
        return words
