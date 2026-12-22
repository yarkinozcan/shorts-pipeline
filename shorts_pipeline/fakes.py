"""Deterministic offline fakes used by the dry run and the tests: transcriber, LLM, TTS, images, face trackers,
discoverer, plus synthetic media generation. Nothing here touches the network or any ML model."""
from __future__ import annotations

import json
import math
import re
import wave
from pathlib import Path

import numpy as np

from .assets import ImageResult, TTSResult, estimate_word_timings, make_title_card
from .discover import Candidate
from .render import ffmpeg as ff
from .script import count_words
from .structures import STRUCTURES, template
from .transcribe import Word

FAKE_SENTENCES = [
    "The city council voted on the new transit plan last night.",
    "Supporters say it will cut commute times across the region.",
    "Critics argue the cost is far higher than the public was told.",
    "The mayor promised a full audit of the budget next spring.",
    "Engineers explained that the tunnels need much deeper foundations.",
    "Residents asked why the original schedule slipped by two years.",
    "A final decision is expected before the end of the quarter.",
    "Opponents plan to challenge the contract in court this winter.",
    "Local businesses worry about construction noise and lost parking.",
    "The agency says ridership forecasts remain strong for the next decade.",
    "Independent analysts have questioned several assumptions in the report.",
    "Everyone agrees that something has to change on the main corridor.",
]


# ----------------------------- synthetic media ---------------------------
def make_synthetic_source(path: Path, seconds: float = 40.0, size: str = "640x360", fps: int = 30) -> Path:
    """testsrc2 video + sine-based audio, h264/aac mp4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ff.ffmpeg(["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}",
               "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={seconds}",
               "-af", "volume=0.3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", path])
    return path


def fake_words(n_sentences: int = 10, word_gap: float = 0.35, sentence_gap: float = 0.9,
               start: float = 0.5) -> list[Word]:
    """Word stream: sentences of ~9 words at ~0.35 s/word, separated by 0.9 s pauses."""
    words, t = [], start
    for i in range(n_sentences):
        for tok in FAKE_SENTENCES[i % len(FAKE_SENTENCES)].split():
            words.append(Word(tok, round(t, 3), round(t + word_gap * 0.9, 3)))
            t += word_gap
        t += sentence_gap - word_gap
    return words


class FakeTranscriber:
    def __init__(self, n_sentences: int = 10):
        self.n = n_sentences

    def transcribe(self, audio_path: Path) -> list[Word]:
        return fake_words(self.n)


class FakeLLM:
    """Builds a valid script for the STRUCTURE named in the prompt from the numbered transcript in the prompt.
    ``fail_first=True`` first returns an invalid reply, to exercise the retry-with-feedback loop."""

    def __init__(self, fail_first: bool = False, target_total_s: float = 44.0):
        self.fail_first, self.calls, self.target = fail_first, 0, target_total_s
        self.last_messages: list[dict] = []

    def complete(self, messages: list[dict], schema: dict) -> str:
        self.calls += 1
        self.last_messages = messages
        if self.fail_first and self.calls == 1:
            return json.dumps({"structure": "nope", "segments": []})
        user = messages[-1]["content"]
        if user.startswith("CLIP PLAN"):
            return self._clip_plan(user)
        if user.startswith("PLAYBOOK BUILD"):
            return json.dumps({k: [f"{k} pattern {i}" for i in range(1, 7)] for k in
                               ["principles", "hook_patterns", "title_patterns", "length_and_pacing", "avoid",
                                "example_hooks"]})
        structure = re.search(r"STRUCTURE: (\w+)", user).group(1)  # type: ignore[union-attr]
        sents = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in
                 re.finditer(r"\[S(\d+) ([\d.]+)\u2013([\d.]+)[\] ]", user)]
        tpl = template(structure)
        n_clips = tpl.count("clip")
        per_clip = 2  # sentences per clip (~6-7 s)
        segs, nxt = [], 0
        clip_dur = 0.0
        clips = []
        for _ in range(n_clips):
            ids = list(range(nxt, nxt + per_clip))
            nxt += per_clip + 1
            d = sents[ids[-1]][2] - sents[ids[0]][1]
            clips.append(ids)
            clip_dur += d
        n_narr = tpl.count("narration")
        words_each = int(max(8, min(44, (self.target - clip_dur) * 2.6 / n_narr)))
        topics = ["transit plan", "city budget", "public vote", "construction delay", "audit results"]
        ci = ni = 0
        for t in tpl:
            if t == "clip":
                segs.append({"type": "clip", "sentence_ids": clips[ci]}); ci += 1
            else:
                body = " ".join(["Here is the added context about the plan and the numbers behind it"] * 6).split()
                body = body[:words_each - 1]
                end = "?" if (structure == "two_sides" and ni == n_narr - 1) else "."
                segs.append({"type": "narration", "text": " ".join(body) + end,
                             "image_query": topics[ni % len(topics)]}); ni += 1
        return json.dumps({
            "structure": structure, "topic_title": "Transit plan showdown",
            "segments": segs,
            "metadata": {"youtube_title": "The transit plan fight explained",
                         "youtube_description": "What the council vote means and what the numbers say.",
                         "tiktok_caption": "Transit plan vote: what they did not tell you",
                         "instagram_caption": "Transit plan vote, explained in 45 seconds",
                         "hashtags": ["transit", "#news", "citycouncil"]}})


    @staticmethod
    def _clip_plan(user: str) -> str:
        """Greedy: consecutive sentences until each clip reaches the minimum length; up to the allowed count."""
        lo, hi = (float(x) for x in re.search(r"(\d+)-(\d+) seconds", user).groups())  # type: ignore[union-attr]
        max_n = int(re.search(r"Pick 1 to (\d+)", user).group(1))  # type: ignore[union-attr]
        sents = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in
                 re.finditer(r"\[S(\d+) ([\d.]+)\u2013([\d.]+)[\] ]", user)]
        clips, cur = [], []
        for sid, st, en in sents:
            cur.append((sid, st, en))
            dur = cur[-1][2] - cur[0][1]
            if dur > hi:
                cur = [(sid, st, en)]
            elif dur >= lo:
                clips.append([c[0] for c in cur]); cur = []
                if len(clips) == max_n:
                    break
        out = []
        for n, ids in enumerate(clips, 1):
            out.append({"sentence_ids": ids, "visuals": [{"sentence_id": ids[1], "subject": f"Person {n}",
                                                         "search": f"person {n} photo"}],
                        "hook_title": f"Moment {n}: the part everyone missed",
                        "score": max(1, 9 - n), "reason": "Clear question and a strong answer.",
                        "metadata": {"youtube_title": f"The moment everyone missed #{n}",
                                     "youtube_description": "A highlight from the full video.",
                                     "tiktok_caption": "Wait for the answer", "instagram_caption": "Wait for it",
                                     "hashtags": ["clips", "#highlights"]}})
        return json.dumps({"clips": out})


class FakeTTS:
    """Writes a modulated tone (not speech) with 0.15 s leading silence and 0.1 s trailing silence at 2.6 w/s."""

    SR = 24000

    def __init__(self, wps: float = 2.6, lead: float = 0.15, tail: float = 0.10):
        self.wps, self.lead, self.tail = wps, lead, tail

    def synthesize(self, text: str, out_path: Path) -> TTSResult:
        out_path = out_path.with_suffix(".wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        speech = max(count_words(text) / self.wps, 0.5)
        n_lead, n_sp, n_tail = (int(x * self.SR) for x in (self.lead, speech, self.tail))
        t = np.arange(n_sp) / self.SR
        env = 0.5 + 0.5 * np.sin(2 * math.pi * 3.0 * t)
        sig = 0.25 * env * np.sin(2 * math.pi * 180 * t) + 0.1 * np.sin(2 * math.pi * 540 * t)
        pcm = np.concatenate([np.zeros(n_lead), sig, np.zeros(n_tail)])
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(self.SR)
            w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
        dur = len(pcm) / self.SR
        return TTSResult(out_path, estimate_word_timings(text, dur, self.lead, self.tail), dur)


class FakeImageProvider:
    """Generates a card image per query and records a synthetic 'licence' (CC0, generated)."""

    def __init__(self, width: int = 540, height: int = 960):
        self.w, self.h = width, height

    def find(self, query: str, out_dir: Path, stem: str) -> ImageResult | None:
        p = make_title_card(query, out_dir / f"{stem}.png", self.w, self.h)
        return ImageResult(p, "CC0 (generated test image)", "shorts_pipeline.fakes", f"fake://{stem}", query, "fake")


class ScriptedFaceTracker:
    """Returns boxes from a script: callable(frame_index, frame) -> list of (x, y, w, h) in pixels."""

    def __init__(self, fn=None):
        self.i = 0
        self.fn = fn or (lambda i, frame: [(int(frame.shape[1] * (0.25 + 0.02 * i)), 60, 60, 60)])

    def detect(self, frame) -> list[tuple[int, int, int, int]]:
        i, self.i = self.i, self.i + 1
        return self.fn(i, frame)


class NoFaceTracker:
    def detect(self, frame) -> list[tuple[int, int, int, int]]:
        return []


class FakeDiscoverer:
    """Yields one candidate whose footage is a synthetic local file (see make_synthetic_source)."""

    def __init__(self, channel_id: str, video_id: str = "demo-video-1", duration_s: float = 40.0):
        self.cid, self.vid, self.dur = channel_id, video_id, duration_s

    def candidates(self, niche_keywords: list[str], channel_ids: list[str]) -> list[Candidate]:
        return [Candidate(self.vid, self.cid, "Transit plan showdown at city hall", self.dur, views=10000,
                          published_at="2026-12-01T00:00:00Z", heatmap=None)]
