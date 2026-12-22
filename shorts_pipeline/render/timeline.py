"""Timeline: ordered segments with start offsets and absolute word timings built from REAL durations."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import Budget
from ..transcribe import Word


class BudgetError(RuntimeError):
    """The assembled video violates the duration/share budget. We fail the video rather than silently cut."""


@dataclass
class TimedWord:
    text: str
    start: float
    end: float


@dataclass
class SegmentPart:
    """Input for one segment, in its own time base.

    ``words`` are in the part's native time base and ``time_origin`` is subtracted: for narration it is the
    leading-silence trim (TTS word times are relative to the untrimmed file); for clips it is clip_start
    (transcript words are in source time), i.e. absolute = segment_start + (word_time - origin).
    """
    kind: str  # narration | clip
    duration: float  # real, frame-quantised duration in seconds
    words: list[Word] = field(default_factory=list)
    time_origin: float = 0.0
    text: str = ""
    audio_path: Path | None = None
    image_path: Path | None = None
    clip_start: float = 0.0
    clip_end: float = 0.0
    credit: str | None = None


@dataclass
class TimelineSegment:
    index: int
    kind: str
    start: float
    duration: float
    text: str
    words: list[TimedWord]
    audio_path: Path | None = None
    image_path: Path | None = None
    clip_start: float = 0.0
    clip_end: float = 0.0
    credit: str | None = None

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Timeline:
    segments: list[TimelineSegment]
    total: float
    fps: int

    def all_words(self) -> list[TimedWord]:
        return [w for s in self.segments for w in s.words]

    def narration_seconds(self) -> float:
        return sum(s.duration for s in self.segments if s.kind == "narration")

    def clip_seconds(self) -> float:
        return sum(s.duration for s in self.segments if s.kind == "clip")


def quantize(seconds: float, fps: int) -> float:
    """Round a duration to a whole number of frames (>= 1 frame)."""
    return max(1, round(seconds * fps)) / fps


def build_timeline(parts: list[SegmentPart], fps: int, budget: Budget, check: bool = True) -> Timeline:
    if not parts:
        raise BudgetError("no segments")
    segs: list[TimelineSegment] = []
    t = 0.0
    for i, p in enumerate(parts):
        if p.kind not in ("narration", "clip"):
            raise ValueError(f"bad segment kind {p.kind!r}")
        if p.duration <= 0:
            raise BudgetError(f"segment {i} has non-positive duration")
        dur = quantize(p.duration, fps)
        words: list[TimedWord] = []
        for w in p.words:
            rs, re_ = w.start - p.time_origin, w.end - p.time_origin
            if re_ <= 0 or rs >= dur:  # outside this segment (e.g. in the pad/trim)
                continue
            rs, re_ = max(rs, 0.0), min(re_, dur)
            words.append(TimedWord(w.text, round(t + rs, 4), round(t + re_, 4)))
        segs.append(TimelineSegment(i, p.kind, round(t, 6), dur, p.text, words, p.audio_path, p.image_path,
                                    p.clip_start, p.clip_end, p.credit))
        t += dur
    tl = Timeline(segs, round(t, 6), fps)
    if check:
        check_budget(tl, budget)
    return tl


def check_budget(tl: Timeline, b: Budget) -> None:
    if not b.min_total_s <= tl.total <= b.max_total_s:
        raise BudgetError(f"total duration {tl.total:.2f}s outside {b.min_total_s:g}-{b.max_total_s:g}s")
    if tl.narration_seconds() / tl.total < b.min_narration_share - 1e-9:
        raise BudgetError(f"narration is {tl.narration_seconds() / tl.total:.0%} of runtime; need >= {b.min_narration_share:.0%}")
    if tl.clip_seconds() / tl.total > b.max_clip_share + 1e-9:
        raise BudgetError(f"borrowed clips are {tl.clip_seconds() / tl.total:.0%} of runtime; max {b.max_clip_share:.0%}")
    for s in tl.segments:
        if s.kind == "clip":
            if not (b.clip_min_s - b.clip_tolerance_s) <= s.duration <= (b.clip_max_s + b.clip_tolerance_s):
                raise BudgetError(f"clip segment {s.index} lasts {s.duration:.2f}s; allowed "
                                  f"{b.clip_min_s:g}-{b.clip_max_s:g}s")
            if not s.credit:
                raise BudgetError(f"clip segment {s.index} has no credit text (rule 5)")
