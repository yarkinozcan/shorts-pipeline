"""`try`: run the pipeline on ONE video you point at (a YouTube URL or a local file), like a paste-a-link clipper.

Rule 1 still holds:
- A YouTube URL is only processed if its channel is in sources.yaml. Otherwise the command stops before
  downloading anything and prints the snippet to add once you have the rights evidence.
- A local file is treated as footage you declare rights to (``--rights own`` by default, or ``permission`` /
  ``cc_by`` with ``--evidence``).

``--fake`` swaps the transcriber, LLM, TTS and image search for the offline fakes, so the cropping, subtitles,
audio and rendering can be checked on real footage before Whisper / Ollama / TTS are installed. The words in a
``--fake`` video are placeholder text, not what the speaker says.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config, NicheCfg
from .discover import Candidate, choose_window, parse_heatmap
from .pipeline import Deps, Pipeline, PipelineError
from .render import ffmpeg as ff
from .sources import TEST_EVIDENCE, TEST_ONLY, Source, SourceRegistry

log = logging.getLogger("shorts_pipeline.trial")

TRY_NICHE = "try"
LOCAL_CHANNEL = "local-file"
_YT_PATTERNS = [
    re.compile(r"(?:youtube\.com/watch\?(?:.*&)?v=)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtu\.be/)([A-Za-z0-9_-]{11})"),
    re.compile(r"(?:youtube\.com/(?:shorts|live|embed)/)([A-Za-z0-9_-]{11})"),
]


class TryError(RuntimeError):
    pass


def youtube_id(target: str) -> str | None:
    for p in _YT_PATTERNS:
        m = p.search(target)
        if m:
            return m.group(1)
    return None


@dataclass
class TryTarget:
    candidate: Candidate
    window: tuple[float, float]
    sources: SourceRegistry


class FixedDiscoverer:
    """Discoverer that always returns the one video the user pointed at."""

    def __init__(self, cand: Candidate):
        self.cand = cand

    def candidates(self, niche_keywords, channel_ids):  # noqa: ARG002 - protocol signature
        return [self.cand]


def _window(duration: float, heatmap, start: float | None, niche: NicheCfg) -> tuple[float, float]:
    length = niche.window_before_s + niche.window_after_s
    if start is not None:
        if start < 0 or start >= duration:
            raise TryError(f"--start {start} is outside the video (0-{duration:.0f}s)")
        return start, min(duration, start + length)
    w = choose_window(duration, heatmap, "middle", niche.window_before_s, niche.window_after_s)
    if w is None:  # cannot happen with fallback "middle", kept for safety
        raise TryError("could not choose a window; pass --start")
    return w


def target_from_file(path: Path, rights: str, evidence: str | None, credit: str | None,
                     start: float | None, niche: NicheCfg) -> TryTarget:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise TryError(f"file not found: {path}")
    if rights != "own" and not evidence:
        raise TryError(f"--rights {rights} needs --evidence (a permission email path, licence URL, ...)")
    evidence = evidence or f"Operator declared own footage via `try` for local file {path.name}"
    duration = ff.duration(path)
    digest = hashlib.sha1(f"{path}:{path.stat().st_mtime_ns}".encode()).hexdigest()[:10]
    video_id = f"file-{digest}-{time.strftime('%H%M%S')}"
    credit = credit or path.stem
    src = Source(channel_id=LOCAL_CHANNEL, name=credit, rights_basis=rights, evidence=evidence,
                 credit_text=credit, local_files={video_id: str(path)})
    cand = Candidate(video_id=video_id, channel_id=LOCAL_CHANNEL, title=path.stem, duration_s=duration)
    return TryTarget(cand, _window(duration, None, start, niche), SourceRegistry([src]))


def target_from_url(url: str, sources: SourceRegistry, start: float | None, niche: NicheCfg,
                    test_mode: bool = False) -> TryTarget:
    vid = youtube_id(url)
    if vid is None:
        raise TryError("not a YouTube video URL (watch?v=, youtu.be/, /shorts/ or /live/) and not an existing file")
    proc = ff.run_cmd([sys.executable, "-m", "yt_dlp", "-J", "--skip-download", "--no-playlist",
                       f"https://www.youtube.com/watch?v={vid}"], timeout=180)
    info = json.loads(proc.stdout.decode("utf-8"))
    channel_id = info.get("channel_id") or ""
    if not channel_id:
        raise TryError("yt-dlp reported no channel id for this video")
    if not sources.is_allowed(channel_id) and test_mode:
        name = info.get("channel") or channel_id
        log.warning("TEST MODE: %s (%s) is not in sources.yaml; using it for a private test. "
                    "Its Shorts are marked test_only and cannot be approved or published.", name, channel_id)
        sources = sources.with_source(Source(channel_id=channel_id, name=name, rights_basis=TEST_ONLY,
                                             evidence=TEST_EVIDENCE, credit_text=name))
    if not sources.is_allowed(channel_id):
        raise TryError(
            f"channel {info.get('channel') or '?'} ({channel_id}) is not in sources.yaml, so nothing was downloaded.\n"
            "If you own it, have written permission, or the video is Creative Commons BY, add:\n\n"
            f"  - channel_id: {channel_id}\n    name: \"{info.get('channel') or ''}\"\n"
            "    rights_basis: own | permission | cc_by\n"
            "    evidence: \"<link or file proving the right>\"\n"
            f"    credit_text: \"{info.get('channel') or ''}\"\n\n"
            "Only testing on your PC? Turn on test mode (app: 'Any channel (testing)'; CLI: --test-mode).")
    heat = parse_heatmap(info.get("heatmap")) or None
    duration = float(info.get("duration") or 0)
    if duration <= 0:
        raise TryError("yt-dlp reported no duration (live stream or unavailable video?)")
    cand = Candidate(video_id=vid, channel_id=channel_id, title=info.get("title") or vid, duration_s=duration,
                     views=int(info.get("view_count") or 0), heatmap=heat, url=f"https://www.youtube.com/watch?v={vid}")
    return TryTarget(cand, _window(duration, heat, start, niche), sources)


class TryPipeline(Pipeline):
    """Pipeline whose discover stage records the chosen video instead of searching channels."""

    def __init__(self, *a, target: TryTarget, **kw):
        super().__init__(*a, **kw)
        self.target = target

    def _stage_discover(self, key, niche, work: Path) -> None:
        c = self.target.candidate
        if not self.sources.is_allowed(c.channel_id):
            raise PipelineError(f"channel {c.channel_id} is not allowlisted")
        (work / "candidate.json").write_text(json.dumps({"candidate": c.to_dict(), "window": list(self.target.window)},
                                                        indent=2, ensure_ascii=False), encoding="utf-8")
        self.db.upsert_video(key, niche.name, source_video_id=c.video_id, channel_id=c.channel_id, title=c.title)
        log.info("try: %s window %.1f-%.1f", c.video_id, *self.target.window)


def try_niche(cfg: Config, topic: str | None) -> NicheCfg:
    n = cfg.niches.get(TRY_NICHE) or NicheCfg(name=TRY_NICHE)
    from .pipeline import window_params
    n = n.model_copy(update={"min_source_duration_s": 0.0,
                             "description": topic or n.description or "commentary on this video"})
    before, after = window_params(cfg, n)
    n = n.model_copy(update={"window_before_s": before, "window_after_s": after})
    cfg.niches[TRY_NICHE] = n
    return n


def build_try_deps(cfg: Config, target: TryTarget, fake: bool) -> Deps:
    from .render.video import make_face_tracker

    disc = FixedDiscoverer(target.candidate)
    if fake:
        from .fakes import FakeImageProvider, FakeLLM, FakeTTS, FakeTranscriber
        return Deps(discoverer=disc, transcriber=FakeTranscriber(10), llm=FakeLLM(), tts=FakeTTS(),
                    images=[FakeImageProvider(cfg.profile.width, cfg.profile.height)],
                    face_tracker=make_face_tracker(cfg.face))
    from .pipeline import build_real_deps
    return build_real_deps(cfg, discoverer=disc)
