"""Compose the final video from resolved segment specs: audio first (real durations), timeline + budget check,
then video segments, concat, and a single caption-burn + mux pass."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from ..transcribe import Word
from . import audio as au
from . import ffmpeg as ff
from . import video as vd
from .subtitles import build_ass
from .timeline import SegmentPart, Timeline, build_timeline, quantize

log = logging.getLogger("shorts_pipeline.compose")


@dataclass
class NarrationSpec:
    text: str
    tts_path: Path
    tts_words: list[Word]
    image_path: Path


@dataclass
class ClipSpec:
    start: float
    end: float
    credit: str
    words: list[Word] = field(default_factory=list)  # transcript words (source time) inside the clip
    layout: str = "speaker"  # speaker | stack | wide (see video.render_clip_segment)


@dataclass
class BrollItem:
    """A photo shown as a card while ``label`` is talked about (source time ``src_t``, in clip part ``part``)."""
    path: Path
    label: str
    part: int
    src_t: float


def _has_audio(path: Path) -> bool:
    return "audio" in ff.stream_summary(path)


def _silence_wav(out: Path, length: float, rate: int) -> None:
    ff.ffmpeg(["-f", "lavfi", "-i", f"anullsrc=r={rate}:cl=stereo", "-t", f"{length:.4f}", "-c:a", "pcm_s16le", out])


def render_final(specs: list[NarrationSpec | ClipSpec], source: Path, out: Path, work: Path, cfg: Config,
                 tracker: vd.FaceTracker) -> Timeline:
    prof, ac = cfg.profile, cfg.audio
    work.mkdir(parents=True, exist_ok=True)
    src_has_audio = _has_audio(source)

    # ---- 1. audio per segment, real durations -------------------------------------------------
    parts: list[SegmentPart] = []
    for i, sp in enumerate(specs):
        wav = work / f"seg{i:02d}.wav"
        if isinstance(sp, NarrationSpec):
            lead, end = au.find_voiced_span(sp.tts_path, ac.silence_db)
            length = quantize(max(end - lead, 1.0 / prof.fps), prof.fps)
            au.make_segment_audio(sp.tts_path, wav, start=lead, length=length, target_lufs=ac.segment_target_lufs,
                                  short_threshold_s=ac.short_segment_s, rate=prof.audio_rate)
            parts.append(SegmentPart("narration", length, sp.tts_words, lead, sp.text, wav, sp.image_path))
        else:
            length = quantize(sp.end - sp.start, prof.fps)
            if src_has_audio:
                au.make_segment_audio(source, wav, start=sp.start, length=length,
                                      target_lufs=ac.segment_target_lufs, short_threshold_s=ac.short_segment_s,
                                      rate=prof.audio_rate)
            else:
                _silence_wav(wav, length, prof.audio_rate)
            parts.append(SegmentPart("clip", length, sp.words, sp.start, "", wav, None, sp.start, sp.end, sp.credit))

    # ---- 2. timeline + budget (fails the video instead of silently cutting) -------------------
    tl = build_timeline(parts, prof.fps, cfg.budget)

    # ---- 3. video segments -------------------------------------------------------------------
    vids: list[Path] = []
    for seg, sp in zip(tl.segments, specs):
        vp = work / f"seg{seg.index:02d}.mp4"
        if isinstance(sp, NarrationSpec):
            vd.render_image_segment(sp.image_path, seg.duration, vp, prof)
        else:
            crop = vd.analyze_clip_faces(source, sp.start, seg.duration, tracker, cfg.face)
            log.info("clip %d: %s", seg.index, "face-follow crop" if crop else "blurred-background fallback")
            vd.render_clip_segment(source, sp.start, seg.duration, vp, prof, crop)
        vids.append(vp)
    silent = vd.concat_videos(vids, work / "video_silent.mp4")

    # ---- 4. master audio + captions + one burn pass ------------------------------------------
    cat = au.concat_wavs([s.audio_path for s in tl.segments if s.audio_path], work / "audio_cat.wav")
    master = work / "audio_master.wav"
    au.master_loudnorm(cat, master, ac.master_lufs, ac.true_peak, rate=prof.audio_rate)
    ass = work / "captions.ass"
    ass.write_text(build_ass(tl, prof.width, prof.height, cfg.subtitles, cfg.language), encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    vd.burn_and_mux(silent, master, ass, out, prof, tl.total)
    return tl


def render_clip_short(clip: "ClipSpec | list[ClipSpec]", source: Path, out: Path, work: Path, cfg: Config,
                      tracker: vd.FaceTracker, hook: str | None = None,
                      broll: list[BrollItem] | None = None) -> Timeline:
    """`format: clips`: one or more cuts of the source played back to back (e.g. the host's question, then a
    jump cut to the answer). Each part gets its own speaker framing; the speaker's own words are the subtitles,
    with an optional hook title at the top. Loudness-normalised. No narration, no budget check."""
    prof, ac = cfg.profile, cfg.audio
    work.mkdir(parents=True, exist_ok=True)
    clips = clip if isinstance(clip, list) else [clip]
    has_audio = _has_audio(source)
    parts: list[SegmentPart] = []
    for i, c in enumerate(clips):
        length = quantize(c.end - c.start, prof.fps)
        wav = work / f"part{i}.wav"
        if has_audio:
            au.make_segment_audio(source, wav, start=c.start, length=length, target_lufs=ac.segment_target_lufs,
                                  short_threshold_s=ac.short_segment_s, rate=prof.audio_rate)
        else:
            _silence_wav(wav, length, prof.audio_rate)
        parts.append(SegmentPart("clip", length, c.words, c.start, "", wav, None, c.start, c.end, c.credit))
    tl = build_timeline(parts, prof.fps, cfg.budget, check=False)
    vids: list[Path] = []
    layouts_used: list[str] = []
    info = ff.stream_summary(source).get("video", {})
    sw, sh = int(info.get("width", 1920)), int(info.get("height", 1080))
    for i, (seg, c) in enumerate(zip(tl.segments, clips)):
        layout = c.layout if c.layout in vd.LAYOUTS + ("auto",) else "auto"
        scan = None if layout == "wide" else vd.scan_faces(source, c.start, seg.duration, tracker, cfg.face)
        chosen = vd.decide_layout(scan) if layout == "auto" else layout
        split = vd.split_crops(scan, prof, cfg.face.split_face_fill) if chosen == "split" and scan else None
        if chosen == "split" and split is None:
            chosen = "speaker"  # fewer than two people on screen
        crop = None
        if chosen in ("speaker", "stack") and scan is not None:
            fill = cfg.face.stack_face_fill if chosen == "stack" else cfg.face.speaker_face_fill
            crop = vd.crop_from_scan(scan, cfg.face, aspect=vd.layout_aspect(chosen, prof, sw, sh), face_fill=fill)
        label = f"part {i + 1}/{len(clips)} " if len(clips) > 1 else ""
        log.info("clip %s%.1f-%.1fs: %s layout%s, %s", label, c.start, c.end, chosen,
                 " (auto)" if layout == "auto" else "",
                 "two people" if split else ("follows the speaker" if crop else "no face tracking"))
        layouts_used.append(chosen)
        vp = work / f"part{i}.mp4"
        try:
            vd.render_clip_segment(source, c.start, seg.duration, vp, prof, crop, chosen, split)
        except ff.CommandError as e:
            if chosen == "wide":
                raise
            log.warning("%s layout failed (%s); using the wide layout for this part", chosen,
                        str(e).splitlines()[-1][:200])
            vd.render_clip_segment(source, c.start, seg.duration, vp, prof, None, "wide")
        vids.append(vp)
    video = vids[0] if len(vids) == 1 else vd.concat_videos(vids, work / "video_silent.mp4")
    labels: list[tuple[str, float, float]] = []
    if broll:
        cards = []
        for b in broll:
            if not 0 <= b.part < len(tl.segments):
                continue
            seg = tl.segments[b.part]
            t0 = seg.start + max(0.0, b.src_t - clips[b.part].start)
            if hook and cfg.clips.hook_seconds > 0:
                t0 = max(t0, cfg.clips.hook_seconds + 0.2)  # the hook title and a card would overlap
            t1 = min(t0 + cfg.clips.broll_seconds, seg.start + seg.duration)
            if t1 - t0 >= 1.0 and not any(t0 < e and s < t1 for _, s, e in cards):
                cards.append((b.path, t0, t1))
                labels.append((b.label, t0, t1))
        if cards:
            log.info("photo cards: %s", ", ".join(f"{lbl} at {t0:.1f}s" for lbl, t0, _ in labels))
            try:
                video = vd.overlay_broll(video, cards, work / "video_broll.mp4", prof)
            except ff.CommandError as e:
                log.warning("photo cards skipped (%s)", str(e).splitlines()[-1][:200])
                labels = []
    wav = parts[0].audio_path if len(parts) == 1 else au.concat_wavs([p.audio_path for p in parts],
                                                                      work / "audio_cat.wav")
    master = work / "audio_master.wav"
    au.master_loudnorm(wav, master, ac.master_lufs, ac.true_peak, rate=prof.audio_rate)
    ass = work / "captions.ass"
    st = cfg.subtitles
    font = vd.prepare_font(st.font, st.font_url, st.font_fallback, cfg.face.model_dir, work)
    ass.write_text(build_ass(tl, prof.width, prof.height, st, cfg.language, hook,
                             cfg.clips.hook_seconds, labels, font), encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    vd.burn_and_mux(video, master, ass, out, prof, tl.total)
    tl.layouts = layouts_used  # type: ignore[attr-defined]
    return tl
