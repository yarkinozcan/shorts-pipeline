"""Pipeline orchestration: discover -> acquire -> transcribe -> script -> assets -> render -> review.

Each stage persists its output as JSON in work/<key>/ and is recorded in ``stage_runs``; ``run`` resumes a
failed/interrupted video from the first non-completed stage. The pipeline stops at the review queue and never
publishes anything.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import review as rv
from .acquire import acquire_slice
from .assets import ImageProvider, TTS, fetch_image, make_title_card
from .config import Config
from .db import Database
from .languages import get_language
from .discover import Candidate, Discoverer, choose_window, rank
from .render import ffmpeg as ff
from .render import video as vd
from .clipplan import generate_clip_plan, heat_between, sentence_heat
from .playbook import load_for_prompt as load_playbook
from .playbook import load_length
from .render.compose import BrollItem, ClipSpec, NarrationSpec, render_clip_short, render_final
from .render.video import FaceTracker
from .script import LLM, generate_script, resolve_clip
from .sources import SourceRegistry
from .structures import STRUCTURES
from .transcribe import Sentence, Transcriber, Word, group_sentences
from .utils import sha256_file

log = logging.getLogger("shorts_pipeline.pipeline")

STAGES = ["discover", "acquire", "transcribe", "script", "assets", "render", "review"]
CLIP_STAGES = ["discover", "acquire", "transcribe", "speakers", "plan", "clips"]  # format: clips (no narration)


class PipelineError(RuntimeError):
    pass


@dataclass
class Deps:
    discoverer: Discoverer
    transcriber: Transcriber
    llm: LLM
    tts: TTS
    images: list[ImageProvider]
    face_tracker: FaceTracker
    heatmap_fetcher: Callable[[str], list[dict] | None] | None = None


def choose_structure(weights: dict[str, float], previous: str | None, rng: random.Random) -> str:
    """Weighted random choice that is never equal to ``previous`` (falls back to uniform among the others)."""
    pool = {k: w for k, w in weights.items() if k in STRUCTURES and w > 0 and k != previous}
    if not pool:
        pool = {k: 1.0 for k in STRUCTURES if k != previous}
    names = sorted(pool)
    return rng.choices(names, weights=[pool[n] for n in names], k=1)[0]


def _wj(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _rj(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Pipeline:
    def __init__(self, cfg: Config, sources: SourceRegistry, db: Database, deps: Deps,
                 rng: random.Random | None = None):
        self.cfg, self.sources, self.db, self.deps = cfg, sources, db, deps
        self.rng = rng or random.Random()

    # ---- driver ---------------------------------------------------------------
    def run(self, niche_name: str, allow_default_niche: bool = False) -> str:
        niche = self.cfg.niche(niche_name, allow_default=allow_default_niche)
        row = self.db.resumable_video(niche.name)
        if row:
            key = row["video_key"]
            log.info("resuming %s", key)
        else:
            key = f"{niche.name}-{time.strftime('%Y%m%d-%H%M%S')}"
            n = 1
            while self.db.get_video(key):
                n += 1
                key = f"{niche.name}-{time.strftime('%Y%m%d-%H%M%S')}-{n}"
        self.db.upsert_video(key, niche.name, status="running")
        work = self.cfg.work_dir / key
        work.mkdir(parents=True, exist_ok=True)
        for stage in (CLIP_STAGES if self.cfg.format == "clips" else STAGES):
            if self.db.stage_status(key, stage) == "completed":
                log.info("[%s] already completed; skipping", stage)
                continue
            log.info("[%s] starting", stage)
            self.db.set_stage(key, stage, "running")
            try:
                getattr(self, f"_stage_{stage}")(key, niche, work)
            except Exception as e:
                self.db.set_stage(key, stage, "failed", str(e)[:1000])
                self.db.upsert_video(key, niche.name, status="failed")
                log.error("[%s] failed: %s", stage, e)
                raise
            self.db.set_stage(key, stage, "completed")
        return key

    # ---- stages ---------------------------------------------------------------
    def _stage_discover(self, key, niche, work: Path) -> None:
        ids = [c for c in (niche.channel_ids or self.sources.channel_ids()) if self.sources.is_allowed(c)]
        if not ids:
            raise PipelineError("no allowlisted channels for this niche (check sources.yaml / niche.channel_ids)")
        cands = self.deps.discoverer.candidates(niche.keywords, ids)
        ranked = rank(cands, niche.keywords, self.sources, self.db.used_source_ids(niche.name),
                    min_duration=niche.min_source_duration_s)
        for c in ranked:
            hm = c.heatmap
            if hm is None and self.deps.heatmap_fetcher:
                try:
                    hm = self.deps.heatmap_fetcher(c.video_id)
                except Exception as e:  # network/yt-dlp problems must not kill discovery
                    log.warning("heatmap fetch failed for %s: %s", c.video_id, e)
            before, after = window_params(self.cfg, niche)
            window = choose_window(c.duration_s, hm, niche.heatmap_fallback, before, after)
            if window is None:
                log.info("skipping %s: no heatmap and fallback=skip", c.video_id)
                continue
            _wj(work / "candidate.json", {"candidate": c.to_dict(), "window": list(window)})
            self.db.upsert_video(key, niche.name, source_video_id=c.video_id, channel_id=c.channel_id, title=c.title)
            log.info("chose %s window %.1f-%.1f", c.video_id, *window)
            return
        raise PipelineError("no usable candidate (all filtered by allowlist, reuse, duration or heatmap policy)")

    def _stage_acquire(self, key, niche, work: Path) -> None:
        info = _rj(work / "candidate.json")
        c = info["candidate"]
        acquire_slice(self.sources, c["channel_id"], c["video_id"], tuple(info["window"]), work / "source.mp4",
                      self.cfg.profile.fps)

    def _stage_transcribe(self, key, niche, work: Path) -> None:
        wav = work / "source_16k.wav"
        ff.ffmpeg(["-i", work / "source.mp4", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav])
        words = self.deps.transcriber.transcribe(wav)
        sentences = group_sentences(words)
        if len(sentences) < 4:
            raise PipelineError(f"transcript too short ({len(sentences)} sentences)")
        _wj(work / "transcript.json", [s.to_dict() for s in sentences])

    def _sentences(self, work: Path) -> list[Sentence]:
        return [Sentence.from_dict(d) for d in _rj(work / "transcript.json")]

    def _stage_script(self, key, niche, work: Path) -> None:
        row = self.db.get_video(key)
        structure = row["structure"] or choose_structure(
            niche.structure_weights, self.db.last_structure(niche.name, exclude_key=key), self.rng)
        self.db.upsert_video(key, niche.name, structure=structure)
        sentences = self._sentences(work)
        script = generate_script(self.deps.llm, structure, niche.description, sentences, self.cfg.budget,
                                 language=get_language(self.cfg.language).name)
        src_dur = ff.duration(work / "source.mp4")
        clips = []
        for seg in script["segments"]:
            if seg["type"] == "clip":
                rc = resolve_clip(seg["sentence_ids"], sentences, self.cfg.clip_pad_start_s, self.cfg.clip_pad_end_s, src_dur)
                clips.append({"sentence_ids": rc.sentence_ids, "start": rc.start, "end": rc.end})
        _wj(work / "script.json", {"script": script, "clips": clips})

    def _stage_assets(self, key, niche, work: Path) -> None:
        sj = _rj(work / "script.json")
        out = []
        prof = self.cfg.profile
        for i, seg in enumerate(sj["script"]["segments"]):
            if seg["type"] != "narration":
                continue
            tts = self.deps.tts.synthesize(seg["text"], work / "tts" / f"n{i:02d}")
            img = fetch_image(self.deps.images, seg["image_query"], work / "images", f"n{i:02d}")
            if img is None:
                log.warning("no licensed image for %r; generating a title card", seg["image_query"])
                p = make_title_card(seg["image_query"], work / "images" / f"n{i:02d}.png", prof.width, prof.height)
                img_d = {"path": str(p), "license": "generated (no third-party content)", "author": "shorts_pipeline",
                         "source_url": "", "title": seg["image_query"], "provider": "generated"}
            else:
                img_d = img.to_dict()
            self.db.add_asset(key, "image", img_d["path"], img_d["license"], img_d["author"], img_d["source_url"],
                              img_d["title"])
            out.append({"index": i, "tts_path": str(tts.path), "tts_duration": tts.duration,
                        "tts_words": [w.to_dict() for w in tts.words], "image": img_d})
        _wj(work / "assets.json", out)

    def _stage_render(self, key, niche, work: Path) -> None:
        sj, aj = _rj(work / "script.json"), _rj(work / "assets.json")
        cand = _rj(work / "candidate.json")["candidate"]
        source = self.sources.require(cand["channel_id"])
        sentences = self._sentences(work)
        all_words = [w for s in sentences for w in s.words]
        by_idx = {a["index"]: a for a in aj}
        clip_iter = iter(sj["clips"])
        specs: list = []
        for i, seg in enumerate(sj["script"]["segments"]):
            if seg["type"] == "narration":
                a = by_idx[i]
                specs.append(NarrationSpec(seg["text"], Path(a["tts_path"]), [Word(**w) for w in a["tts_words"]],
                                           Path(a["image"]["path"])))
            else:
                c = next(clip_iter)
                ws = [w for w in all_words if w.end > c["start"] and w.start < c["end"]]
                specs.append(ClipSpec(c["start"], c["end"], source.credit_text, ws))
        tl = render_final(specs, work / "source.mp4", work / "final.mp4", work / "render", self.cfg, self.deps.face_tracker)
        _wj(work / "timeline.json", {"total": tl.total, "segments": [
            {"index": s.index, "kind": s.kind, "start": s.start, "duration": s.duration, "text": s.text}
            for s in tl.segments]})

    # ---- format: clips ----------------------------------------------------------
    def _stage_speakers(self, key, niche, work: Path) -> None:
        """Who says each sentence (A, B, ... by seat position), from lip movement. Best effort: {} on failure."""
        sentences = self._sentences(work)
        try:
            labels = vd.label_sentence_speakers(work / "source.mp4", 0.0, ff.duration(work / "source.mp4"),
                                                [(s.id, s.start, s.end) for s in sentences],
                                                self.deps.face_tracker, self.cfg.face)
        except Exception as e:  # noqa: BLE001 - labels are only a hint
            log.warning("speaker labels skipped (%s)", e)
            labels = {}
        log.info("speaker labels for %d of %d sentences (%s)", len(labels), len(sentences),
                 ", ".join(f"{k}: {v}" for k, v in sorted(Counter(labels.values()).items())) or "none")
        _wj(work / "speakers.json", {str(k): v for k, v in labels.items()})

    def _speakers(self, work: Path) -> dict[int, str]:
        p = work / "speakers.json"
        return {int(k): v for k, v in _rj(p).items()} if p.is_file() else {}

    def _stage_plan(self, key, niche, work: Path) -> None:
        info = _rj(work / "candidate.json")
        heatmap, offset = info["candidate"].get("heatmap"), float(info["window"][0])
        sentences = self._sentences(work)
        by_id = {s.id: s for s in sentences}
        pb_path = find_playbook(self.cfg, niche)
        playbook = load_playbook(pb_path) if pb_path else None
        if pb_path:
            log.info("following playbook %s", pb_path)
        clips_cfg = learned_clips_cfg(self.cfg.clips, load_length(pb_path) if pb_path else None)
        log.info("clip length: %.0f-%.0fs, aiming for about %.0fs", clips_cfg.min_s, clips_cfg.max_s,
                 clips_cfg.target_s or 35)
        plan = generate_clip_plan(
            self.deps.llm, sentences, clips_cfg, niche.description, get_language(self.cfg.language).name,
            playbook=playbook, heat=sentence_heat(sentences, heatmap, offset),
            heat_of_clip=(lambda ids: heat_between(heatmap, offset + by_id[ids[0]].start, offset + by_id[ids[-1]].end))
            if heatmap else None, speakers=self._speakers(work) or None)
        plan["playbook"] = str(pb_path) if pb_path else None
        _wj(work / "clip_plan.json", plan)

    def _stage_clips(self, key, niche, work: Path) -> None:
        plan = _rj(work / "clip_plan.json")
        cand = _rj(work / "candidate.json")["candidate"]
        source = self.sources.require(cand["channel_id"])
        sentences = self._sentences(work)
        all_words = [w for s in sentences for w in s.words]
        src_dur = ff.duration(work / "source.mp4")
        children = [self.render_child(key, niche, work, rank, c, len(plan["clips"]), sentences, all_words, src_dur,
                                      cand, source) for rank, c in enumerate(plan["clips"], 1)]
        _wj(work / "children.json", children)
        self.db.upsert_video(key, niche.name, status="split", title=f"{len(children)} clip(s) from {cand.get('title')}")
        rv.write_queue_index(self.db, self.cfg.review_dir)

    def _fetch_broll(self, c: dict, sentences, rq, cdir: Path) -> tuple[list[BrollItem], list[dict]]:
        """Licensed photos for the people/things the clip names (best effort: a miss just skips the card)."""
        if not self.cfg.clips.broll or not self.deps.images:
            return [], []
        by_id = {s.id: s for s in sentences}
        q_ids = set(c.get("question_ids") or [])
        items, images = [], []
        for k, v in enumerate(c.get("visuals") or []):
            s = by_id.get(v["sentence_id"])
            if s is None:
                continue
            res = fetch_image(self.deps.images, v["search"], cdir / "broll", f"v{k}")
            if res is None:
                log.info("no licensed photo found for %r", v["search"])
                continue
            items.append(BrollItem(res.path, v["subject"], 0 if (rq and s.id in q_ids) else (1 if rq else 0),
                                   s.start))
            images.append(res.to_dict())
        return items, images

    def render_child(self, key, niche, work: Path, rank: int, c: dict, total: int, sentences, all_words,
                     src_dur: float, cand: dict, source) -> dict:
        """Render one Short (<key>-c<rank>) of a clips-mode run and file it for review."""
        child = f"{key}-c{rank}"
        pad_s, pad_e = self.cfg.clip_pad_start_s, self.cfg.clip_pad_end_s
        rc = resolve_clip(c["sentence_ids"], sentences, pad_s, pad_e, src_dur)
        q_ids = c.get("question_ids") or []
        rq = resolve_clip(q_ids, sentences, pad_s, pad_e, src_dur) if q_ids else None
        if rq is not None:
            rq.end = min(rq.end, rc.start)  # never replay the start of the answer
        q_layout = c.get("question_layout") or self.cfg.clips.question_layout
        a_layout = c.get("answer_layout") or self.cfg.clips.answer_layout
        specs = [ClipSpec(r.start, r.end, source.credit_text,
                          [w for w in all_words if w.end > r.start and w.start < r.end], lay)
                 for r, lay in ([(rq, q_layout)] if rq else []) + [(rc, a_layout)]]
        cdir = work / "clips" / f"c{rank}"
        broll, images = self._fetch_broll(c, sentences, rq, cdir)
        tl = render_clip_short(specs, work / "source.mp4", cdir / "final.mp4", cdir, self.cfg,
                               self.deps.face_tracker, c["hook_title"], broll)
        captions = rv.compose_captions(c["metadata"], rv.build_credit_lines(
            [{"credit": source.credit_text, "url": cand.get("url")}], images), disclose_synthetic=False)
        info = {"sentence_ids": rc.sentence_ids, "start": rc.start, "end": rc.end,
                "question": ({"sentence_ids": rq.sentence_ids, "start": rq.start, "end": rq.end} if rq else None)}
        duration = sum(s.end - s.start for s in specs)
        rv.build_clip_review_dir(self.cfg.review_dir, child, cdir / "final.mp4", c, sentences, info, captions,
                                 source, cand.get("url"), rank, total)
        final = self.cfg.review_dir / child / "final.mp4"
        spk = self._speakers(work)
        used_q, used_a = set(q_ids), set(c["sentence_ids"])
        (self.cfg.review_dir / child / "transcript.txt").write_text(
            "Full transcript of the fetched section. Q = used as the question, >> = used as the answer, "
            "spk = who speaks (A, B, ... by seat; - = unsure).\n"
            f"Re-cut: python -m shorts_pipeline.main recut {child} --question 21-22 --answer 23-30\n\n"
            + "\n".join(f"{'Q ' if s.id in used_q else '>>' if s.id in used_a else '  '} [S{s.id} {s.start:6.1f}-"
                        f"{s.end:6.1f} spk={spk.get(s.id, '-')}] {s.text}" for s in sentences) + "\n",
            encoding="utf-8")
        self.db.upsert_video(child, niche.name, status="review", source_video_id=cand["video_id"],
                             channel_id=cand["channel_id"], title=c["metadata"]["youtube_title"],
                             final_path=str(final), final_sha256=sha256_file(final))
        entry = {"key": child, "score": c["score"], "llm_score": c.get("llm_score"),
                         "replay_heat": c.get("replay_heat"), "hook_title": c["hook_title"],
                         "start": rc.start, "end": rc.end, "duration": round(duration, 2),
                         "question": bool(rq), "layouts": getattr(tl, "layouts", []), "final": str(final)}
        log.info("clip %d/%d (score %s): %s", rank, total, c["score"], child)
        return entry

    def _stage_review(self, key, niche, work: Path) -> None:
        sj, aj = _rj(work / "script.json"), _rj(work / "assets.json")
        cand = _rj(work / "candidate.json")["candidate"]
        source = self.sources.require(cand["channel_id"])
        images = [a["image"] for a in aj]
        clips = [{"credit": source.credit_text, "url": cand.get("url")} for _ in sj["clips"]]
        captions = rv.compose_captions(sj["script"]["metadata"], rv.build_credit_lines(clips, images),
                                       self.cfg.publish.disclose_synthetic)
        clip_info = [{"sentence_ids": c["sentence_ids"], "start": c["start"], "end": c["end"]} for c in sj["clips"]]
        rv.build_review_dir(self.cfg.review_dir, key, work / "final.mp4", sj["script"], self._sentences(work),
                            clip_info, images, captions, _rj(work / "timeline.json"), source, cand.get("url"))
        final = self.cfg.review_dir / key / "final.mp4"
        self.db.upsert_video(key, niche.name, status="review", final_path=str(final), final_sha256=sha256_file(final),
                             title=sj["script"]["metadata"]["youtube_title"])
        rv.write_queue_index(self.db, self.cfg.review_dir)


# ---------------------------------------------------------------------------------------------
def build_real_deps(cfg: Config, discoverer: Discoverer | None = None) -> Deps:
    """Real adapters (lazy heavy imports inside). UNTESTED against live services in the build sandbox.

    ``discoverer`` overrides the YouTube Data API discoverer (used by `try`, which needs no API key)."""
    from .config import secret
    from .discover import YouTubeDiscoverer, fetch_heatmap
    from .render.video import make_face_tracker
    from .script import OllamaLLM
    from .transcribe import FasterWhisperTranscriber

    providers = make_image_providers(cfg)
    tts = make_tts(cfg)
    return Deps(
        discoverer=discoverer or YouTubeDiscoverer(secret(cfg.youtube_api_key_env)),  # type: ignore[arg-type]
        transcriber=FasterWhisperTranscriber(cfg.whisper_model, cfg.whisper_device, language=cfg.language),
        llm=OllamaLLM(cfg.ollama.base_url, cfg.ollama.model, cfg.ollama.timeout_s, cfg.ollama.temperature),
        tts=tts, images=providers, face_tracker=make_face_tracker(cfg.face), heatmap_fetcher=fetch_heatmap)


def make_tts(cfg: Config) -> TTS:
    """Voice for cfg.language. Kokoro has no Turkish voices, so Turkish always uses edge-tts."""
    from .assets import EdgeTTS, KokoroTTS

    lang = get_language(cfg.language)
    if cfg.tts.provider == "kokoro" and lang.kokoro:
        return KokoroTTS(cfg.tts.voice, cfg.tts.speed)
    voice = cfg.tts.voice if cfg.tts.provider == "edge" and cfg.tts.voice.lower().startswith(lang.code + "-") \
        else lang.edge_voice
    if cfg.tts.provider == "kokoro":
        log.info("Kokoro has no %s voice; using edge-tts voice %s", lang.name, voice)
    return EdgeTTS(voice)


def apply_language(cfg: Config, code: str | None = None) -> None:
    """Set cfg.language (CLI override) and the matching speech-rate estimate, unless config.yaml set one."""
    if code:
        cfg.language = code  # type: ignore[assignment]
    lang = get_language(cfg.language)
    if "narration_wps" not in cfg.budget.model_fields_set:
        cfg.budget.narration_wps = lang.narration_wps


def window_params(cfg: Config, niche) -> tuple[float, float]:
    """Seconds before/after the heatmap peak to fetch. Clips mode takes a wider window to pick moments from."""
    if cfg.format == "clips":
        return cfg.clips.window_before_s, cfg.clips.window_after_s
    return niche.window_before_s, niche.window_after_s


def learned_clips_cfg(clips, length: dict | None):
    """Apply a playbook's learned length: raise min_s to its short end and aim for its median (never above max_s,
    never lowering what the user configured)."""
    if not length or not clips.learn_length:
        return clips
    lo = min(float(length.get("min_s") or 0), clips.max_s - 10)
    target = clips.target_s or float(length.get("target_s") or 0) or None
    if target is not None:
        target = min(clips.max_s, max(lo, clips.min_s, target))
    return clips.model_copy(update={"min_s": max(clips.min_s, lo), "target_s": target})


def find_playbook(cfg: Config, niche) -> Path | None:
    """clips.playbook (CLI --playbook) > niche.playbook > data/playbooks/<niche>.md if it exists."""
    name = cfg.clips.playbook or getattr(niche, "playbook", None)
    if name:
        path = cfg.playbooks_dir / (name if name.endswith(".md") else f"{name}.md")
        if not path.is_file():
            raise PipelineError(f"playbook not found: {path} (build it with: playbook --name {Path(name).stem} ...)")
        return path
    default = cfg.playbooks_dir / f"{niche.name}.md"
    return default if default.is_file() else None


def make_image_providers(cfg: Config) -> list[ImageProvider]:
    """Licensed image sources from config (Wikimedia Commons, Openverse, Pexels)."""
    from .assets import OpenverseProvider, PexelsProvider, WikimediaProvider
    from .config import secret

    ua = cfg.images.user_agent
    providers: list[ImageProvider] = []
    for name in cfg.images.providers:
        if name == "wikimedia":
            providers.append(WikimediaProvider(ua, max_candidates=cfg.images.max_candidates))
        elif name == "openverse":
            providers.append(OpenverseProvider(ua, max_candidates=cfg.images.max_candidates))
        elif name == "pexels":
            providers.append(PexelsProvider(secret(cfg.pexels_api_key_env), ua,  # type: ignore[arg-type]
                                            max_candidates=cfg.images.max_candidates))
    return providers
