"""`format: clips`: the LLM picks the best self-contained moments of the transcript (no narration is written).

It returns sentence ids, never timestamps; Python validates them and derives times from Whisper word boundaries.
"""
from __future__ import annotations

import json
from collections import Counter
import logging
from typing import Any

from .config import ClipsCfg
from .script import CAPTION_MAX, DESC_MAX, LLM, TITLE_MAX, ScriptError, _parse_json, normalize_script
from .transcribe import Sentence, format_for_llm

log = logging.getLogger("shorts_pipeline.clipplan")
HOOK_MAX = 60


def build_clip_schema(max_shorts: int) -> dict:
    md = {"type": "object", "required": ["youtube_title", "youtube_description", "tiktok_caption",
                                          "instagram_caption", "hashtags"],
          "properties": {"youtube_title": {"type": "string"}, "youtube_description": {"type": "string"},
                         "tiktok_caption": {"type": "string"}, "instagram_caption": {"type": "string"},
                         "hashtags": {"type": "array", "items": {"type": "string"}}}}
    clip = {"type": "object", "required": ["start_sentence", "end_sentence", "hook_title", "score", "reason",
                                           "metadata"],
            "properties": {"start_sentence": {"type": "integer"}, "end_sentence": {"type": "integer"},
                           "question_start_sentence": {"type": "integer"}, "question_end_sentence": {"type": "integer"},
                           "visuals": {"type": "array", "items": {
                               "type": "object", "required": ["sentence_id", "subject", "search"],
                               "properties": {"sentence_id": {"type": "integer"}, "subject": {"type": "string"},
                                              "search": {"type": "string"}}}},
                           "hook_title": {"type": "string"}, "score": {"type": "integer"},
                           "reason": {"type": "string"}, "metadata": md}}
    return {"type": "object", "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": clip, "minItems": 1, "maxItems": max_shorts}}}


def _transcript_lines(sentences: list[Sentence], heat: dict[int, float] | None,
                      speakers: dict[int, str] | None = None) -> str:
    if not heat and not speakers:
        return format_for_llm(sentences)
    out = []
    for s in sentences:
        extra = (f" replay={heat.get(s.id, 0.0):.2f}" if heat else "") + \
                (f" spk={speakers.get(s.id, '?')}" if speakers else "")
        out.append(f"[S{s.id} {s.start:.1f}\u2013{s.end:.1f}{extra}] {s.text}")
    return "\n".join(out)


def _avg_len(sentences: list[Sentence]) -> float:
    return sum(s.end - s.start for s in sentences) / max(1, len(sentences))


DEFAULT_TARGET_S = 35.0


def target_len(cfg: ClipsCfg) -> float:
    t = cfg.target_s if cfg.target_s else DEFAULT_TARGET_S
    return min(cfg.max_s, max(cfg.min_s, t))


def _span_hint(sentences: list[Sentence], cfg: ClipsCfg) -> str:
    if len(sentences) < 2:
        return "a few"
    per = (sentences[-1].end - sentences[0].start) / len(sentences)  # includes the pauses between sentences
    return f"{max(1, round(cfg.min_s / per))}-{max(2, round(cfg.max_s / per))} (about {max(1, round(target_len(cfg) / per))})"


THOUGHT_EXTRA_S = 10.0  # how far past the target a clip may run to finish the speaker's thought
PAUSE_S = 0.6           # a gap this long between sentences counts as the end of a thought


def _is_question(text: str) -> bool:
    return text.rstrip().endswith("?")


def _question_range(c: dict, sentences: list[Sentence], pos: dict[int, int], ans_i: int,
                    cfg: ClipsCfg, speakers: dict[int, str] | None = None) -> tuple[int, int] | None:
    """(first, last) sentence index of the question this clip answers, or None. The model's choice wins if it
    is usable; otherwise the nearest sentence ending in '?' within ``question_lookback_s`` before the answer
    (plus the sentence before it when the question is under 2 s, e.g. "Neden?")."""
    qa, qb = c.get("question_start_sentence"), c.get("question_end_sentence")
    if isinstance(qa, int) and isinstance(qb, int) and qa >= 0 and qb >= 0 and qa in pos and qb in pos:
        a, b = sorted((pos[qa], pos[qb]))
        if b < ans_i and sentences[b].end - sentences[a].start <= 20.0:
            return a, b
    ans_start = sentences[ans_i].start
    spk = speakers or {}
    answerer = Counter(spk[s.id] for s in sentences[ans_i:ans_i + 4] if s.id in spk).most_common(1)
    answerer = answerer[0][0] if answerer else None
    for k in range(ans_i - 1, -1, -1):
        if ans_start - sentences[k].end > cfg.question_lookback_s:
            break
        if answerer and spk.get(sentences[k].id) == answerer:
            continue  # the answerer's own (rhetorical) question
        if _is_question(sentences[k].text):
            a = k
            # a very short question ("Neden?", "Why?") needs the sentence before it for context
            if sentences[k].end - sentences[k].start < 2.0 and k > 0 and \
                    sentences[k].start - sentences[k - 1].end < 0.6 and not _is_question(sentences[k - 1].text):
                a = k - 1
            return a, k
    return None


def _clean_visuals(raw: Any, ids: set[int], limit: int) -> list[dict]:
    """Keep well-formed visuals named inside the clip, one per subject, at most ``limit``."""
    out, seen = [], set()
    for v in raw if isinstance(raw, list) else []:
        if not isinstance(v, dict) or v.get("sentence_id") not in ids:
            continue
        subject = str(v.get("subject") or "").strip()
        search = str(v.get("search") or subject).strip()
        if not subject or subject.lower() in seen or len(subject) > 60:
            continue
        seen.add(subject.lower())
        out.append({"sentence_id": v["sentence_id"], "subject": subject, "search": search[:100]})
    return sorted(out, key=lambda v: v["sentence_id"])[:limit]


def repair_plan(plan: Any, sentences: list[Sentence], cfg: ClipsCfg,
                speakers: dict[int, str] | None = None) -> list[str]:
    """Fix what a small model gets wrong instead of rejecting it: turn start/end (or a gappy id list) into a
    consecutive range, extend a too-short clip to the next sentence end at or past min_s, trim a too-long one,
    and drop clips that overlap a clip listed before them. Returns notes on what changed."""
    notes: list[str] = []
    if not isinstance(plan, dict) or not isinstance(plan.get("clips"), list):
        return notes
    ids_sorted = [s.id for s in sentences]
    by_id = {s.id: s for s in sentences}
    pos = {sid: i for i, sid in enumerate(ids_sorted)}
    kept: list[dict] = []
    taken: list[tuple[float, float]] = []
    starts = []  # where the model's other clips (and their questions) begin: running on stops before them
    for c in plan["clips"]:
        if isinstance(c, dict):
            for key in ("start_sentence", "question_start_sentence"):
                v = c.get(key)
                if isinstance(v, int) and v in pos:
                    starts.append(pos[v])
            ids0 = c.get("sentence_ids")
            if isinstance(ids0, list) and ids0 and all(isinstance(x, int) and x in pos for x in ids0):
                starts.append(min(pos[x] for x in ids0))
    for n, c in enumerate(plan["clips"], 1):
        if not isinstance(c, dict):
            kept.append(c)
            continue
        a, b = c.get("start_sentence"), c.get("end_sentence")
        ids = c.get("sentence_ids")
        if not (isinstance(a, int) and isinstance(b, int)) and isinstance(ids, list) and ids \
                and all(isinstance(i, int) for i in ids):
            a, b = min(ids), max(ids)
        if not (isinstance(a, int) and isinstance(b, int)) or a not in pos or b not in pos:
            kept.append(c)  # leave it for the validator to report
            continue
        i, j = sorted((pos[a], pos[b]))

        def dur() -> float:
            return sentences[j].end - sentences[i].start
        before = (i, j)
        while dur() > cfg.max_s and j > i:
            j -= 1
        # ---- the question this moment answers (host/moderator), played first ----
        spk = speakers or {}
        if spk:  # end the answer before the other person asks the next question
            main = Counter(spk[s.id] for s in sentences[i:j + 1] if s.id in spk).most_common(1)
            who = main[0][0] if main else None
            for k in range(i + 2, j + 1):
                s_k = sentences[k]
                if who and spk.get(s_k.id) not in (None, who) and _is_question(s_k.text) \
                        and sentences[k - 1].end - sentences[i].start >= cfg.min_s * 0.6:
                    j = k - 1
                    notes.append(f"clip {n}: ends before the next question S{s_k.id}")
                    break
        q = _question_range(c, sentences, pos, i, cfg, spk) if cfg.include_question else None
        if q is not None and (q[1] == i - 1 or sentences[i].start - sentences[q[1]].end <= cfg.question_join_s):
            notes.append(f"clip {n}: starts at the question S{ids_sorted[q[0]]} (just before the answer)")
            i, q = q[0], None  # close together: one continuous clip, the set-up lines in between stay in
        qdur = (sentences[q[1]].end - sentences[q[0]].start) if q else 0.0
        while dur() + qdur > cfg.max_s and j > i:
            j -= 1
        if q and dur() < 4.0:
            notes.append(f"clip {n}: question S{ids_sorted[q[0]]} left out (no room for the answer)")
            q, qdur = None, 0.0
        while dur() + qdur < cfg.min_s and j + 1 < len(sentences) and \
                sentences[j + 1].end - sentences[i].start + qdur <= cfg.max_s:
            j += 1  # too short: let the answer run on to the next sentence end
        while dur() + qdur < cfg.min_s and i > 0 and (q is None or i - 1 > q[1]) and \
                sentences[j].end - sentences[i - 1].start + qdur <= cfg.max_s:
            i -= 1  # end of the transcript reached: start a little earlier instead
        j_model = j
        limit = min((s for s in starts if s > j), default=None)
        j = _finish_thought(sentences, i, j, qdur, cfg, spk, limit)
        if j != j_model:
            notes.append(f"clip {n}: runs on to S{ids_sorted[j]} so the speaker finishes the thought")
        new_ids = ids_sorted[i:j + 1]
        if (i, j) != before:
            notes.append(f"clip {n}: answer adjusted to S{new_ids[0]}-S{new_ids[-1]} ({dur():.1f}s)")
        q_ids = ids_sorted[q[0]:q[1] + 1] if q else []
        if q_ids:
            notes.append(f"clip {n}: question S{q_ids[0]}-S{q_ids[-1]} ({qdur:.1f}s), then jump to the answer")
        spans = [(by_id[new_ids[0]].start, by_id[new_ids[-1]].end)]
        if q_ids:
            spans.append((by_id[q_ids[0]].start, by_id[q_ids[-1]].end))
        if q_ids and any(spans[1][0] < e and s < spans[1][1] for s, e in taken):
            notes.append(f"clip {n}: question S{q_ids[0]} left out (it is inside a better clip)")
            q_ids, spans = [], spans[:1]
        if any(spans[0][0] < e and s < spans[0][1] for s, e in taken):
            notes.append(f"clip {n}: dropped (overlaps a better clip)")
            continue
        taken.extend(spans)
        c["sentence_ids"] = new_ids
        c["question_ids"] = q_ids
        c["visuals"] = _clean_visuals(c.get("visuals"), set(new_ids) | set(q_ids), cfg.broll_max if cfg.broll else 0)
        for k in ("start_sentence", "end_sentence", "question_start_sentence", "question_end_sentence"):
            c.pop(k, None)
        kept.append(c)
    plan["clips"] = kept
    return notes


def _finish_thought(sentences: list[Sentence], i: int, j: int, qdur: float, cfg: ClipsCfg,
                    spk: dict[int, str], stop_before: int | None = None) -> int:
    """Let the answer run on while the same speaker keeps talking: up to the target length, and past it (by at
    most THOUGHT_EXTRA_S) until a pause or a change of speaker, so a clip never stops mid-argument."""
    target = target_len(cfg)
    who = spk.get(sentences[j].id)
    while j + 1 < len(sentences) and (stop_before is None or j + 1 < stop_before):
        nxt = sentences[j + 1]
        total = nxt.end - sentences[i].start + qdur
        if total > cfg.max_s:
            break
        if spk and spk.get(nxt.id) not in (None, who):
            break  # someone else takes over (usually the next question)
        if _is_question(nxt.text) and spk and spk.get(nxt.id) != who:
            break
        cur = sentences[j].end - sentences[i].start + qdur
        paused = nxt.start - sentences[j].end >= PAUSE_S
        ended = sentences[j].text.rstrip().endswith((".", "!", "?", "…"))
        if cur >= target and (paused or ended and cur >= target + 2) or cur >= target + THOUGHT_EXTRA_S:
            break
        j += 1
    return j


def build_clip_messages(sentences: list[Sentence], cfg: ClipsCfg, topic: str, language: str,
                        errors: list[str] | None = None, playbook: str | None = None,
                        heat: dict[int, float] | None = None, speakers: dict[int, str] | None = None) -> list[dict]:
    system = ("You are an editor who finds the most viral moments in long videos and turns them into vertical "
              "Shorts. You only select moments; you never write narration. Reply with JSON only.")
    user = (
        "CLIP PLAN\n"
        f"TOPIC: {topic or 'general'}\n"
        f"Pick 1 to {cfg.max_shorts} moments from the numbered transcript, best first.\n"
        "RULES:\n"
        f"- each clip = 'start_sentence' and 'end_sentence' (ids, inclusive). It must last {cfg.min_s:.0f}-"
        f"{cfg.max_s:.0f} seconds from the start time of start_sentence to the end time of end_sentence; AIM FOR "
        f"ABOUT {target_len(cfg):.0f} SECONDS (that is how long the most-viewed Shorts in this niche are). "
        "Short clips that stop before the point is made do badly. "
        f"Sentences here last about {_avg_len(sentences):.1f}s, so a clip usually spans "
        f"{_span_hint(sentences, cfg)} sentences. Check the times. Do not invent timestamps.\n"
        "- a clip must make sense on its own: starts at a clear beginning (a question, a claim, a story start), "
        "ends on a payoff (an answer, a punchline, a strong opinion), never mid-thought: include the speaker's "
        "whole argument up to the punchline, and end where they pause or someone else starts talking.\n"
        "- clips must not overlap.\n"
        + ("- QUESTION FIRST: talk shows are questions and answers. If the moment answers a question (usually the "
           "host or moderator asking), set 'question_start_sentence' and 'question_end_sentence' to the sentences "
           "where that question is asked (before start_sentence; they need not be adjacent). The Short then plays "
           "the question, jumps to the answer, and makes sense to someone who missed the show. Questions often end "
           "with '?' or use mı/mi/mu/mü, neden, nasıl, ne, kim (Turkish) or why/how/what/who (English). Use -1 for "
           "both if there is no question. Question + answer together must fit the length limit.\n"
           if cfg.include_question else "")
        + ("- 'visuals': for each specific real person (player, fighter, coach, president), team or named thing "
           "the clip talks about, give the sentence_id where it is named, 'subject' = the name as viewers know it, "
           "'search' = an English photo-archive query for that subject (e.g. 'Victor Osimhen footballer'). Only "
           "subjects actually named in the clip; none if nobody specific is named.\n" if cfg.broll else "")
        + (f"- 'hook_title': a short on-screen title (max {HOOK_MAX} chars) that makes people stop scrolling, "
           "true to what is said.\n"
           "- 'score': 1-10, how likely this clip is to go viral on its own (hook strength, emotion, surprise, "
           "clarity). 'reason': one sentence why.\n"
           f"- metadata: youtube_title <= {TITLE_MAX} chars; captions short; hashtags list of strings.\n"
           f"- LANGUAGE: write hook_title, reason and all metadata in {language}.\n")
        + ("- 'replay' after each sentence = how strongly real viewers rewatched that moment (0-1, from YouTube's "
           "most-replayed graph). Prefer clips that contain high-replay moments, but a clip must still start and "
           "end cleanly.\n" if heat else "")
        + (f"\nPLAYBOOK (patterns learned from the most-viewed Shorts in this niche; follow them when choosing "
           f"moments, writing hook_title and metadata):\n{playbook}\n" if playbook else "")
        + ("- 'spk' = who is speaking (A, B, ... by where they sit; '?' = unsure). The question should come from "
           "a DIFFERENT person than the one answering (usually the host); a speaker's own rhetorical questions "
           "are not the question. End a clip before the host moves on to the next question.\n"
           if speakers else "")
        + f"\nTRANSCRIPT:\n{_transcript_lines(sentences, heat, speakers)}\n")
    if errors:
        user += "\nYour previous answer was rejected for these reasons; fix ALL of them:\n" + \
                "\n".join(f"- {e}" for e in errors)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def validate_clip_plan(plan: Any, sentences: list[Sentence], cfg: ClipsCfg) -> list[str]:
    errors: list[str] = []
    if not isinstance(plan, dict) or not isinstance(plan.get("clips"), list) or not plan["clips"]:
        return ["reply must be an object with a non-empty 'clips' list"]
    clips = plan["clips"]
    if len(clips) > cfg.max_shorts:
        errors.append(f"{len(clips)} clips; at most {cfg.max_shorts}")
    by_id = {s.id: s for s in sentences}
    spans: list[tuple[float, float, int]] = []
    for n, c in enumerate(clips, 1):
        if not isinstance(c, dict):
            errors.append(f"clip {n} must be an object"); continue
        ids = c.get("sentence_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            errors.append(f"clip {n}: start_sentence and end_sentence must be sentence ids from the transcript"); continue
        missing = [i for i in ids if i not in by_id]
        if missing:
            errors.append(f"clip {n}: unknown sentence ids {missing}"); continue
        if ids != list(range(ids[0], ids[0] + len(ids))):
            errors.append(f"clip {n}: sentence_ids must be consecutive and ascending, got {ids}"); continue
        start, end = by_id[ids[0]].start, by_id[ids[-1]].end
        dur = end - start
        q = c.get("question_ids") or []
        if q:
            if not all(isinstance(i, int) and i in by_id for i in q) or q != list(range(q[0], q[0] + len(q))) \
                    or q[-1] >= ids[0]:
                errors.append(f"clip {n}: question must be consecutive sentences before the answer, got {q}")
                q = []
            else:
                spans.append((by_id[q[0]].start, by_id[q[-1]].end, n))
                dur += by_id[q[-1]].end - by_id[q[0]].start
        if not cfg.min_s <= dur <= cfg.max_s:
            what = f"question S{q[0]}-S{q[-1]} + answer S{ids[0]}-S{ids[-1]}" if q else f"S{ids[0]}-S{ids[-1]}"
            errors.append(f"clip {n}: {what} lasts {dur:.1f}s; must be {cfg.min_s:g}-{cfg.max_s:g}s")
        spans.append((start, end, n))
        hook = c.get("hook_title")
        if not isinstance(hook, str) or not hook.strip() or len(hook.strip()) > HOOK_MAX:
            errors.append(f"clip {n}: hook_title must be 1-{HOOK_MAX} characters")
        score = c.get("score")
        if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 10:
            errors.append(f"clip {n}: score must be an integer 1-10")
        md = c.get("metadata")
        if not isinstance(md, dict):
            errors.append(f"clip {n}: metadata must be an object"); continue
        for key, mx in (("youtube_title", TITLE_MAX), ("youtube_description", DESC_MAX),
                        ("tiktok_caption", CAPTION_MAX), ("instagram_caption", CAPTION_MAX)):
            v = md.get(key)
            if not isinstance(v, str) or not v.strip():
                errors.append(f"clip {n}: metadata.{key} must be a non-empty string")
            elif len(v.strip()) > mx:
                errors.append(f"clip {n}: metadata.{key} is {len(v.strip())} chars; max {mx}")
        tags = md.get("hashtags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags) or len(tags) > 15:
            errors.append(f"clip {n}: metadata.hashtags must be a list of at most 15 strings")
    spans.sort()
    for (s1, e1, n1), (s2, e2, n2) in zip(spans, spans[1:]):
        if s2 < e1 and n1 != n2:
            errors.append(f"clips {n1} and {n2} overlap")
    return errors


def generate_clip_plan(llm: LLM, sentences: list[Sentence], cfg: ClipsCfg, topic: str, language: str,
                       max_attempts: int = 3, playbook: str | None = None, heat: dict[int, float] | None = None,
                       heat_of_clip=None, speakers: dict[int, str] | None = None) -> dict:
    """Ask, validate, re-prompt with the errors (max 3 attempts). Clips come back sorted by score, best first."""
    schema = build_clip_schema(cfg.max_shorts)
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        raw = llm.complete(build_clip_messages(sentences, cfg, topic, language, errors or None, playbook, heat,
                                               speakers), schema)
        try:
            plan = normalize_script(_parse_json(raw))
        except (ValueError, TypeError) as e:
            errors = [f"reply was not valid JSON: {e}"]
            log.warning("clip plan attempt %d: %s", attempt, errors[0])
            continue
        for note in repair_plan(plan, sentences, cfg, speakers):
            log.info("clip plan repair: %s", note)
        errors = validate_clip_plan(plan, sentences, cfg)
        if not errors:
            rescore(plan, cfg.heat_weight, heat_of_clip)
            plan["clips"].sort(key=lambda c: -c["score"])
            log.info("clip plan accepted on attempt %d: %d clip(s)", attempt, len(plan["clips"]))
            return plan
        log.warning("clip plan attempt %d rejected: %s", attempt, "; ".join(errors))
    raise ScriptError(f"no valid clip plan after {max_attempts} attempts; last errors: {errors}")


# ---------------- audience replay signal (YouTube "most replayed" heatmap) ----------------
def heat_between(heatmap: list[dict] | None, a: float, b: float) -> float | None:
    """Time-weighted mean heat over [a, b] (absolute seconds in the source video), scaled so the video's
    hottest moment = 1. None without a heatmap."""
    if not heatmap or b <= a:
        return None
    top = max((e["value"] for e in heatmap), default=0.0)
    if top <= 0:
        return None
    tot = acc = 0.0
    for e in heatmap:
        ov = min(b, e["end_time"]) - max(a, e["start_time"])
        if ov > 0:
            acc += ov * e["value"]
            tot += ov
    return acc / tot / top if tot else None


def sentence_heat(sentences: list[Sentence], heatmap: list[dict] | None, offset: float) -> dict[int, float] | None:
    if not heatmap:
        return None
    out = {}
    for s in sentences:
        h = heat_between(heatmap, offset + s.start, offset + s.end)
        out[s.id] = round(h, 2) if h is not None else 0.0
    return out


def rescore(plan: dict, weight: float, heat_of_clip) -> None:
    """score = (1 - weight) * AI score + weight * 10 * replay heat. Keeps both inputs on the clip."""
    for c in plan["clips"]:
        c["llm_score"] = c["score"]
        h = heat_of_clip(c["sentence_ids"]) if heat_of_clip else None
        c["replay_heat"] = None if h is None else round(h, 2)
        if h is not None and weight > 0:
            c["score"] = round((1 - weight) * c["llm_score"] + weight * 10 * h, 1)


def dumps(plan: dict) -> str:
    return json.dumps(plan, indent=2, ensure_ascii=False)
