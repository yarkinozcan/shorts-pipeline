"""Script generation: JSON schema per structure, LLM (Ollama) call, pure validator, retry with error feedback.

Clip times are NEVER taken from the LLM: they come from the word boundaries of the cited sentences.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from .config import Budget
from .structures import STRUCTURES, STRUCTURE_HINTS, template
from .transcribe import Sentence, format_for_llm

log = logging.getLogger("shorts_pipeline.script")

TITLE_MAX = 70
CAPTION_MAX = 2200
DESC_MAX = 4000


class ScriptError(RuntimeError):
    pass


class LLM(Protocol):
    def complete(self, messages: list[dict], schema: dict) -> str: ...


# ---------------- schema ---------------------------------------------------
def build_schema(structure: str) -> dict:
    n = len(template(structure))
    return {
        "type": "object",
        "properties": {
            "structure": {"type": "string", "enum": [structure]},
            "topic_title": {"type": "string"},
            "segments": {
                "type": "array", "minItems": n, "maxItems": n,
                "items": {"type": "object", "properties": {
                    "type": {"type": "string", "enum": ["narration", "clip"]},
                    "text": {"type": "string"},
                    "image_query": {"type": "string"},
                    "sentence_ids": {"type": "array", "items": {"type": "integer"}},
                }, "required": ["type"]},
            },
            "metadata": {"type": "object", "properties": {
                "youtube_title": {"type": "string"}, "youtube_description": {"type": "string"},
                "tiktok_caption": {"type": "string"}, "instagram_caption": {"type": "string"},
                "hashtags": {"type": "array", "items": {"type": "string"}},
            }, "required": ["youtube_title", "youtube_description", "tiktok_caption",
                            "instagram_caption", "hashtags"]},
        },
        "required": ["structure", "topic_title", "segments", "metadata"],
    }


def build_messages(structure: str, niche_description: str, sentences: list[Sentence], budget: Budget,
                   errors: list[str] | None = None, language: str = "English") -> list[dict]:
    tpl = template(structure)
    system = (
        "You write scripts for 35-55 second vertical commentary videos. You are given a numbered transcript "
        "of footage the channel has the rights to reuse. Narration must ADD something the clip does not "
        "(background, a number, a counterpoint, an opinion), never just repeat it. Reply with JSON only."
    )
    user = (
        f"STRUCTURE: {structure}\nSEGMENT ORDER: {', '.join(tpl)}\nGUIDE: {STRUCTURE_HINTS[structure]}\n"
        f"NICHE: {niche_description or 'general commentary'}\n"
        f"RULES:\n- narration segments: {budget.narration_words_min}-{budget.narration_words_max} words each, "
        f"with an 'image_query' (2-4 words, a concrete noun phrase for a licensed stock/archival photo).\n"
        f"- clip segments: 'sentence_ids' = consecutive ascending transcript sentence ids, "
        f"{budget.clip_min_s:.0f}-{budget.clip_max_s:.0f} seconds in total. Do not invent timestamps.\n"
        f"- total narration must be at least 1.5x the words in the clips; whole video "
        f"{budget.min_total_s:.0f}-{budget.max_total_s:.0f} s at ~{budget.narration_wps} words/s of narration.\n"
        f"- metadata: youtube_title <= {TITLE_MAX} chars; hashtags list of strings.\n"
        f"- LANGUAGE: write every narration 'text', the topic_title and all metadata (titles, description, "
        f"captions, hashtags) in {language}. Keep each 'image_query' in English (it searches English photo "
        f"archives).\n\n"
        f"TRANSCRIPT:\n{format_for_llm(sentences)}\n"
    )
    if errors:
        user += "\nYour previous answer was rejected for these reasons; fix ALL of them:\n" + \
                "\n".join(f"- {e}" for e in errors)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------- normalise + validate ------------------------------------
def count_words(text: str) -> int:
    return len(text.split())


def normalize_script(script: Any) -> Any:
    """Strip leading/trailing whitespace on every string; normalise hashtags to '#tag'."""
    if isinstance(script, dict):
        out = {k: normalize_script(v) for k, v in script.items()}
        md = out.get("metadata")
        if isinstance(md, dict) and isinstance(md.get("hashtags"), list):
            tags = []
            for h in md["hashtags"]:
                if isinstance(h, str):
                    h = "#" + re.sub(r"\s+", "", h.lstrip("#"))
                    if len(h) > 1 and h not in tags:
                        tags.append(h)
            md["hashtags"] = tags
        return out
    if isinstance(script, list):
        return [normalize_script(x) for x in script]
    if isinstance(script, str):
        return script.strip()
    return script


def _clip_info(ids: Any, by_id: dict[int, Sentence], label: str, errors: list[str]) -> tuple[float, int] | None:
    """Return (duration_s, word_count) for a clip's sentence ids, appending errors on problems."""
    if not isinstance(ids, list) or not ids or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        errors.append(f"{label}: sentence_ids must be a non-empty list of integers")
        return None
    missing = [i for i in ids if i not in by_id]
    if missing:
        errors.append(f"{label}: sentence ids {missing} do not exist in the transcript")
        return None
    if any(b - a != 1 for a, b in zip(ids, ids[1:])):
        errors.append(f"{label}: sentence_ids must be contiguous and ascending (got {ids})")
        return None
    dur = by_id[ids[-1]].end - by_id[ids[0]].start
    words = sum(len(by_id[i].words) or count_words(by_id[i].text) for i in ids)
    return dur, words


def validate_script(script: Any, sentences: list[Sentence], budget: Budget, structure: str | None = None) -> list[str]:
    """Pure validator. Returns a list of error strings (empty list == valid). Never raises on bad input."""
    errors: list[str] = []
    if not isinstance(script, dict):
        return ["script must be a JSON object"]
    st = script.get("structure")
    if st not in STRUCTURES:
        errors.append(f"structure must be one of {sorted(STRUCTURES)} (got {st!r})")
    elif structure and st != structure:
        errors.append(f"structure must be {structure!r} (got {st!r})")
    tpl_name = structure or (st if st in STRUCTURES else None)
    if not isinstance(script.get("topic_title"), str) or not script["topic_title"].strip():
        errors.append("topic_title must be a non-empty string")

    segs = script.get("segments")
    by_id = {s.id: s for s in sentences}
    narr_words = 0
    clip_words = 0
    clip_dur = 0.0
    if not isinstance(segs, list):
        errors.append("segments must be a list")
    elif tpl_name:
        tpl = template(tpl_name)
        types = [s.get("type") if isinstance(s, dict) else None for s in segs]
        if types != list(tpl):
            errors.append(f"segment types must be exactly {list(tpl)} in that order (got {types})")
        else:
            last_clip_end_id = -1
            narr_idx = 0
            for i, seg in enumerate(segs):
                if seg["type"] == "narration":
                    narr_idx += 1
                    text = seg.get("text")
                    if not isinstance(text, str) or not text.strip():
                        errors.append(f"segment {i}: narration text missing")
                        continue
                    n = count_words(text)
                    narr_words += n
                    if not budget.narration_words_min <= n <= budget.narration_words_max:
                        errors.append(f"segment {i}: narration has {n} words; must be "
                                      f"{budget.narration_words_min}-{budget.narration_words_max}")
                    if not isinstance(seg.get("image_query"), str) or not seg["image_query"].strip():
                        errors.append(f"segment {i}: narration needs a non-empty image_query")
                else:
                    info = _clip_info(seg.get("sentence_ids"), by_id, f"segment {i}", errors)
                    if info is None:
                        continue
                    d, w = info
                    if not budget.clip_min_s <= d <= budget.clip_max_s:
                        errors.append(f"segment {i}: clip lasts {d:.1f}s; must be "
                                      f"{budget.clip_min_s:g}-{budget.clip_max_s:g}s")
                    if seg["sentence_ids"][0] <= last_clip_end_id:
                        errors.append(f"segment {i}: clips must not overlap or go backwards in the transcript")
                    last_clip_end_id = seg["sentence_ids"][-1]
                    clip_dur += d
                    clip_words += w
            if tpl_name == "two_sides" and isinstance(segs[-1], dict):
                last = segs[-1].get("text")
                if isinstance(last, str) and not last.strip().endswith("?"):
                    errors.append("two_sides: the final narration must be a question ending with '?'")
            if not any(e.startswith("segment") for e in errors):
                if narr_words < 1.5 * clip_words:
                    errors.append(f"narration has {narr_words} words but clips have {clip_words}; narration must be "
                                  f">= 1.5x clip words (narration >= 60% of runtime)")
                est = narr_words / budget.narration_wps + clip_dur
                if not budget.min_total_s <= est <= budget.max_total_s:
                    errors.append(f"estimated runtime {est:.1f}s outside {budget.min_total_s:g}-{budget.max_total_s:g}s "
                                  f"(narration {narr_words / budget.narration_wps:.1f}s + clips {clip_dur:.1f}s)")

    md = script.get("metadata")
    if not isinstance(md, dict):
        errors.append("metadata must be an object")
    else:
        def need(key: str, mx: int) -> None:
            v = md.get(key)
            if not isinstance(v, str) or not v.strip():
                errors.append(f"metadata.{key} must be a non-empty string")
            elif len(v.strip()) > mx:
                errors.append(f"metadata.{key} is {len(v.strip())} chars; max {mx}")
        need("youtube_title", TITLE_MAX)
        need("youtube_description", DESC_MAX)
        need("tiktok_caption", CAPTION_MAX)
        need("instagram_caption", CAPTION_MAX)
        tags = md.get("hashtags")
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            errors.append("metadata.hashtags must be a list of strings")
        elif len(tags) > 15:
            errors.append("metadata.hashtags: at most 15")
    return errors


# ---------------- clip resolution ------------------------------------------
@dataclass
class ResolvedClip:
    sentence_ids: list[int]
    start: float
    end: float


def resolve_clip(sentence_ids: list[int], sentences: list[Sentence], pad_start: float, pad_end: float,
                 source_duration: float | None = None) -> ResolvedClip:
    """Clip times from word boundaries of the cited sentences (plus a tiny pad), clamped to the source."""
    by_id = {s.id: s for s in sentences}
    first, last = by_id[sentence_ids[0]], by_id[sentence_ids[-1]]
    start = max(0.0, (first.words[0].start if first.words else first.start) - pad_start)
    end = (last.words[-1].end if last.words else last.end) + pad_end
    if source_duration is not None:
        end = min(end, source_duration)
    return ResolvedClip(list(sentence_ids), round(start, 3), round(end, 3))


# ---------------- LLM backends --------------------------------------------
class OllamaLLM:
    """Ollama /api/chat with ``format=<json schema>``. UNTESTED against a live Ollama server in the build sandbox."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 300, temperature: float = 0.4,
                 session: requests.Session | None = None):
        self.base_url, self.model, self.timeout_s, self.temperature = base_url.rstrip("/"), model, timeout_s, temperature
        self.http = session or requests.Session()

    def complete(self, messages: list[dict], schema: dict) -> str:
        r = self.http.post(f"{self.base_url}/api/chat", timeout=self.timeout_s, json={
            "model": self.model, "messages": messages, "stream": False, "format": schema,
            "options": {"temperature": self.temperature}})
        if r.status_code != 200:
            raise ScriptError(f"Ollama returned {r.status_code}: {r.text[:300]}")
        try:
            return r.json()["message"]["content"]
        except (KeyError, ValueError) as e:
            raise ScriptError(f"unexpected Ollama response: {r.text[:300]}") from e


def _parse_json(raw: str) -> Any:
    raw = raw.strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(m.group(0) if m else raw)


def generate_script(llm: LLM, structure: str, niche_description: str, sentences: list[Sentence],
                    budget: Budget, max_attempts: int = 3, language: str = "English") -> dict:
    """Ask the LLM, validate, and re-prompt with the error list (max 3 attempts). Raises ScriptError."""
    schema = build_schema(structure)
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        raw = llm.complete(build_messages(structure, niche_description, sentences, budget, errors or None, language), schema)
        try:
            script = normalize_script(_parse_json(raw))
        except (ValueError, TypeError) as e:
            errors = [f"reply was not valid JSON: {e}"]
            log.warning("script attempt %d: %s", attempt, errors[0])
            continue
        errors = validate_script(script, sentences, budget, structure)
        if not errors:
            log.info("script accepted on attempt %d", attempt)
            return script
        log.warning("script attempt %d rejected: %s", attempt, "; ".join(errors))
    raise ScriptError(f"no valid script after {max_attempts} attempts; last errors: {errors}")
