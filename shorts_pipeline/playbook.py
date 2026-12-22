"""Viral-Shorts playbook: study the most-viewed Shorts of a niche, write down their patterns, and give that
playbook to the clip picker on every run.

Research uses the official YouTube Data API only (titles, descriptions, duration, views, likes, comments).
``--captions`` additionally reads the first seconds of each Short's subtitles with yt-dlp (text only, no video
is downloaded); that is optional because it reads YouTube outside the official API.

Output: ``<data_dir>/playbooks/<name>.md`` (human-readable, edit it freely; this file is what the model sees)
and ``<name>.json`` (the raw research data).
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from .discover import API, parse_iso_duration
from .render import ffmpeg as ff
from .script import LLM, _parse_json
from .utils import retry_network

log = logging.getLogger("shorts_pipeline.playbook")
SHORT_MAX_S = 180.0
PROMPT_MAX_CHARS = 3500
SOURCES_HEADING = "## Sources"


@dataclass
class ShortInfo:
    video_id: str
    title: str
    channel: str
    duration_s: float
    views: int
    likes: int
    comments: int
    published_at: str
    description: str = ""
    opening: str = ""  # first seconds of subtitles (only with --captions)

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/shorts/{self.video_id}"

    @property
    def age_days(self) -> float:
        try:
            pub = datetime.fromisoformat(self.published_at.replace("Z", "+00:00"))
        except ValueError:
            return 365.0
        return max(1.0, (datetime.now(timezone.utc) - pub).total_seconds() / 86400)

    @property
    def views_per_day(self) -> float:
        return self.views / self.age_days

    @property
    def engagement(self) -> float:
        return (self.likes + 2 * self.comments) / self.views if self.views else 0.0


class ShortsResearcher:
    """Most-viewed Shorts for search queries via the YouTube Data API v3 (search.list = 100 quota units/query,
    videos.list = 1 unit per 50 videos). UNTESTED against the live API in the build sandbox."""

    def __init__(self, api_key: str, session: requests.Session | None = None):
        self.key, self.http = api_key, session or requests.Session()

    def _get(self, path: str, **params) -> dict:
        def call():
            r = self.http.get(f"{API}/{path}", params={**params, "key": self.key}, timeout=30)
            if r.status_code >= 500:
                raise OSError(f"YouTube API {r.status_code}")
            if r.status_code != 200:
                raise RuntimeError(f"YouTube API error {r.status_code}: {r.text[:300]}")
            return r.json()
        return retry_network(call, exceptions=(OSError, requests.RequestException))

    def search_ids(self, query: str, region: str | None, language: str | None, days: int, limit: int,
                   order: str = "viewCount") -> list[str]:
        after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ids: list[str] = []
        token = None
        while len(ids) < limit:
            params: dict[str, Any] = {"part": "id", "q": query, "type": "video", "videoDuration": "short",
                                      "order": order, "publishedAfter": after,
                                      "maxResults": min(50, limit - len(ids))}
            if region:
                params["regionCode"] = region
            if language:
                params["relevanceLanguage"] = language
            if token:
                params["pageToken"] = token
            data = self._get("search", **params)
            ids += [it["id"]["videoId"] for it in data.get("items", []) if it.get("id", {}).get("videoId")]
            token = data.get("nextPageToken")
            if not token:
                break
        return ids

    def details(self, ids: list[str]) -> list[ShortInfo]:
        out: list[ShortInfo] = []
        for i in range(0, len(ids), 50):
            data = self._get("videos", part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50]))
            out += [s for s in (parse_video_item(it) for it in data.get("items", [])) if s]
        return out

    def research(self, queries: list[str], region: str | None, language: str | None, days: int,
                 per_query: int, recent: list[tuple[str, int, int]] | None = None) -> list[ShortInfo]:
        """``queries``: most-viewed in the last ``days``. ``recent``: (query, days, count) searched newest first."""
        ids: list[str] = []
        specs = [(q, days, per_query, "viewCount") for q in queries] + \
                [(q, d, n, "date") for q, d, n in (recent or [])]
        for q, d, n, order in specs:
            for vid in self.search_ids(q, region, language, d, n, order):
                if vid not in ids:
                    ids.append(vid)
        shorts = [s for s in self.details(ids) if 0 < s.duration_s <= SHORT_MAX_S]
        return sorted(shorts, key=lambda s: -s.views)


def parse_video_item(it: dict) -> ShortInfo | None:
    try:
        sn, st, cd = it["snippet"], it.get("statistics", {}), it["contentDetails"]
        return ShortInfo(video_id=it["id"], title=sn.get("title", ""), channel=sn.get("channelTitle", ""),
                         duration_s=parse_iso_duration(cd.get("duration", "")),
                         views=int(st.get("viewCount", 0)), likes=int(st.get("likeCount", 0)),
                         comments=int(st.get("commentCount", 0)), published_at=sn.get("publishedAt", ""),
                         description=(sn.get("description") or "")[:300])
    except (KeyError, TypeError, ValueError):
        return None


# ---------------- optional: opening lines from subtitles ---------------------------
def parse_vtt_opening(vtt: str, seconds: float = 8.0, max_words: int = 40) -> str:
    """Text spoken in the first ``seconds`` of a WebVTT file (auto-caption duplicates removed)."""
    words: list[str] = []
    seen: set[str] = set()
    for block in vtt.split("\n\n"):
        m = re.search(r"(\d+):(\d+):(\d+)[.,](\d+)\s+-->", block)
        if not m:
            continue
        start = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if start > seconds:
            break
        for line in block.splitlines()[1:]:
            if "-->" in line:
                continue
            text = re.sub(r"<[^>]+>", "", line).strip()
            if text and text not in seen:
                seen.add(text)
                words += text.split()
    return " ".join(words[:max_words])


def fetch_openings(shorts: list[ShortInfo], language: str) -> None:
    """Fill ``opening`` from subtitles via yt-dlp (no video download). Failures are skipped."""
    with tempfile.TemporaryDirectory() as tmp:
        for s in shorts:
            try:
                ff.run_cmd([sys.executable, "-m", "yt_dlp", "--skip-download", "--write-subs", "--write-auto-subs",
                            "--sub-langs", f"{language}.*,{language}", "--sub-format", "vtt", "-o",
                            str(Path(tmp) / "%(id)s.%(ext)s"), s.url], timeout=90)
                files = sorted(Path(tmp).glob(f"{s.video_id}*.vtt"))
                if files:
                    s.opening = parse_vtt_opening(files[0].read_text(encoding="utf-8", errors="replace"))
            except Exception as e:  # noqa: BLE001 - one missing caption must not stop the research
                log.info("no captions for %s (%s)", s.video_id, str(e)[:120])


# ---------------- statistics ---------------------------------------------------------
def compute_stats(shorts: list[ShortInfo]) -> dict:
    if not shorts:
        return {"count": 0}
    durs = sorted(s.duration_s for s in shorts)
    titles = [s.title for s in shorts]

    def pct(vals: list[float], p: float) -> float:
        return vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))]

    tags = Counter(t.lower() for s in shorts for t in re.findall(r"#\w+", s.title + " " + s.description))
    return {
        "count": len(shorts),
        "duration_s": {"p25": round(pct(durs, 0.25), 1), "median": round(pct(durs, 0.5), 1),
                       "p75": round(pct(durs, 0.75), 1)},
        "median_views": int(statistics.median(s.views for s in shorts)),
        "median_engagement_pct": round(100 * statistics.median(s.engagement for s in shorts), 2),
        "title_chars_median": int(statistics.median(len(t) for t in titles)),
        "titles_with_question_pct": round(100 * sum("?" in t for t in titles) / len(titles)),
        "titles_with_number_pct": round(100 * sum(bool(re.search(r"\d", t)) for t in titles) / len(titles)),
        "titles_with_caps_word_pct": round(100 * sum(bool(re.search(r"\b[A-ZÇĞİÖŞÜ]{3,}\b", t)) for t in titles)
                                           / len(titles)),
        "titles_with_quote_pct": round(100 * sum(bool(re.search(r"[\"'“”‘’]", t)) for t in titles) / len(titles)),
        "top_hashtags": [t for t, _ in tags.most_common(10)],
    }


# ---------------- LLM analysis -------------------------------------------------------
PLAYBOOK_SCHEMA = {
    "type": "object",
    "required": ["principles", "hook_patterns", "title_patterns", "length_and_pacing", "avoid", "example_hooks"],
    "properties": {k: {"type": "array", "items": {"type": "string"}} for k in
                   ["principles", "hook_patterns", "title_patterns", "length_and_pacing", "avoid", "example_hooks"]},
}
SECTIONS = [("principles", "What makes these Shorts work"), ("hook_patterns", "Hook patterns (first 2 seconds)"),
            ("title_patterns", "Title and on-screen hook text"), ("length_and_pacing", "Length and pacing"),
            ("avoid", "Avoid"), ("example_hooks", "Example hooks (style reference, do not copy)")]


def build_playbook_messages(niche: str, shorts: list[ShortInfo], stats: dict, language: str,
                            errors: list[str] | None = None, cut_stats: dict | None = None,
                            cut_examples: str = "") -> list[dict]:
    lines = []
    for s in shorts[:60]:
        line = (f"- {s.views:,} views ({s.views_per_day:,.0f}/day), {s.duration_s:.0f}s, "
                f"engagement {100 * s.engagement:.1f}%: \"{s.title}\"")
        if s.opening:
            line += f"\n  opens with: \"{s.opening}\""
        lines.append(line)
    user = (
        "PLAYBOOK BUILD\n"
        f"NICHE: {niche}\n"
        "Below are the most-viewed Shorts in this niche, best first, plus statistics. Find the PATTERNS that make "
        "them work, so an editor cutting Shorts out of long videos in this niche can copy the patterns (never the "
        "content). Be concrete and specific to this niche; no generic advice like 'be engaging'.\n"
        "Return JSON with lists of short, actionable sentences:\n"
        "- principles (5-8): what the winners have in common, each tied to evidence in the data (e.g. 'half the "
        "titles quote a pundit word for word').\n"
        "- hook_patterns (4-8): HOW the first 2 seconds open, as a reusable template, e.g. 'start on the pundit's "
        "most extreme sentence, mid-argument, no intro' or 'open with a direct question to the viewer'. Not topics.\n"
        "- title_patterns (3-6): how titles / on-screen hook texts are written.\n"
        "- length_and_pacing (2-4): ideal length and where the payoff lands, using the statistics.\n"
        "- avoid (3-6): what the weak ones do.\n"
        "- example_hooks (5-10): NEW short on-screen hook texts (max 60 characters) in the style of the winners. "
        "Never copy or lightly edit a title from the list.\n"
        + ("- cut_patterns (4-8): HOW editors cut these Shorts out of the long videos, from the CUT STUDY below: "
           "where a clip starts (a question? a claim? mid-sentence?), where it ends (after the full answer and "
           "the punchline? at a pause?), how long, whether pieces are joined with jump cuts, what is left out. "
           "Concrete rules an editor can follow.\n" if cut_examples else "")
        + f"LANGUAGE: every item in every list must be written in {language}.\n\n"
        f"STATISTICS: {json.dumps(stats, ensure_ascii=False)}\n\nSHORTS:\n" + "\n".join(lines)
        + (f"\n\nCUT STUDY (Shorts matched to the long video they were cut from; numbers: "
           f"{json.dumps(cut_stats, ensure_ascii=False)}):\n{cut_examples}" if cut_examples else ""))
    if errors:
        user += "\nYour previous answer was rejected: " + "; ".join(errors)
    return [{"role": "system", "content": f"You are a short-form video strategist. Reply with JSON only, "
                                          f"written entirely in {language}."},
            {"role": "user", "content": user}]


MIN_ITEMS = {"principles": 4, "hook_patterns": 3, "title_patterns": 3, "length_and_pacing": 2, "avoid": 3,
             "example_hooks": 5, "cut_patterns": 3}
CUT_SECTION = ("cut_patterns", "How the clips are cut from the long video")


def _sections(pb: dict | None = None, with_cuts: bool = False) -> list[tuple[str, str]]:
    return SECTIONS + ([CUT_SECTION] if with_cuts or (pb and pb.get("cut_patterns")) else [])
_TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
_TR_WORDS = {"ve", "bir", "bu", "için", "ile", "daha", "çok", "olan", "gibi", "değil", "en", "ne", "da", "de"}


def _looks_turkish(text: str) -> bool:
    words = set(re.findall(r"\w+", text.lower()))
    return any(c in _TR_CHARS for c in text) or len(words & _TR_WORDS) >= 2


def _norm(t: str) -> str:
    return re.sub(r"[^\w]+", " ", re.sub(r"#\w+", "", t.lower())).strip()


def validate_playbook(pb: Any, language_code: str = "en", titles: list[str] | None = None,
                      with_cuts: bool = False) -> list[str]:
    if not isinstance(pb, dict):
        return ["reply must be a JSON object"]
    errs = []
    for key, _ in _sections(None, with_cuts):
        v = pb.get(key)
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            errs.append(f"'{key}' must be a list of strings")
        elif len(v) < MIN_ITEMS[key]:
            errs.append(f"'{key}' has {len(v)} item(s); give at least {MIN_ITEMS[key]} specific ones")
    if errs:
        return errs
    if language_code == "tr":
        items = [x for key, _ in _sections(None, with_cuts) for x in pb[key]]
        not_tr = [x for x in items if not _looks_turkish(x)]
        if len(not_tr) > len(items) // 4:
            errs.append(f"{len(not_tr)} of {len(items)} items are not in Turkish, e.g. {not_tr[0]!r}; "
                        "write every item in Turkish")
    if titles:
        import difflib

        normed = [_norm(t) for t in titles]
        for h in pb["example_hooks"]:
            nh = _norm(h)
            if any(difflib.SequenceMatcher(None, nh, t).ratio() > 0.8 for t in normed):
                errs.append(f"example hook {h!r} copies a real title; write a new one")
    return errs


def analyze(llm: LLM, niche: str, shorts: list[ShortInfo], stats: dict, language: str, attempts: int = 4,
            language_code: str = "en", cut_stats: dict | None = None, cut_examples: str = "") -> dict:
    errors: list[str] = []
    schema = PLAYBOOK_SCHEMA
    if cut_examples:
        schema = json.loads(json.dumps(PLAYBOOK_SCHEMA))
        schema["required"].append("cut_patterns")
        schema["properties"]["cut_patterns"] = {"type": "array", "items": {"type": "string"}}
    titles = [s.title for s in shorts]
    sections = _sections(None, bool(cut_examples))
    merged: dict[str, list[str]] = {k: [] for k, _ in sections}  # good items collected over all attempts
    for _ in range(attempts):
        raw = llm.complete(build_playbook_messages(niche, shorts, stats, language, errors or None, cut_stats,
                                                   cut_examples), schema)
        try:
            pb = _parse_json(raw)
        except (ValueError, TypeError) as e:
            errors = [f"not valid JSON: {e}"]
            continue
        errors = validate_playbook(pb, language_code, titles, with_cuts=bool(cut_examples))
        if not errors:
            return pb
        log.warning("playbook draft incomplete: %s", "; ".join(errors))
        for key, good in _good_items(pb, language_code, titles, sections).items():
            for x in good:
                if x not in merged[key]:
                    merged[key].append(x)
        if all(len(merged[k]) >= MIN_ITEMS[k] for k, _ in sections):
            log.info("playbook assembled from the good parts of several drafts")
            return merged
    if all(merged[k] for k, _ in sections):
        short = [k for k, _ in sections if len(merged[k]) < MIN_ITEMS[k]]
        log.warning("playbook accepted with fewer items than asked in: %s", ", ".join(short))
        return merged
    raise RuntimeError(f"no usable playbook after {attempts} attempts: {errors}")


def _good_items(pb: Any, language_code: str, titles: list[str], sections) -> dict[str, list[str]]:
    """Per section, the items of a draft that pass the item-level checks (language, not a copied title)."""
    import difflib

    normed = [_norm(t) for t in titles]
    out: dict[str, list[str]] = {}
    if not isinstance(pb, dict):
        return out
    for key, _ in sections:
        items = [x.strip() for x in pb.get(key) or [] if isinstance(x, str) and x.strip()]
        if language_code == "tr":
            items = [x for x in items if _looks_turkish(x)]
        if key == "example_hooks":
            items = [h for h in items
                     if not any(difflib.SequenceMatcher(None, _norm(h), t).ratio() > 0.8 for t in normed)]
        out[key] = items
    return out


def render_markdown(name: str, niche: str, pb: dict, stats: dict, shorts: list[ShortInfo], queries: list[str],
                    cut_stats: dict | None = None, length: dict | None = None) -> str:
    md = [f"# Shorts playbook: {name}", "",
          f"Niche: {niche}. Learned from {stats.get('count', 0)} top Shorts "
          f"({', '.join(queries)}), {datetime.now():%Y-%m-%d}. Edit freely: this file is what the clip picker reads.", ""]
    for key, heading in _sections(pb):
        md += [f"## {heading}", *[f"- {x.strip()}" for x in pb[key]], ""]
    if length:
        md += ["## Target length (used by the clip picker)",
               f"- Aim for about {length['target_s']:.0f}s; not shorter than {length['min_s']:.0f}s; long ones "
               f"{length['long_s']:.0f}s (from the {length['from']} most-viewed Shorts). A clip ends after the full "
               "answer and its punchline, never mid-thought.", ""]
    if cut_stats and cut_stats.get("matched"):
        c = cut_stats
        md += [f"## Cut study numbers ({c['matched']} of {c['studied']} Shorts matched to their long video)",
               f"- Length {c['duration_s']['median']}s median (middle half {c['duration_s']['p25']}-"
               f"{c['duration_s']['p75']}s)",
               f"- {c['one_continuous_piece_pct']}% are one continuous piece, {c['with_jump_cuts_pct']}% join "
               f"pieces with jump cuts; {c['question_then_answer_pct']}% play a question, then jump to the answer",
               f"- {c['starts_at_pause_pct']}% start at a pause in speech, {c['ends_at_pause_pct']}% end at one",
               f"- Pieces come from about {c['median_source_span_s']}s of the long video", ""]
    if stats.get("count"):
        d = stats["duration_s"]
        md += ["## Numbers from the research",
               f"- Length: median {d['median']}s (middle half {d['p25']}-{d['p75']}s)",
               f"- Titles: median {stats['title_chars_median']} characters; {stats['titles_with_question_pct']}% ask "
               f"a question, {stats['titles_with_number_pct']}% use a number, {stats['titles_with_quote_pct']}% "
               f"quote someone, {stats['titles_with_caps_word_pct']}% have a CAPS word",
               f"- Median views {stats['median_views']:,}; median engagement {stats['median_engagement_pct']}%",
               f"- Common hashtags: {' '.join(stats['top_hashtags']) or '-'}", ""]
    md += [SOURCES_HEADING, *[f"- [{s.title}]({s.url}) - {s.views:,} views, {s.duration_s:.0f}s" for s in shorts[:30]], ""]
    return "\n".join(md)


def hashtag_query(tag: str) -> str:
    tag = tag.strip()
    m = re.search(r"/hashtag/([^/?#\s]+)", tag)  # a pasted youtube.com/hashtag/... link
    if m:
        from urllib.parse import unquote
        tag = unquote(m.group(1))
    tag = tag.strip("[]()").lstrip("#").strip()
    return f"#{tag}" if tag else ""


def build_playbook(llm: LLM, researcher: ShortsResearcher, out_dir: Path, name: str, niche: str,
                   queries: list[str], region: str | None, language_code: str, language_name: str, days: int,
                   per_query: int, captions: bool, hashtags: list[str] | None = None, recent: int = 0,
                   recent_days: int = 30, study_count: int = 0, fetcher=None, fresh: bool = False) -> Path:
    from . import cutstudy
    tags = [t for t in (hashtag_query(h) for h in hashtags or []) if t]
    all_queries = list(queries) + tags
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{name}.study.json"
    key = {"queries": all_queries, "region": region, "language": language_code, "days": days,
           "per_query": per_query, "recent": recent, "recent_days": recent_days, "study": study_count}
    cached = None if fresh else _load_study_cache(cache_path, key)
    if cached:
        shorts, results = cached
        log.info("reusing the research and cut study saved %s (%d Shorts, %d studied); --fresh redoes them",
                 cache_path.name, len(shorts), len(results))
    else:
        shorts, results = _research_and_study(researcher, all_queries, region, language_code, days, per_query,
                                              recent, recent_days, study_count, captions, fetcher)
        import time as _t
        cache_path.write_text(json.dumps({"key": key, "saved": _t.time(),
                                          "shorts": [asdict(s) for s in shorts],
                                          "results": [asdict(r) for r in results]}, ensure_ascii=False),
                              encoding="utf-8")
    stats = compute_stats(shorts)
    cut_stats, examples = None, ""
    if results:
        cut_stats = cutstudy.summarize(results)
        examples = cutstudy.examples_text(results)
        log.info("cut study: %d of %d Shorts had speech, %d matched to their long video",
                 cut_stats["with_speech"], len(results), cut_stats["matched"])
    return _finish_playbook(llm, out_dir, name, niche, shorts, results, stats, cut_stats, examples, all_queries,
                            region, language_code, language_name)


STUDY_CACHE_HOURS = 72


def _load_study_cache(path: Path, key: dict):
    from . import cutstudy
    import time as _t
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("key") != key or _t.time() - float(data.get("saved", 0)) > STUDY_CACHE_HOURS * 3600:
            return None
        shorts = [ShortInfo(**s) for s in data["shorts"]]
        results = [cutstudy.CutResult(**r) for r in data["results"]]
    except (ValueError, TypeError, KeyError):
        return None
    return shorts, results


def _research_and_study(researcher, all_queries, region, language_code, days, per_query, recent, recent_days,
                        study_count, captions, fetcher):
    from . import cutstudy
    shorts = researcher.research(all_queries, region, language_code, days, per_query,
                                 recent=[(t, recent_days, recent) for t in all_queries] if recent else None)
    if len(shorts) < 5:
        raise RuntimeError(f"only {len(shorts)} Shorts found; use broader or more queries/hashtags, or more --days")
    log.info("researched %d Shorts", len(shorts))
    if language_code == "tr":  # hashtags like #futbol also bring English/Spanish Shorts: keep the Turkish ones
        tr = [s for s in shorts if _looks_turkish(f"{s.title} {s.description}")]
        log.info("%d of them are in Turkish", len(tr))
        if len(tr) >= 5:
            shorts = tr
    if captions:
        fetch_openings(shorts[:60], language_code)
    results = []
    if study_count:
        if fetcher is None:
            cutstudy.ensure_fresh_ytdlp()
        fetcher = fetcher or cutstudy.YtFetcher(language_code)
        try:
            # study the biggest hits and the newest ones (newest = what works right now)
            newest = sorted(shorts, key=lambda s: s.published_at, reverse=True)
            picked: list[ShortInfo] = []
            for s in [x for pair in zip(shorts, newest) for x in pair]:
                if s not in picked:
                    picked.append(s)
            results = cutstudy.study(fetcher, picked, language_code, study_count)
        finally:
            if hasattr(fetcher, "close"):
                fetcher.close()
    return shorts, results


def _finish_playbook(llm, out_dir, name, niche, shorts, results, stats, cut_stats, examples, all_queries, region,
                     language_code, language_name) -> Path:
    from . import cutstudy
    length = cutstudy.length_target(shorts, results)
    pb = analyze(llm, niche, shorts, stats, language_name, language_code=language_code, cut_stats=cut_stats,
                 cut_examples=examples)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{name}.md"
    md_path.write_text(render_markdown(name, niche, pb, stats, shorts, all_queries, cut_stats, length),
                       encoding="utf-8")
    (out_dir / f"{name}.json").write_text(json.dumps(
        {"name": name, "niche": niche, "queries": all_queries, "region": region, "stats": stats, "playbook": pb,
         "length": length, "cut_study": {"summary": cut_stats, "results": [asdict(r) for r in results]},
         "shorts": [{**asdict(s), "url": s.url} for s in shorts]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path


def load_length(md_path: Path) -> dict | None:
    """The learned length target saved next to a playbook (``<name>.json``), if any."""
    p = md_path.with_suffix(".json")
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if data.get("length"):
        return data["length"]
    d = (data.get("stats") or {}).get("duration_s")  # older playbooks: overall research numbers
    return {"min_s": d["p25"], "target_s": d["median"], "long_s": d["p75"], "from": 0} if d else None


def load_for_prompt(path: Path, max_chars: int = PROMPT_MAX_CHARS) -> str:
    """The playbook as the clip picker sees it: without the Sources list, capped in length."""
    text = path.read_text(encoding="utf-8")
    text = text.split(SOURCES_HEADING)[0].strip()
    return text if len(text) <= max_chars else text[:max_chars].rsplit("\n", 1)[0] + "\n- ..."
