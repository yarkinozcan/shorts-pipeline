"""Cut study: learn HOW viral Shorts are cut out of long videos.

For each studied Short:
1. read its subtitles and info with yt-dlp (text + metadata only, no video is downloaded);
2. find the long video it was cut from: links in its description, a YouTube search for its title / first words,
   and the channel's own recent long uploads;
3. line up the Short's words with the long video's words (3-word anchors on the same diagonal);
4. measure the cut: length, how many pieces were joined (jump cuts), whether it opens with a question and then
   jumps to the answer, whether it starts / ends at a pause in the speech, and keep a few text examples.

Everything here is analysis. Nothing is downloaded for reuse and nothing found here is ever used as footage.
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .render import ffmpeg as ff

log = logging.getLogger("shorts_pipeline.cutstudy")

LONG_MIN_S = 180.0          # a source candidate must be at least this long
MIN_COVERAGE = 0.35         # share of the Short's words found in the source to accept the match
MIN_MATCHED_WORDS = 20
K = 3                       # anchor length in words
_QWORDS_TR = {"mı", "mi", "mu", "mü", "neden", "niye", "nasıl", "ne", "kim", "hangi", "niçin", "nedir", "mısın",
              "misin", "musun", "müsün", "mıydı", "miydi"}
_QWORDS_EN = {"why", "how", "what", "who", "which", "do", "does", "did", "is", "are", "can", "would", "should"}
_YT_LINK = re.compile(r"(?:youtube\.com/(?:watch\?(?:[^\s]*&)?v=|live/)|youtu\.be/)([A-Za-z0-9_-]{11})")

Word = tuple[float, str, str]  # (time, normalized, original)


# ------------------------------------------------------------------ subtitles
def norm_word(w: str) -> str:
    w = w.replace("İ", "i").replace("I", "ı").lower()
    return re.sub(r"[^\w]+", "", w)


def parse_json3(data: dict) -> list[Word]:
    """Words with start times from a YouTube json3 subtitle file (auto captions have per-word offsets; manual
    captions have whole lines, whose words are spread over the line's duration)."""
    out: list[Word] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        t0, dur = ev.get("tStartMs", 0) / 1000, ev.get("dDurationMs", 0) / 1000
        starts = [t0 + s.get("tOffsetMs", 0) / 1000 for s in segs]
        for n, s in enumerate(segs):
            words = (s.get("utf8") or "").split()
            if not words:
                continue
            a = starts[n]
            b = starts[n + 1] if n + 1 < len(starts) else max(a, t0 + dur)
            step = (b - a) / len(words) if len(words) > 1 else 0
            for m, w in enumerate(words):
                nw = norm_word(w)
                if nw:
                    out.append((a + m * step, nw, w))
    out.sort(key=lambda x: x[0])
    return out


Runner = Callable[[list[str], int], str]


class StudyBlocked(RuntimeError):
    """YouTube stopped answering (bot check / repeated rate limits): end the study, keep what was learned."""


def _yt_dlp(args: list[str], timeout: int = 120) -> str:
    proc = ff.run_cmd([sys.executable, "-m", "yt_dlp", *args], timeout=timeout)
    return proc.stdout.decode("utf-8", errors="replace")


def error_reason(e: Exception) -> str:
    """The useful line of a yt-dlp failure (its ERROR line, else the last line), not the command echo."""
    text = getattr(e, "stderr_tail", None) or str(e)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    errs = [ln for ln in lines if ln.startswith("ERROR")]
    return (errs[-1] if errs else lines[-1] if lines else str(e))[:300]


def _kind(reason: str) -> str:
    r = reason.lower()
    if "sign in to confirm" in r or "not a bot" in r:
        return "bot"
    if "429" in r or "too many requests" in r:
        return "rate"
    if "private video" in r or "unavailable" in r or "removed" in r or "members-only" in r:
        return "gone"
    return "other"


def ensure_fresh_ytdlp(max_age_days: int = 14, run=ff.run_cmd) -> None:
    """YouTube changes often and old yt-dlp versions fail with odd errors: update it when it is old."""
    try:
        from yt_dlp.version import __version__ as v
        from datetime import date
        y, m, d = (int(x) for x in v.split(".")[:3])
        if (date.today() - date(y, m, d)).days <= max_age_days:
            return
    except Exception:  # noqa: BLE001 - unknown version format: try the update anyway
        v = "?"
    log.info("updating yt-dlp (installed: %s)", v)
    try:
        run([sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp"], timeout=300)
    except Exception as e:  # noqa: BLE001
        log.warning("could not update yt-dlp: %s", error_reason(e))


class YtFetcher:
    """yt-dlp access (text and metadata only). Cached per video id for one study."""

    def __init__(self, language: str, run: Callable[..., str] = _yt_dlp, sleep: Callable[[float], None] = time.sleep):
        self.lang, self.run, self.sleep = language, run, sleep
        self._cache: dict[str, tuple[dict, list[Word]]] = {}
        self._tmp = tempfile.TemporaryDirectory()
        self.failures_in_a_row = 0
        self.reasons: dict[str, int] = {}

    def _call(self, args: list[str], timeout: int) -> str:
        """Run yt-dlp; wait and retry on rate limits; raise StudyBlocked when YouTube keeps refusing."""
        for attempt in range(3):
            try:
                out = self.run(args, timeout)
                self.failures_in_a_row = 0
                return out
            except Exception as e:  # noqa: BLE001
                reason = error_reason(e)
                kind = _kind(reason)
                self.reasons[kind] = self.reasons.get(kind, 0) + 1
                if kind == "bot":
                    raise StudyBlocked("YouTube asks to 'confirm you are not a bot' for this computer right now; "
                                       "stopping the cut study (try again in an hour)") from e
                if kind == "rate" and attempt < 2:
                    wait = 60 * (attempt + 1)
                    log.warning("YouTube says too many requests; waiting %ds", wait)
                    self.sleep(wait)
                    continue
                self.failures_in_a_row += 1
                if self.failures_in_a_row >= 12:
                    raise StudyBlocked(f"yt-dlp failed 12 times in a row (last: {reason})") from e
                raise RuntimeError(reason) from e
        raise RuntimeError("rate limited")

    def close(self) -> None:
        self._tmp.cleanup()

    def video(self, vid: str) -> tuple[dict, list[Word]]:
        if vid in self._cache:
            return self._cache[vid]
        d = Path(self._tmp.name)
        info, words = {}, []
        try:
            # --ignore-errors: a subtitle that cannot be fetched must not throw away the info that was fetched
            self._call(["--ignore-errors", "--skip-download", "--no-playlist", "--write-info-json", "--write-subs",
                        "--write-auto-subs", "--sub-langs", f"{self.lang}-orig,{self.lang}", "--sub-format", "json3",
                        "--sleep-subtitles", "1", "--sleep-requests", "0.5", "-o", str(d / "%(id)s.%(ext)s"),
                        f"https://www.youtube.com/watch?v={vid}"], 180)
        except StudyBlocked:
            raise
        except Exception as e:  # noqa: BLE001 - one unavailable video must not stop the study
            log.info("skipping %s: %s", vid, str(e))
        ip = d / f"{vid}.info.json"
        if ip.is_file():
            info = json.loads(ip.read_text(encoding="utf-8"))
            self.failures_in_a_row = 0  # only the subtitles failed: YouTube still answers
        subs = sorted(d.glob(f"{vid}*.json3"), key=lambda p: ("-orig" not in p.name, p.name))
        if subs:
            words = parse_json3(json.loads(subs[0].read_text(encoding="utf-8")))
        self._cache[vid] = (info, words)
        return info, words

    def search(self, query: str, n: int = 6) -> list[dict]:
        try:
            data = json.loads(self._call(["--flat-playlist", "-J", f"ytsearch{n}:{query}"], 90) or "{}")
        except StudyBlocked:
            raise
        except Exception as e:  # noqa: BLE001
            log.info("search failed (%s): %s", query, str(e)[:120])
            return []
        return [e for e in data.get("entries") or [] if e and e.get("id")]

    def channel_uploads(self, channel_id: str, n: int = 15) -> list[dict]:
        """Recent long uploads and past livestreams (talk shows are often streams)."""
        out: list[dict] = []
        for tab in ("videos", "streams"):
            try:
                data = json.loads(self._call(["--flat-playlist", "-J", "--playlist-end", str(n),
                                              f"https://www.youtube.com/channel/{channel_id}/{tab}"], 90) or "{}")
            except StudyBlocked:
                raise
            except Exception as e:  # noqa: BLE001 - many channels have no streams tab
                log.debug("channel %s listing failed (%s): %s", tab, channel_id, str(e)[:120])
                continue
            out += [e for e in data.get("entries") or [] if e and e.get("id")]
        return out


# ------------------------------------------------------------------ alignment
@dataclass
class Piece:
    short_start: float
    short_end: float
    src_start: float
    src_end: float
    i0: int  # word index range in the short
    i1: int
    j0: int  # word index range in the source
    j1: int


def align(short: list[Word], src: list[Word], k: int = K) -> list[Piece]:
    """Pieces of the Short that appear in the source, in the Short's order."""
    S, L = [w[1] for w in short], [w[1] for w in src]
    if len(S) < k or len(L) < k:
        return []
    index: dict[tuple, list[int]] = defaultdict(list)
    for j in range(len(L) - k + 1):
        index[tuple(L[j:j + k])].append(j)
    anchors = [(i, j) for i in range(len(S) - k + 1)
               for j in (index.get(tuple(S[i:i + k])) or []) if len(index[tuple(S[i:i + k])]) <= 6]
    runs: list[list[tuple[int, int]]] = []
    for i, j in sorted(anchors):
        best = None
        for r in runs:
            li, lj = r[-1]
            if 0 < i - li <= 6 and abs((j - i) - (lj - li)) <= 4 and j > lj:
                if best is None or abs((j - i) - (lj - li)) < abs((j - i) - (best[-1][1] - best[-1][0])):
                    best = r
        if best is not None:
            best.append((i, j))
        else:
            runs.append([(i, j)])
    runs = [r for r in runs if len(r) >= 3]
    runs.sort(key=lambda r: -(r[-1][0] - r[0][0]))
    taken: list[tuple[int, int]] = []
    chosen = []
    for r in runs:
        a, b = r[0][0], r[-1][0] + k - 1
        if any(min(b, tb) - max(a, ta) > 0.3 * (b - a) for ta, tb in taken):
            continue
        taken.append((a, b))
        chosen.append(r)
    pieces = []
    for r in sorted(chosen, key=lambda r: r[0][0]):
        i0, j0 = r[0]
        i1, j1 = r[-1][0] + k - 1, r[-1][1] + k - 1
        pieces.append(Piece(short[i0][0], short[i1][0] + 0.4, src[j0][0], src[j1][0] + 0.4, i0, i1, j0, j1))
    return pieces


def merge_pieces(pieces: list[Piece], gap_s: float = 1.5) -> list[Piece]:
    """Join pieces that continue each other in the source (a caption mismatch is not a cut)."""
    out: list[Piece] = []
    for p in pieces:
        if out and -0.5 <= p.src_start - out[-1].src_end <= gap_s:
            q = out[-1]
            out[-1] = Piece(q.short_start, p.short_end, q.src_start, p.src_end, q.i0, p.i1, q.j0, p.j1)
        else:
            out.append(p)
    return out


def is_question(text: str, lang: str) -> bool:
    if "?" in text:
        return True
    words = {norm_word(w) for w in text.split()}
    return bool(words & (_QWORDS_TR if lang == "tr" else _QWORDS_EN))


# ------------------------------------------------------------------ one Short
@dataclass
class CutResult:
    short_id: str
    short_title: str
    views: int
    duration_s: float
    source_id: str = ""
    source_title: str = ""
    coverage: float = 0.0
    pieces: list[dict] = field(default_factory=list)
    jump_cuts: int = 0
    reordered: bool = False
    question_first: bool = False
    source_span_s: float = 0.0
    starts_at_pause: bool = False
    ends_at_pause: bool = False
    speech_s: float = 0.0
    before: str = ""   # source words just before the clip
    opening: str = ""  # first words of the clip
    ending: str = ""   # last words of the clip
    after: str = ""    # source words just after the clip
    words: int = 0          # words spoken in the Short (0 = music only / no subtitles)
    short_open: str = ""    # the Short's own first and last words (known even when the source is not found)
    short_end: str = ""
    best_coverage: float = 0.0

    @property
    def matched(self) -> bool:
        return bool(self.source_id)


def _text(words: list[Word], a: int, b: int) -> str:
    return " ".join(w[2] for w in words[max(0, a):max(0, b)])


def measure(short: list[Word], src: list[Word], pieces: list[Piece], lang: str, res: CutResult) -> CutResult:
    pieces = merge_pieces(pieces)
    res.pieces = [{k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(p).items()} for p in pieces]
    res.jump_cuts = len(pieces) - 1
    res.reordered = any(b.src_start < a.src_start for a, b in zip(pieces, pieces[1:]))
    res.source_span_s = round(max(p.src_end for p in pieces) - min(p.src_start for p in pieces), 1)
    res.speech_s = round(sum(p.short_end - p.short_start for p in pieces), 1)
    first, last = pieces[0], pieces[-1]
    if len(pieces) >= 2:
        nxt = pieces[1]
        q_text = _text(short, first.i0, first.i1 + 1)
        res.question_first = (first.short_end - first.short_start <= 15 and nxt.src_start - first.src_end >= 4
                              and is_question(q_text, lang))
    gaps = [src[n + 1][0] - src[n][0] for n in range(len(src) - 1)]
    typical = statistics.median(gaps) if gaps else 0.3
    res.starts_at_pause = first.j0 == 0 or src[first.j0][0] - src[first.j0 - 1][0] >= max(0.7, 2.5 * typical)
    end_j = last.j1
    res.ends_at_pause = end_j + 1 >= len(src) or src[end_j + 1][0] - src[end_j][0] >= max(0.7, 2.5 * typical)
    res.before = _text(src, first.j0 - 14, first.j0)
    res.opening = _text(short, first.i0, first.i0 + 14)
    res.ending = _text(short, max(last.i0, last.i1 - 13), last.i1 + 1)
    res.after = _text(src, end_j + 1, end_j + 15)
    return res


def _candidates(fetch: YtFetcher, info: dict, words: list[Word], title: str) -> list[str]:
    ids: list[str] = []

    def add(vid: str | None, dur: Any = None) -> None:
        if vid and vid not in ids and vid != info.get("id") and (dur is None or float(dur or 0) >= LONG_MIN_S):
            ids.append(vid)
    for vid in _YT_LINK.findall(info.get("description") or ""):
        add(vid)
    clean = re.sub(r"#\S+|[^\w\s'’]", " ", title).strip()
    clean = " ".join(clean.split()[:12])
    if clean:
        for e in fetch.search(clean):
            add(e.get("id"), e.get("duration"))
    spoken = " ".join(w[2] for w in words[:14])
    if spoken:
        for e in fetch.search(spoken):
            add(e.get("id"), e.get("duration"))
    if info.get("channel_id"):
        for e in fetch.channel_uploads(info["channel_id"]):
            add(e.get("id"), e.get("duration"))
    return ids


def study_short(fetch: YtFetcher, short_id: str, title: str, views: int, duration: float, lang: str,
                max_candidates: int = 8) -> CutResult:
    res = CutResult(short_id, title, views, duration)
    info, words = fetch.video(short_id)
    res.words = len(words)
    if info.get("duration"):
        res.duration_s = float(info["duration"])
    if len(words) < 12:
        log.info("%s: no speech/subtitles (music edit?), skipped", short_id)
        return res
    res.short_open = " ".join(w[2] for w in words[:16])
    res.short_end = " ".join(w[2] for w in words[-16:])
    cands = _candidates(fetch, info, words, title)[:max_candidates]
    tried = 0
    for vid in cands:
        src_info, src_words = fetch.video(vid)
        if float(src_info.get("duration") or 0) < LONG_MIN_S or len(src_words) < 50:
            continue
        tried += 1
        pieces = align(words, src_words)
        hit = sum(p.i1 - p.i0 + 1 for p in pieces)
        covered = hit / len(words)
        res.best_coverage = max(res.best_coverage, round(covered, 2))
        if covered >= MIN_COVERAGE and hit >= min(MIN_MATCHED_WORDS, len(words) // 2):
            res.source_id, res.source_title, res.coverage = vid, src_info.get("title") or vid, round(covered, 2)
            log.info("%s: cut from %s (%d%% of words matched)", short_id, vid, 100 * covered)
            return measure(words, src_words, pieces, lang, res)
    log.info("%s: source video not found (%d candidates, %d long with subtitles, best match %d%%)",
             short_id, len(cands), tried, 100 * res.best_coverage)
    return res


# ------------------------------------------------------------------ aggregate
def _pct(vals: list[float], p: float) -> float:
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))], 1) if vals else 0.0


def summarize(results: list[CutResult]) -> dict:
    m = [r for r in results if r.matched]
    out: dict[str, Any] = {"studied": len(results), "with_speech": sum(r.words >= 12 for r in results),
                           "matched": len(m)}
    if not m:
        return out
    n = len(m)
    out.update({
        "duration_s": {"p25": _pct([r.duration_s for r in m], .25), "median": _pct([r.duration_s for r in m], .5),
                       "p75": _pct([r.duration_s for r in m], .75)},
        "one_continuous_piece_pct": round(100 * sum(r.jump_cuts == 0 for r in m) / n),
        "with_jump_cuts_pct": round(100 * sum(r.jump_cuts > 0 for r in m) / n),
        "median_pieces": statistics.median(r.jump_cuts + 1 for r in m),
        "question_then_answer_pct": round(100 * sum(r.question_first for r in m) / n),
        "reordered_pct": round(100 * sum(r.reordered for r in m) / n),
        "starts_at_pause_pct": round(100 * sum(r.starts_at_pause for r in m) / n),
        "ends_at_pause_pct": round(100 * sum(r.ends_at_pause for r in m) / n),
        "median_source_span_s": _pct([r.source_span_s for r in m], .5),
    })
    return out


def examples_text(results: list[CutResult], limit: int = 8) -> str:
    """Matched cuts with the source text around them, then (source unknown) how other Shorts open and end."""
    lines = []
    others = [r for r in results if not r.matched and r.short_open][:14]
    if others:
        lines.append("Shorts whose long video was not found - how they OPEN and where they STOP:")
        lines += [f"- \"{r.short_title[:70]}\" ({r.views:,} views, {r.duration_s:.0f}s): opens \"{r.short_open}...\" "
                  f"| ends \"...{r.short_end}\"" for r in others]
        lines.append("")
    for r in [r for r in results if r.matched][:limit]:
        kind = ("question, then jump to the answer" if r.question_first else
                f"{r.jump_cuts + 1} pieces joined" if r.jump_cuts else "one continuous piece")
        lines.append(
            f"- \"{r.short_title[:80]}\" ({r.views:,} views, {r.duration_s:.0f}s, {kind}; "
            f"{'starts' if r.starts_at_pause else 'does NOT start'} at a pause, "
            f"{'ends' if r.ends_at_pause else 'does NOT end'} at a pause)\n"
            f"  source just before: \"...{r.before}\"\n  Short opens: \"{r.opening}...\"\n"
            f"  Short ends: \"...{r.ending}\"\n  source just after: \"{r.after}...\"")
    return "\n".join(lines)


def study(fetch: YtFetcher, shorts: list, lang: str, limit: int) -> list[CutResult]:
    """``shorts``: ShortInfo-like objects (video_id, title, views, duration_s), best first."""
    out: list[CutResult] = []
    spoken = 0
    for s in shorts[:limit * 3]:  # music-only edits do not count towards the limit
        if spoken >= limit:
            break
        log.info("cut study %d/%d: %s", spoken + 1, limit, s.title[:70])
        try:
            r = study_short(fetch, s.video_id, s.title, s.views, s.duration_s, lang)
        except StudyBlocked as e:
            log.warning("cut study stopped early: %s. Continuing with the %d studied so far.", e, len(out))
            break
        out.append(r)
        spoken += r.words >= 12
    return out


def length_target(shorts: list, results: list[CutResult]) -> dict | None:
    """Length to aim for: the most-viewed third of the researched Shorts (and the matched cuts, when any)."""
    top = sorted(shorts, key=lambda s: -s.views)[:max(5, len(shorts) // 3)]
    durs = [s.duration_s for s in top if s.duration_s > 0] + [r.duration_s for r in results if r.matched]
    if len(durs) < 5:
        return None
    return {"min_s": _pct(durs, .25), "target_s": _pct(durs, .5), "long_s": _pct(durs, .75), "from": len(durs)}
