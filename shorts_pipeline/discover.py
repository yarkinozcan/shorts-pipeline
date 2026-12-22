"""Discovery: list uploads of allowlisted channels, score by trend keywords/recency, choose a heatmap peak window."""
from __future__ import annotations

import logging
import re
import sys
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

import requests

from .render import ffmpeg as ff
from .sources import SourceRegistry
from .utils import retry_network

log = logging.getLogger("shorts_pipeline.discover")

API = "https://www.googleapis.com/youtube/v3"
_STOP = set("the a an and or of to in on for with is are was were be this that it its at by from as how why what "
            "new vs you your i we they he she not but about will can do does just more most".split())


@dataclass
class Candidate:
    video_id: str
    channel_id: str
    title: str
    duration_s: float
    views: int = 0
    published_at: str | None = None
    heatmap: list[dict] | None = None
    score: float = 0.0
    url: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Discoverer(Protocol):
    def candidates(self, niche_keywords: list[str], channel_ids: list[str]) -> list[Candidate]: ...


# ---------------- heatmap -------------------------------------------------
def parse_heatmap(raw) -> list[dict]:
    """Normalise yt-dlp ``heatmap`` entries to [{start_time,end_time,value}]; drop malformed ones."""
    out = []
    for e in raw or []:
        try:
            out.append({"start_time": float(e["start_time"]), "end_time": float(e["end_time"]),
                        "value": float(e["value"])})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def select_peak_window(heatmap, duration: float, before: float = 30.0, after: float = 60.0) -> tuple[float, float] | None:
    """Peak = max value among entries starting outside the first/last 5% of the video.

    Window = [max(0, peak_start-before), min(duration, peak_start+after)]. None if no usable heatmap.
    """
    hm = parse_heatmap(heatmap)
    if not hm or duration <= 0:
        return None
    lo, hi = 0.05 * duration, 0.95 * duration
    usable = [e for e in hm if lo <= e["start_time"] <= hi]
    if not usable:
        return None
    peak = max(usable, key=lambda e: e["value"])
    return max(0.0, peak["start_time"] - before), min(duration, peak["start_time"] + after)


def fallback_window(duration: float, length: float = 90.0) -> tuple[float, float]:
    """Middle ``length`` seconds of the video (or the whole video if shorter)."""
    if duration <= length:
        return 0.0, duration
    start = (duration - length) / 2
    return start, start + length


def choose_window(duration: float, heatmap, fallback: str = "middle", before: float = 30.0,
                  after: float = 60.0) -> tuple[float, float] | None:
    w = select_peak_window(heatmap, duration, before, after)
    if w is not None:
        return w
    if fallback == "middle":
        return fallback_window(duration, before + after)
    return None  # "skip"


def fetch_heatmap(video_id: str) -> list[dict] | None:
    """Heatmap via ``yt-dlp -J``. UNTESTED against live YouTube in the build sandbox."""
    proc = ff.run_cmd([sys.executable, "-m", "yt_dlp", "-J", "--skip-download", "--no-playlist",
                       f"https://www.youtube.com/watch?v={video_id}"], timeout=120)
    info = json.loads(proc.stdout.decode("utf-8"))
    return parse_heatmap(info.get("heatmap")) or None


# ---------------- keywords & scoring -------------------------------------
def extract_keywords(titles: list[str], top: int = 15) -> list[str]:
    """Most frequent non-stopword tokens across recent titles (a cheap local 'trending topics' signal)."""
    c: Counter[str] = Counter()
    for t in titles:
        for w in set(re.findall(r"[a-zA-Z][a-zA-Z0-9']{2,}", t.lower())):
            if w not in _STOP:
                c[w] += 1
    return [w for w, n in c.most_common(top) if n >= 2]


def score_candidate(c: Candidate, keywords: list[str], now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    kw = sum(1 for k in keywords if k.lower() in c.title.lower())
    age_days = 30.0
    if c.published_at:
        try:
            age_days = max(0.5, (now - datetime.fromisoformat(c.published_at.replace("Z", "+00:00"))).total_seconds() / 86400)
        except ValueError:
            pass
    velocity = c.views / age_days
    return round(2.0 * kw + (velocity ** 0.5) / 10.0, 4)


def rank(cands: list[Candidate], keywords: list[str], sources: SourceRegistry, exclude_ids: set[str],
         min_duration: float = 120.0, now: datetime | None = None) -> list[Candidate]:
    """Allowlisted, unused, long enough, sorted by score desc (ties by video_id for determinism)."""
    ok = [c for c in cands if sources.is_allowed(c.channel_id) and c.video_id not in exclude_ids
          and c.duration_s >= min_duration]
    for c in ok:
        c.score = score_candidate(c, keywords, now)
    return sorted(ok, key=lambda c: (-c.score, c.video_id))


# ---------------- YouTube Data API ---------------------------------------
_ISO = re.compile(r"^P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def parse_iso_duration(s: str) -> float:
    m = _ISO.match(s or "")
    if not m:
        raise ValueError(f"bad ISO-8601 duration {s!r}")
    d, h, mi, sec = (int(x or 0) for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + sec


class YouTubeDiscoverer:
    """Lists recent uploads of allowlisted channels via the YouTube Data API v3 (API key from env).
    UNTESTED against the live API in the build sandbox (response parsing is unit-tested on canned JSON)."""

    def __init__(self, api_key: str, session: requests.Session | None = None, per_channel: int = 15):
        self.key, self.http, self.per_channel = api_key, session or requests.Session(), per_channel

    def _get(self, path: str, **params) -> dict:
        def call():
            r = self.http.get(f"{API}/{path}", params={**params, "key": self.key}, timeout=30)
            if r.status_code >= 500:
                raise OSError(f"YouTube API {r.status_code}")
            if r.status_code != 200:
                raise RuntimeError(f"YouTube API error {r.status_code}: {r.text[:300]}")
            return r.json()
        return retry_network(call, exceptions=(OSError, requests.RequestException))

    def candidates(self, niche_keywords: list[str], channel_ids: list[str]) -> list[Candidate]:
        out: list[Candidate] = []
        for ch in channel_ids:
            uploads = "UU" + ch[2:] if ch.startswith("UC") else None
            if uploads is None:
                data = self._get("channels", part="contentDetails", id=ch)
                items = data.get("items") or []
                if not items:
                    log.warning("channel %s not found", ch)
                    continue
                uploads = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
            pl = self._get("playlistItems", part="contentDetails", playlistId=uploads, maxResults=self.per_channel)
            ids = [i["contentDetails"]["videoId"] for i in pl.get("items", [])]
            if not ids:
                continue
            vids = self._get("videos", part="contentDetails,statistics,snippet", id=",".join(ids))
            out.extend(self.parse_videos(vids, ch))
        return out

    @staticmethod
    def parse_videos(payload: dict, channel_id: str) -> list[Candidate]:
        res = []
        for v in payload.get("items", []):
            try:
                res.append(Candidate(
                    video_id=v["id"], channel_id=v["snippet"].get("channelId", channel_id),
                    title=v["snippet"]["title"], duration_s=parse_iso_duration(v["contentDetails"]["duration"]),
                    views=int(v.get("statistics", {}).get("viewCount", 0)),
                    published_at=v["snippet"].get("publishedAt"),
                    url=f"https://www.youtube.com/watch?v={v['id']}"))
            except (KeyError, ValueError) as e:
                log.warning("skipping malformed video item: %s", e)
        return res
