"""TTS (EdgeTTS with word boundaries, Kokoro) and licensed image providers (Wikimedia, Openverse, Pexels).

All network/ML classes here are UNTESTED against live services in the build sandbox; their response
parsing is unit-tested on canned payloads where practical. Heavy imports are lazy.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import requests

from .transcribe import Word
from .utils import retry_network

log = logging.getLogger("shorts_pipeline.assets")


# ======================= TTS ==============================================
@dataclass
class TTSResult:
    path: Path
    words: list[Word]  # timings relative to the start of ``path`` (seconds)
    duration: float


class TTS(Protocol):
    def synthesize(self, text: str, out_path: Path) -> TTSResult: ...


def estimate_word_timings(text: str, duration: float, lead: float = 0.0, tail: float = 0.0) -> list[Word]:
    """Distribute ``duration`` over words proportionally to character length (Kokoro fallback)."""
    toks = text.split()
    if not toks:
        return []
    span = max(duration - lead - tail, 0.01)
    weights = [len(re.sub(r"\W", "", t)) + 1 for t in toks]
    total = sum(weights)
    t, out = lead, []
    for tok, w in zip(toks, weights):
        d = span * w / total
        out.append(Word(tok, round(t, 4), round(t + d, 4)))
        t += d
    return out


class EdgeTTS:
    """edge-tts (unofficial client of Microsoft's Edge read-aloud service; check its terms before relying on it).
    Provides real WordBoundary events. UNTESTED against the live service in the build sandbox."""

    def __init__(self, voice: str = "en-US-AndrewNeural", rate: str = "+0%"):
        self.voice, self.rate = voice, rate

    def synthesize(self, text: str, out_path: Path) -> TTSResult:
        try:
            import edge_tts  # lazy
        except ImportError as e:
            raise RuntimeError("edge-tts is not installed: pip install 'shorts-pipeline[ml]'") from e
        import asyncio

        from .render import ffmpeg as ff

        out_path = out_path.with_suffix(".mp3")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        async def go() -> list[Word]:
            try:
                comm = edge_tts.Communicate(text, self.voice, rate=self.rate, boundary="WordBoundary")
            except TypeError:  # older edge-tts: word boundaries are the default
                comm = edge_tts.Communicate(text, self.voice, rate=self.rate)
            words: list[Word] = []
            with open(out_path, "wb") as f:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        f.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        s = chunk["offset"] / 1e7  # 100-ns ticks
                        words.append(Word(chunk["text"], s, s + chunk["duration"] / 1e7))
            return words

        words = retry_network(lambda: asyncio.run(go()), exceptions=(OSError,))
        if not words:
            raise RuntimeError("edge-tts returned no word boundaries")
        return TTSResult(out_path, words, ff.duration(out_path))


class KokoroTTS:
    """Kokoro-82M via the ``kokoro`` package (local, CPU or GPU). Word timings are estimated proportionally by
    character length. UNTESTED against the real model in the build sandbox (weights cannot be downloaded there)."""

    SR = 24000

    def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a"):
        self.voice, self.speed, self.lang_code = voice, speed, lang_code
        self._pipe = None

    def synthesize(self, text: str, out_path: Path) -> TTSResult:
        try:
            import numpy as np
            import soundfile as sf  # lazy
            from kokoro import KPipeline  # lazy
        except ImportError as e:
            raise RuntimeError("kokoro/soundfile not installed: pip install 'shorts-pipeline[ml]'") from e
        if self._pipe is None:
            self._pipe = KPipeline(lang_code=self.lang_code)
        chunks = []
        for _gs, _ps, audio in self._pipe(text, voice=self.voice, speed=self.speed):
            chunks.append(np.asarray(audio.detach().cpu() if hasattr(audio, "detach") else audio, dtype="float32"))
        if not chunks:
            raise RuntimeError("Kokoro produced no audio")
        wav = np.concatenate(chunks)
        out_path = out_path.with_suffix(".wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, self.SR)
        dur = len(wav) / self.SR
        return TTSResult(out_path, estimate_word_timings(text, dur), dur)


# ======================= Images ===========================================
@dataclass
class ImageResult:
    path: Path
    license: str
    author: str
    source_url: str
    title: str = ""
    provider: str = ""

    def to_dict(self) -> dict:
        return {"path": str(self.path), "license": self.license, "author": self.author,
                "source_url": self.source_url, "title": self.title, "provider": self.provider}


class ImageProvider(Protocol):
    def find(self, query: str, out_dir: Path, stem: str) -> ImageResult | None: ...


_OK_LICENSE = re.compile(r"^(cc0|pdm|public domain|cc[- ]by(?![- ]n[cd])(?:[- ]sa)?\b|pexels license)", re.IGNORECASE)


def license_ok(name: str | None) -> bool:
    """Accept CC0, public domain, CC BY, CC BY-SA, Pexels. Reject NC/ND and unknown licences."""
    if not name:
        return False
    n = name.strip().lower().replace("_", " ")
    if re.search(r"\bn[cd]\b|-nc|-nd|non.?commercial|no.?deriv", n):
        return False
    return bool(_OK_LICENSE.match(n))


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()


class _HTTPProvider:
    def __init__(self, user_agent: str, session: requests.Session | None = None, max_candidates: int = 5):
        self.http = session or requests.Session()
        self.http.headers.update({"User-Agent": user_agent})
        self.max_candidates = max_candidates

    def _get_json(self, url: str, **kw) -> dict:
        def call():
            r = self.http.get(url, timeout=30, **kw)
            if r.status_code >= 500 or r.status_code == 429:
                raise OSError(f"{url} -> {r.status_code}")
            r.raise_for_status()
            return r.json()
        return retry_network(call, exceptions=(OSError, requests.ConnectionError, requests.Timeout))

    def _download(self, url: str, out_dir: Path, stem: str) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(url.split("?")[0]).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp"):
            ext = ".jpg"
        path = out_dir / f"{stem}{ext}"

        def call():
            with self.http.get(url, timeout=60, stream=True) as r:
                if r.status_code >= 500 or r.status_code == 429:
                    raise OSError(f"download {r.status_code}")
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
        retry_network(call, exceptions=(OSError, requests.ConnectionError, requests.Timeout))
        return path


class WikimediaProvider(_HTTPProvider):
    API = "https://commons.wikimedia.org/w/api.php"

    def search_results(self, query: str) -> list[dict]:
        data = self._get_json(self.API, params={
            "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
            "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": self.max_candidates, "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime", "iiurlwidth": 1600})
        return list((data.get("query", {}).get("pages") or {}).values())

    @staticmethod
    def parse_page(page: dict) -> tuple[str, ImageResult] | None:
        info = (page.get("imageinfo") or [None])[0]
        if not info or not str(info.get("mime", "")).startswith("image/"):
            return None
        meta = info.get("extmetadata", {})
        lic = (meta.get("LicenseShortName") or {}).get("value", "")
        if not license_ok(lic):
            return None
        author = _strip_html((meta.get("Artist") or {}).get("value", "")) or "unknown"
        url = info.get("thumburl") or info.get("url")
        return url, ImageResult(Path(), lic, author, info.get("descriptionurl", ""), page.get("title", ""), "wikimedia")

    def find(self, query: str, out_dir: Path, stem: str) -> ImageResult | None:
        for page in self.search_results(query):
            parsed = self.parse_page(page)
            if parsed:
                url, res = parsed
                res.path = self._download(url, out_dir, stem)
                return res
        return None


class OpenverseProvider(_HTTPProvider):
    API = "https://api.openverse.org/v1/images/"

    @staticmethod
    def parse_result(r: dict) -> tuple[str, ImageResult] | None:
        lic = f"CC {str(r.get('license', '')).upper()} {r.get('license_version', '')}".strip() \
            if r.get("license") not in ("cc0", "pdm") else str(r["license"]).upper()
        if not license_ok(lic) or not r.get("url"):
            return None
        return r["url"], ImageResult(Path(), lic, r.get("creator") or "unknown",
                                     r.get("foreign_landing_url") or r["url"], r.get("title") or "", "openverse")

    def find(self, query: str, out_dir: Path, stem: str) -> ImageResult | None:
        data = self._get_json(self.API, params={"q": query, "license_type": "commercial,modification",
                                                "page_size": self.max_candidates, "mature": "false"})
        for r in data.get("results", []):
            parsed = self.parse_result(r)
            if parsed:
                url, res = parsed
                try:
                    res.path = self._download(url, out_dir, stem)
                except (OSError, requests.RequestException) as e:
                    log.warning("openverse download failed (%s); trying next", e)
                    continue
                return res
        return None


class PexelsProvider(_HTTPProvider):
    API = "https://api.pexels.com/v1/search"

    def __init__(self, api_key: str, user_agent: str, session: requests.Session | None = None, max_candidates: int = 5):
        super().__init__(user_agent, session, max_candidates)
        self.http.headers.update({"Authorization": api_key})

    def find(self, query: str, out_dir: Path, stem: str) -> ImageResult | None:
        data = self._get_json(self.API, params={"query": query, "per_page": self.max_candidates,
                                                "orientation": "portrait"})
        for p in data.get("photos", []):
            url = (p.get("src") or {}).get("large2x") or (p.get("src") or {}).get("large")
            if url:
                path = self._download(url, out_dir, stem)
                return ImageResult(path, "Pexels License", p.get("photographer") or "unknown",
                                   p.get("url", url), p.get("alt") or "", "pexels")
        return None


def make_title_card(text: str, path: Path, width: int = 1080, height: int = 1920) -> Path:
    """Generated fallback visual (no licence needed): gradient with the text, drawn with OpenCV."""
    import cv2
    import numpy as np

    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    img = np.zeros((height, width, 3), np.uint8)
    img[..., 0] = (60 + 80 * y).astype(np.uint8)
    img[..., 1] = (30 + 40 * y).astype(np.uint8)
    img[..., 2] = (90 - 40 * y).astype(np.uint8)
    words = (re.sub(r"[^\x20-\x7e]", "", text) or "...").split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 14 and cur:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    scale = width / 300
    y0 = int(height * 0.35)
    for i, line in enumerate(lines[:6]):
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 6)
        cv2.putText(img, line, ((width - tw) // 2, y0 + i * int(th * 1.8)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 6, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"could not write {path}")
    return path


def fetch_image(providers: list[ImageProvider], query: str, out_dir: Path, stem: str) -> ImageResult | None:
    """First licensed hit across providers, in order. Provider errors are logged and skipped."""
    for p in providers:
        try:
            res = p.find(query, out_dir, stem)
        except (OSError, requests.RequestException, ValueError, KeyError) as e:
            log.warning("%s failed for %r: %s", type(p).__name__, query, e)
            continue
        if res:
            return res
    return None
