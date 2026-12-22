"""Publishing. Every publisher is invoked ONLY through :func:`dispatch`, which enforces the approval gate (rule 3).

There is deliberately no browser automation of any platform: upload paths are the manual posting packet or the
official APIs (which require your own developer-app audit/review; see README).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..config import Config
from ..db import Database
from ..utils import sha256_file

log = logging.getLogger("shorts_pipeline.publish")


class NotApprovedError(PermissionError):
    pass


@dataclass
class PublishRequest:
    key: str
    video_path: Path
    captions: dict
    packet_dir: Path  # where manual packets go


@dataclass
class PostResult:
    status: str  # "posted" | "packet"
    ref: str | None = None
    detail: str | None = None


class Publisher(Protocol):
    platform: str

    def publish(self, req: PublishRequest) -> PostResult: ...


def check_gate(db: Database, review_root: Path, key: str) -> tuple[Path, dict]:
    """Raise NotApprovedError unless a human approval exists for exactly this video file. Returns (video, captions)."""
    from ..review import TEST_ONLY_MSG, is_test_only
    if is_test_only(review_root, key):
        raise NotApprovedError(TEST_ONLY_MSG.format(key=key))
    ap = db.get_approval(key)
    if ap is None or ap["status"] != "approved":
        state = "rejected" if ap is not None else "not approved"
        raise NotApprovedError(f"{key!r} is {state}; run `review` then `approve {key}` before publishing")
    video = review_root / key / "final.mp4"
    if not video.is_file():
        raise NotApprovedError(f"{video} is missing")
    if ap["final_sha256"] and sha256_file(video) != ap["final_sha256"]:
        raise NotApprovedError(f"{video} changed after approval; re-run `approve {key}`")
    captions = json.loads(ap["edited_captions"]) if ap["edited_captions"] else {}
    if not captions:
        raise NotApprovedError(f"approval for {key!r} has no captions snapshot")
    return video, captions


def dispatch(db: Database, cfg: Config, key: str, publisher: Publisher) -> PostResult | None:
    """Publish one approved video with one publisher (idempotent per platform). None if already done."""
    video, captions = check_gate(db, cfg.review_dir, key)  # <- the only path to any publisher
    if db.has_successful_post(key, publisher.platform):
        log.info("%s already published to %s; skipping", key, publisher.platform)
        return None
    try:
        res = publisher.publish(PublishRequest(key, video, captions, cfg.packets_dir))
    except Exception as e:
        db.record_post(key, publisher.platform, "failed", detail=str(e)[:500])
        raise
    db.record_post(key, publisher.platform, res.status, res.ref, res.detail)
    return res


def publish_all(db: Database, cfg: Config, publishers: list[Publisher]) -> list[tuple[str, str, PostResult | None]]:
    """Iterate approved videos and call each enabled publisher. Unapproved videos are never touched."""
    out = []
    for v in db.list_videos(status="approved"):
        for p in publishers:
            out.append((v["video_key"], p.platform, dispatch(db, cfg, v["video_key"], p)))
        if all(db.has_successful_post(v["video_key"], p.platform) for p in publishers):
            db.upsert_video(v["video_key"], v["niche"], status="published")
    return out


def build_publishers(cfg: Config) -> list[Publisher]:
    pubs: list[Publisher] = []
    for name in cfg.publish.enabled:
        if name == "manual":
            from .manual import ManualPublisher
            pubs.append(ManualPublisher())
        elif name == "youtube":
            from .youtube_api import YouTubePublisher
            pubs.append(YouTubePublisher.from_config(cfg))
        elif name == "tiktok":
            from .tiktok_api import TikTokPublisher
            pubs.append(TikTokPublisher.from_config(cfg))
        elif name == "instagram":
            from .instagram_api import InstagramPublisher
            pubs.append(InstagramPublisher.from_config(cfg))
        else:  # pragma: no cover (config validation prevents this)
            raise ValueError(f"unknown publisher {name}")
    return pubs
