"""TikTok Content Posting API: upload to the creator's inbox (draft) via FILE_UPLOAD; the creator finishes in-app.

UNTESTED against the live API in the build sandbox. Needs a TikTok developer app with the Content Posting API
product approved and a user access token with ``video.upload`` scope (env var). See README.
"""
from __future__ import annotations

import os

import requests

from ..config import Config, secret
from . import PostResult, PublishRequest

INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
MAX_SINGLE_CHUNK = 64 * 1024 * 1024


class TikTokPublisher:
    platform = "tiktok"

    def __init__(self, access_token: str, session: requests.Session | None = None):
        self.token, self.http = access_token, session or requests.Session()

    @classmethod
    def from_config(cls, cfg: Config) -> "TikTokPublisher":
        return cls(secret(cfg.publish.tiktok_token_env))  # type: ignore[arg-type]

    def publish(self, req: PublishRequest) -> PostResult:
        size = os.path.getsize(req.video_path)
        if size > MAX_SINGLE_CHUNK:
            raise ValueError("video larger than 64 MB needs chunked upload (not implemented; our videos are ~10 MB)")
        r = self.http.post(INIT_URL, timeout=30, headers={"Authorization": f"Bearer {self.token}",
                                                          "Content-Type": "application/json; charset=UTF-8"},
                           json={"source_info": {"source": "FILE_UPLOAD", "video_size": size,
                                                 "chunk_size": size, "total_chunk_count": 1}})
        body = r.json() if r.content else {}
        if r.status_code != 200 or body.get("error", {}).get("code", "ok") != "ok":
            raise RuntimeError(f"TikTok init failed ({r.status_code}): {str(body)[:300]}")
        data = body["data"]
        with open(req.video_path, "rb") as f:
            up = self.http.put(data["upload_url"], timeout=300, data=f, headers={
                "Content-Type": "video/mp4", "Content-Length": str(size),
                "Content-Range": f"bytes 0-{size - 1}/{size}"})
        if up.status_code not in (200, 201):
            raise RuntimeError(f"TikTok upload failed ({up.status_code}): {up.text[:300]}")
        return PostResult("posted", data.get("publish_id"), "uploaded to TikTok inbox (draft); finish in the app")
