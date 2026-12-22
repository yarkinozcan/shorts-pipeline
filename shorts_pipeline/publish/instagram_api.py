"""Instagram Graph API Reels: create container -> poll status -> media_publish.

The API pulls the video from a public URL: ``publish.instagram_video_base_url`` must point at a host YOU control
where the approved ``<key>/final.mp4`` files are served. UNTESTED against the live API in the build sandbox.
Needs a Meta app with instagram_content_publish (app review) and a professional Instagram account.
"""
from __future__ import annotations

import time

import requests

from ..config import Config, ConfigError, secret
from . import PostResult, PublishRequest

GRAPH = "https://graph.facebook.com/v21.0"


class InstagramPublisher:
    platform = "instagram"

    def __init__(self, token: str, user_id: str, video_base_url: str, session: requests.Session | None = None,
                 poll_s: float = 5.0, max_polls: int = 60, sleep=time.sleep):
        self.token, self.user_id, self.base = token, user_id, video_base_url.rstrip("/")
        self.http, self.poll_s, self.max_polls, self.sleep = session or requests.Session(), poll_s, max_polls, sleep

    @classmethod
    def from_config(cls, cfg: Config) -> "InstagramPublisher":
        if not cfg.publish.instagram_video_base_url:
            raise ConfigError("publish.instagram_video_base_url is required for the Instagram publisher")
        return cls(secret(cfg.publish.instagram_token_env), secret(cfg.publish.instagram_user_id_env),  # type: ignore[arg-type]
                   cfg.publish.instagram_video_base_url)

    def _check(self, r: requests.Response, what: str) -> dict:
        body = r.json() if r.content else {}
        if r.status_code != 200 or "error" in body:
            raise RuntimeError(f"Instagram {what} failed ({r.status_code}): {str(body)[:300]}")
        return body

    def publish(self, req: PublishRequest) -> PostResult:
        video_url = f"{self.base}/{req.key}/final.mp4"
        c = self._check(self.http.post(f"{GRAPH}/{self.user_id}/media", timeout=60, data={
            "media_type": "REELS", "video_url": video_url, "caption": req.captions["instagram_caption"],
            "access_token": self.token}), "container creation")
        cid = c["id"]
        for _ in range(self.max_polls):
            s = self._check(self.http.get(f"{GRAPH}/{cid}", timeout=30,
                                          params={"fields": "status_code", "access_token": self.token}), "status poll")
            code = s.get("status_code")
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise RuntimeError(f"Instagram container {cid} ended in state {code}")
            self.sleep(self.poll_s)
        else:
            raise TimeoutError(f"Instagram container {cid} not FINISHED after {self.max_polls} polls")
        p = self._check(self.http.post(f"{GRAPH}/{self.user_id}/media_publish", timeout=60,
                                       data={"creation_id": cid, "access_token": self.token}), "publish")
        return PostResult("posted", p["id"], video_url)
