"""YouTube Data API v3 ``videos.insert`` (resumable upload). Requires your own OAuth client/token.

UNTESTED against the live API in the build sandbox. Note: uploads from API projects that have not passed
YouTube's API compliance audit are locked to private. See README.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..config import Config, secret
from . import PostResult, PublishRequest


class YouTubePublisher:
    platform = "youtube"

    def __init__(self, token_file: Path, privacy: str = "private", category_id: str = "25", disclose_synthetic: bool = True):
        self.token_file, self.privacy, self.category_id, self.disclose = token_file, privacy, category_id, disclose_synthetic

    @classmethod
    def from_config(cls, cfg: Config) -> "YouTubePublisher":
        tf = secret(cfg.publish.youtube_token_file_env)
        return cls(Path(tf), cfg.publish.youtube_privacy, cfg.publish.youtube_category_id, cfg.publish.disclose_synthetic)

    def build_body(self, captions: dict) -> dict:
        tags = [t.lstrip("#") for t in captions.get("hashtags", [])][:15]
        return {
            "snippet": {"title": captions["youtube_title"][:100], "description": captions["youtube_description"],
                        "tags": tags, "categoryId": self.category_id},
            "status": {"privacyStatus": self.privacy, "selfDeclaredMadeForKids": False,
                       "containsSyntheticMedia": bool(self.disclose)},
        }

    def publish(self, req: PublishRequest) -> PostResult:
        try:
            from google.oauth2.credentials import Credentials  # lazy
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload
        except ImportError as e:
            raise RuntimeError("install google-api-python-client: pip install 'shorts-pipeline[publish]'") from e
        if not self.token_file.is_file():
            raise FileNotFoundError(f"YouTube token file not found: {self.token_file}")
        creds = Credentials.from_authorized_user_file(str(self.token_file),
                                                      ["https://www.googleapis.com/auth/youtube.upload"])
        yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
        media = MediaFileUpload(str(req.video_path), mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024)
        request = yt.videos().insert(part="snippet,status", body=self.build_body(req.captions), media_body=media)
        response = None
        while response is None:
            _status, response = request.next_chunk()
        return PostResult("posted", response["id"], f"privacy={self.privacy}")
