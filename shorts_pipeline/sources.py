"""The footage allowlist. Rule 1: acquire() refuses anything whose channel is not listed here."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, field_validator


class SourceNotAllowed(PermissionError):
    pass


TEST_ONLY = "test_only"
TEST_EVIDENCE = "TEST MODE: allowlist skipped, no rights checked. This Short can never be approved or published."


class Source(BaseModel):
    channel_id: str
    name: str
    rights_basis: Literal["own", "permission", "cc_by", "test_only"]  # test_only: never approvable/publishable
    evidence: str  # link/path/quote proving the right to reuse (licence page, email, permission note)
    credit_text: str  # shown on screen as "Clip: <credit_text>"
    url: str | None = None
    local_files: dict[str, str] = {}  # video_id -> local path of the creator-supplied/own file

    @field_validator("channel_id", "name", "credit_text")
    @classmethod
    def _nonblank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @field_validator("evidence")
    @classmethod
    def _evidence(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 10:
            raise ValueError("evidence is required (>= 10 chars): where is the proof you may reuse this footage?")
        return v


class SourceRegistry:
    def __init__(self, sources: list[Source] | None = None):
        self._by_channel: dict[str, Source] = {}
        for s in sources or []:
            if s.channel_id in self._by_channel:
                raise ValueError(f"duplicate channel_id {s.channel_id}")
            self._by_channel[s.channel_id] = s

    @classmethod
    def from_file(cls, path: str | Path) -> "SourceRegistry":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"sources file not found: {p} (copy sources.example.yaml and fill in evidence)")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        items = raw.get("sources", []) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError("sources file must contain a 'sources' list")
        return cls([Source(**i) for i in items])

    def is_allowed(self, channel_id: str | None) -> bool:
        return bool(channel_id) and channel_id in self._by_channel

    def require(self, channel_id: str | None) -> Source:
        if not self.is_allowed(channel_id):
            raise SourceNotAllowed(f"channel {channel_id!r} is not in sources.yaml; refusing to use its footage")
        return self._by_channel[channel_id]  # type: ignore[index]

    def get(self, channel_id: str) -> Source | None:
        return self._by_channel.get(channel_id)

    def local_path(self, channel_id: str, video_id: str) -> Path | None:
        src = self.require(channel_id)
        p = src.local_files.get(video_id)
        return Path(p) if p else None

    def with_source(self, source: Source) -> "SourceRegistry":
        """A copy of this registry plus ``source`` (used by test mode for one unlisted channel)."""
        return SourceRegistry([*self._by_channel.values(), source])

    def channel_ids(self) -> list[str]:
        return list(self._by_channel)

    def __len__(self) -> int:
        return len(self._by_channel)
