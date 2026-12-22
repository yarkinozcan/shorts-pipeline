"""SQLite state: videos, stage_runs, posts, assets, approvals. Writes are idempotent upserts."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
  video_key TEXT PRIMARY KEY, niche TEXT NOT NULL, source_video_id TEXT, channel_id TEXT,
  structure TEXT, status TEXT NOT NULL DEFAULT 'running', title TEXT, final_path TEXT,
  final_sha256 TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS stage_runs (
  video_key TEXT NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
  error TEXT, updated_at REAL NOT NULL, PRIMARY KEY (video_key, stage));
CREATE TABLE IF NOT EXISTS posts (
  video_key TEXT NOT NULL, platform TEXT NOT NULL, status TEXT NOT NULL, post_ref TEXT, detail TEXT,
  created_at REAL NOT NULL, PRIMARY KEY (video_key, platform));
CREATE TABLE IF NOT EXISTS assets (
  video_key TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL, license TEXT, author TEXT,
  source_url TEXT, title TEXT, PRIMARY KEY (video_key, kind, path));
CREATE TABLE IF NOT EXISTS approvals (
  video_key TEXT PRIMARY KEY, status TEXT NOT NULL, reason TEXT, edited_captions TEXT,
  final_sha256 TEXT, decided_at REAL NOT NULL);
"""

VIDEO_STATUSES = {"running", "failed", "review", "approved", "rejected", "published", "split"}
# "split": a clips-mode source run whose Shorts were filed as their own videos (<key>-c1, <key>-c2, ...)
STAGE_STATUSES = {"running", "completed", "failed"}


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- videos ----------------------------------------------------------
    def upsert_video(self, key: str, niche: str, **fields: Any) -> None:
        allowed = {"source_video_id", "channel_id", "structure", "status", "title", "final_path", "final_sha256"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown video fields: {sorted(bad)}")
        if "status" in fields and fields["status"] not in VIDEO_STATUSES:
            raise ValueError(f"invalid video status {fields['status']!r}")
        now = time.time()
        cols = ["video_key", "niche", "created_at", "updated_at", *fields]
        vals = [key, niche, now, now, *fields.values()]
        updates = ", ".join(f"{c}=excluded.{c}" for c in ["updated_at", *fields])
        self.conn.execute(
            f"INSERT INTO videos ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT(video_key) DO UPDATE SET {updates}", vals)
        self.conn.commit()

    def get_video(self, key: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM videos WHERE video_key=?", (key,)).fetchone()

    def list_videos(self, status: str | None = None, niche: str | None = None) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM videos WHERE 1=1", []
        if status:
            q += " AND status=?"; args.append(status)
        if niche:
            q += " AND niche=?"; args.append(niche)
        return self.conn.execute(q + " ORDER BY created_at, video_key", args).fetchall()

    def last_structure(self, niche: str, exclude_key: str | None = None) -> str | None:
        row = self.conn.execute(
            "SELECT structure FROM videos WHERE niche=? AND structure IS NOT NULL AND video_key IS NOT ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1", (niche, exclude_key)).fetchone()
        return row["structure"] if row else None

    def used_source_ids(self, niche: str | None = None) -> set[str]:
        q = "SELECT source_video_id FROM videos WHERE source_video_id IS NOT NULL AND status != 'failed'"
        args: tuple = ()
        if niche:
            q += " AND niche=?"; args = (niche,)
        return {r[0] for r in self.conn.execute(q, args)}

    def resumable_video(self, niche: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM videos WHERE niche=? AND status IN ('running','failed') "
            "ORDER BY created_at DESC LIMIT 1", (niche,)).fetchone()

    # ---- stages ----------------------------------------------------------
    def set_stage(self, key: str, stage: str, status: str, error: str | None = None) -> None:
        if status not in STAGE_STATUSES:
            raise ValueError(f"invalid stage status {status!r}")
        now = time.time()
        inc = 1 if status == "running" else 0
        self.conn.execute(
            "INSERT INTO stage_runs (video_key, stage, status, attempt, error, updated_at) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(video_key, stage) DO UPDATE SET status=excluded.status, "
            "attempt=stage_runs.attempt+?, error=excluded.error, updated_at=excluded.updated_at",
            (key, stage, status, inc, error, now, inc))
        self.conn.commit()

    def stage_status(self, key: str, stage: str) -> str | None:
        r = self.conn.execute("SELECT status FROM stage_runs WHERE video_key=? AND stage=?", (key, stage)).fetchone()
        return r["status"] if r else None

    def stage_attempts(self, key: str, stage: str) -> int:
        r = self.conn.execute("SELECT attempt FROM stage_runs WHERE video_key=? AND stage=?", (key, stage)).fetchone()
        return r["attempt"] if r else 0

    # ---- assets ----------------------------------------------------------
    def add_asset(self, key: str, kind: str, path: str, license: str | None = None, author: str | None = None,
                  source_url: str | None = None, title: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO assets (video_key, kind, path, license, author, source_url, title) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(video_key, kind, path) DO UPDATE SET license=excluded.license, author=excluded.author, "
            "source_url=excluded.source_url, title=excluded.title",
            (key, kind, str(path), license, author, source_url, title))
        self.conn.commit()

    def list_assets(self, key: str, kind: str | None = None) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM assets WHERE video_key=?", [key]
        if kind:
            q += " AND kind=?"; args.append(kind)
        return self.conn.execute(q + " ORDER BY path", args).fetchall()

    # ---- approvals -------------------------------------------------------
    def set_approval(self, key: str, status: str, reason: str | None = None,
                     edited_captions: dict | None = None, final_sha256: str | None = None) -> None:
        if status not in ("approved", "rejected"):
            raise ValueError("approval status must be 'approved' or 'rejected'")
        self.conn.execute(
            "INSERT INTO approvals (video_key, status, reason, edited_captions, final_sha256, decided_at) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(video_key) DO UPDATE SET status=excluded.status, "
            "reason=excluded.reason, edited_captions=excluded.edited_captions, "
            "final_sha256=excluded.final_sha256, decided_at=excluded.decided_at",
            (key, status, reason, json.dumps(edited_captions) if edited_captions else None,
             final_sha256, time.time()))
        self.conn.commit()

    def get_approval(self, key: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM approvals WHERE video_key=?", (key,)).fetchone()

    def is_approved(self, key: str) -> bool:
        r = self.get_approval(key)
        return bool(r and r["status"] == "approved")

    # ---- posts -----------------------------------------------------------
    def record_post(self, key: str, platform: str, status: str, post_ref: str | None = None,
                    detail: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO posts (video_key, platform, status, post_ref, detail, created_at) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(video_key, platform) DO UPDATE SET status=excluded.status, post_ref=excluded.post_ref, "
            "detail=excluded.detail, created_at=excluded.created_at",
            (key, platform, status, post_ref, detail, time.time()))
        self.conn.commit()

    def get_post(self, key: str, platform: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM posts WHERE video_key=? AND platform=?", (key, platform)).fetchone()

    def has_successful_post(self, key: str, platform: str) -> bool:
        r = self.get_post(key, platform)
        return bool(r and r["status"] in ("posted", "packet"))
