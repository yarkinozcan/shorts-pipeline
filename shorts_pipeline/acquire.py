"""Acquire footage. Rule 1: refuse any video whose channel is not allowlisted in sources.yaml.

Order: local/creator file mapped in sources.yaml (``local_files``) -> yt-dlp section download.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

from .render import ffmpeg as ff
from .sources import SourceRegistry

log = logging.getLogger("shorts_pipeline.acquire")


class AcquireError(RuntimeError):
    pass


def _clip_window(start: float, end: float) -> tuple[float, float]:
    if start < 0 or end <= start:
        raise AcquireError(f"invalid window {start}-{end}")
    return start, end


def acquire_slice(sources: SourceRegistry, channel_id: str, video_id: str, window: tuple[float, float],
                  out_path: Path, profile_fps: int = 30) -> Path:
    """Produce ``out_path`` (mp4, h264/aac) containing only ``window`` of the source video.

    Raises SourceNotAllowed if the channel is not allowlisted (checked first, before any file/network access).
    """
    sources.require(channel_id)  # rule 1
    start, end = _clip_window(*window)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    local = sources.local_path(channel_id, video_id)
    if local is not None:
        if not local.is_file():
            raise AcquireError(f"sources.yaml maps {video_id} to {local} but the file does not exist")
        log.info("using local file %s [%.1f-%.1f]", local, start, end)
        total = ff.duration(local)
        end = min(end, total)
        if end - start < 1:
            raise AcquireError(f"window {window} lies outside local file of {total:.1f}s")
        ff.ffmpeg(["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", local,
                   "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", out_path])
        return out_path
    return _download_section(channel_id, video_id, (start, end), out_path)


def _download_section(channel_id: str, video_id: str, window: tuple[float, float], out_path: Path) -> Path:
    """yt-dlp --download-sections. UNTESTED against live YouTube in the build sandbox."""
    if importlib.util.find_spec("yt_dlp") is None:
        raise AcquireError("yt-dlp is not installed (pip install 'shorts-pipeline[ml]') and no local file is mapped")
    if not video_id.replace("-", "").replace("_", "").isalnum():
        raise AcquireError(f"suspicious video id {video_id!r}")
    start, end = window
    tmpl = out_path.with_suffix("")  # yt-dlp adds the extension
    ff.run_cmd([sys.executable, "-m", "yt_dlp", "--no-playlist",
                "--download-sections", f"*{start:.2f}-{end:.2f}", "--force-keyframes-at-cuts",
                "-f", "bv*[height<=1080]+ba/b[height<=1080]", "--merge-output-format", "mp4",
                "-o", f"{tmpl}.%(ext)s", f"https://www.youtube.com/watch?v={video_id}"],
               timeout=1800, capture_stdout=True)
    produced = Path(f"{tmpl}.mp4")
    if not produced.is_file():
        raise AcquireError("yt-dlp finished but produced no mp4")
    if produced != out_path:
        produced.replace(out_path)
    return out_path
