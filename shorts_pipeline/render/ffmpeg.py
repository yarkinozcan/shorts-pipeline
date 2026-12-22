"""Safe subprocess wrapper for ffmpeg/ffprobe/yt-dlp: list args only, never a shell, exit codes checked."""
from __future__ import annotations

import functools
import json
import re
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

log = logging.getLogger("shorts_pipeline.ffmpeg")

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


class CommandError(RuntimeError):
    def __init__(self, cmd: Sequence[str], returncode: int, stderr_tail: str):
        self.cmd, self.returncode, self.stderr_tail = list(cmd), returncode, stderr_tail
        super().__init__(f"command failed (exit {returncode}): {' '.join(map(str, cmd[:6]))} ...\n{stderr_tail}")


def run_cmd(cmd: Sequence[str | Path], *, cwd: str | Path | None = None, timeout: float | None = 900,
            check: bool = True, capture_stdout: bool = True, tail_chars: int = 2000) -> subprocess.CompletedProcess:
    """Run a command given as an argument list (no shell). Raises CommandError with a stderr tail."""
    if isinstance(cmd, (str, bytes)):
        raise TypeError("cmd must be a list of arguments, not a string (no shell is ever involved)")
    args = [str(c) for c in cmd]
    log.debug("run: %s", args)
    try:
        proc = subprocess.run(args, cwd=cwd, timeout=timeout, check=False, shell=False,
                              stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
                              stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise CommandError(args, 127, f"executable not found: {args[0]} ({e})") from e
    except subprocess.TimeoutExpired as e:
        tail = (e.stderr or b"")[-tail_chars:].decode("utf-8", "replace") if e.stderr else ""
        raise CommandError(args, -9, f"timeout after {timeout}s\n{tail}") from e
    if check and proc.returncode != 0:
        raise CommandError(args, proc.returncode, proc.stderr[-tail_chars:].decode("utf-8", "replace"))
    return proc


@functools.lru_cache(maxsize=1)
def ffmpeg_major() -> int | None:
    """Major version of the ffmpeg in use (None if it cannot be parsed, e.g. some git builds)."""
    try:
        out = run_cmd([FFMPEG, "-hide_banner", "-version"], timeout=30).stdout.decode("utf-8", "replace")
    except CommandError:
        return None
    m = re.search(r"ffmpeg version n?(\d+)\.", out)
    return int(m.group(1)) if m else None


def filter_complex_file(script: str | Path) -> list[str]:
    """Args that read a filter graph from a file. ffmpeg >= 7 uses ``-/filter_complex``; ffmpeg 8+ removed
    ``-filter_complex_script``, which older versions need."""
    major = ffmpeg_major()
    if major is not None and major < 7:
        return ["-filter_complex_script", str(script)]
    return ["-/filter_complex", str(script)]


def ffmpeg(args: Sequence[str | Path], **kw) -> subprocess.CompletedProcess:
    return run_cmd([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args], **kw)


def ffmpeg_raw(args: Sequence[str | Path], **kw) -> subprocess.CompletedProcess:
    """ffmpeg with default (info) loglevel so filters like loudnorm can print their JSON to stderr."""
    return run_cmd([FFMPEG, "-hide_banner", "-nostdin", "-y", *args], **kw)


def ffprobe_json(path: str | Path) -> dict:
    proc = run_cmd([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    return json.loads(proc.stdout.decode("utf-8"))


def duration(path: str | Path) -> float:
    info = ffprobe_json(path)
    d = info.get("format", {}).get("duration")
    if d is None:
        raise CommandError([FFPROBE, str(path)], 0, "no duration reported")
    return float(d)


def stream_summary(path: str | Path) -> dict:
    """Compact summary of the first video/audio streams for logging and tests."""
    info = ffprobe_json(path)
    out: dict = {"duration": float(info.get("format", {}).get("duration", 0))}
    for s in info.get("streams", []):
        if s["codec_type"] == "video" and "video" not in out:
            num, den = s.get("r_frame_rate", "0/1").split("/")
            out["video"] = {"codec": s["codec_name"], "width": s["width"], "height": s["height"],
                            "pix_fmt": s.get("pix_fmt"), "fps": float(num) / float(den or 1),
                            "sar": s.get("sample_aspect_ratio")}
        elif s["codec_type"] == "audio" and "audio" not in out:
            out["audio"] = {"codec": s["codec_name"], "sample_rate": int(s["sample_rate"]),
                            "channels": s["channels"]}
    return out
