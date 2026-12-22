"""Audio: silence trim (TTS), loudness measure, static per-segment gain, two-pass loudnorm master.

Everything is 48 kHz stereo WAV internally; the final mux encodes AAC.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from . import ffmpeg as ff

SR = 48000


def decode_mono_f32(path: Path, rate: int = 16000, start: float | None = None, dur: float | None = None) -> np.ndarray:
    args: list = []
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    if dur is not None:
        args += ["-t", f"{dur:.3f}"]
    args += ["-i", path, "-ac", "1", "-ar", rate, "-f", "f32le", "-"]
    proc = ff.ffmpeg(args)
    return np.frombuffer(proc.stdout, dtype="<f4")


def find_voiced_span(path: Path, threshold_db: float = -45.0, pad: float = 0.04) -> tuple[float, float]:
    """(lead, end) seconds of the non-silent region (windowed RMS above threshold). Whole file if all silent."""
    rate = 16000
    x = decode_mono_f32(path, rate)
    if x.size == 0:
        return 0.0, 0.0
    win = int(0.01 * rate)
    n = x.size // win
    if n == 0:
        return 0.0, x.size / rate
    rms = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    idx = np.nonzero(db > threshold_db)[0]
    total = x.size / rate
    if idx.size == 0:
        return 0.0, total
    lead = max(0.0, idx[0] * 0.01 - pad)
    end = min(total, (idx[-1] + 1) * 0.01 + pad)
    return lead, end


def rms_db(path: Path) -> float:
    x = decode_mono_f32(path, 48000)
    if x.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return 20 * math.log10(max(r, 1e-10))


_JSON_BLOCK = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def loudnorm_measure(path: Path, i: float = -16, tp: float = -1.5, lra: float = 11) -> dict:
    proc = ff.ffmpeg_raw(["-i", path, "-af", f"loudnorm=I={i}:TP={tp}:LRA={lra}:print_format=json", "-f", "null", "-"])
    m = _JSON_BLOCK.findall(proc.stderr.decode("utf-8", "replace"))
    if not m:
        raise ff.CommandError(["loudnorm"], 0, "could not parse loudnorm output")
    return json.loads(m[-1])


def measure_lufs(path: Path, short_threshold_s: float = 3.0) -> float:
    """Integrated loudness in LUFS; for segments shorter than short_threshold_s use RMS dBFS (the gated
    integrated measurement is unreliable under ~3 s)."""
    d = ff.duration(path)
    if d < short_threshold_s:
        return rms_db(path)
    v = loudnorm_measure(path)["input_i"]
    try:
        f = float(v)
    except (TypeError, ValueError):
        return -70.0
    return -70.0 if math.isinf(f) else f


def gain_db(measured: float, target: float, max_gain: float = 18.0) -> float:
    """Static gain toward target, clamped (silence must not be boosted into noise)."""
    if measured <= -69.0:
        return 0.0
    return max(-max_gain, min(max_gain, target - measured))


def make_segment_audio(src: Path, out: Path, *, start: float, length: float, target_lufs: float = -16.0,
                       short_threshold_s: float = 3.0, rate: int = SR) -> float:
    """Cut [start, start+length) from src, pad/trim to exactly ``length``, apply static gain to target.

    Returns the applied gain (dB). Output is 48 kHz stereo 16-bit WAV of exactly ``length`` seconds.
    """
    tmp = out.with_suffix(".raw.wav")
    base = ["-ss", f"{start:.4f}", "-t", f"{length:.4f}", "-i", src, "-vn", "-ac", "2", "-ar", rate]
    pad = f"apad=whole_dur={length:.4f},atrim=0:{length:.4f},asetpts=PTS-STARTPTS"
    ff.ffmpeg([*base, "-af", pad, "-c:a", "pcm_s16le", tmp])
    g = gain_db(measure_lufs(tmp, short_threshold_s), target_lufs)
    ff.ffmpeg(["-i", tmp, "-af", f"volume={g:.3f}dB,alimiter=limit=0.95:level=disabled,"
               f"apad=whole_dur={length:.4f},atrim=0:{length:.4f}", "-ar", rate, "-ac", 2, "-c:a", "pcm_s16le", out])
    tmp.unlink(missing_ok=True)
    return g


def concat_wavs(paths: list[Path], out: Path) -> Path:
    if not paths:
        raise ValueError("no audio segments to concatenate")
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) * 2)}'\n"
                           for p in paths), encoding="utf-8")
    ff.ffmpeg(["-f", "concat", "-safe", "0", "-i", lst, "-c:a", "pcm_s16le", out])
    lst.unlink(missing_ok=True)
    return out


def master_loudnorm(src: Path, out: Path, i: float = -14.0, tp: float = -1.5, lra: float = 11.0,
                    rate: int = SR) -> dict:
    """Two-pass loudnorm to ``i`` LUFS, true peak ``tp``. Returns the first-pass measurement."""
    m = loudnorm_measure(src, i, tp, lra)
    try:
        float(m["input_i"])
        float(m["input_thresh"])
        silent = math.isinf(float(m["input_i"]))
    except (KeyError, ValueError):
        silent = True
    if silent:
        ff.ffmpeg(["-i", src, "-ar", rate, "-ac", 2, "-c:a", "pcm_s16le", out])
        return m
    af = (f"loudnorm=I={i}:TP={tp}:LRA={lra}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
          f"linear=true:print_format=summary,aresample={rate}")
    ff.ffmpeg(["-i", src, "-af", af, "-ar", rate, "-ac", 2, "-c:a", "pcm_s16le", out])
    return m
