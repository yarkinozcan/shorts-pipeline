"""Video: face tracking -> crop path, blurred-background fallback, Ken Burns stills, concat, caption burn + mux."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import FaceCfg, Profile
from . import ffmpeg as ff

log = logging.getLogger("shorts_pipeline.video")

Box = tuple[int, int, int, int]  # x, y, w, h in pixels


class FaceTracker(Protocol):
    def detect(self, frame: np.ndarray) -> list[Box]: ...


# ----------------------------- trackers -----------------------------------
class HaarFaceTracker:
    """OpenCV Haar cascade fallback. If the cascade file is not shipped with this OpenCV build, it finds nothing
    (and the caller falls back to the blurred-background layout)."""

    def __init__(self, cascade_path: str | None = None):
        import cv2

        self.clf = None
        data = getattr(cv2, "data", None)
        if not hasattr(cv2, "CascadeClassifier") or (cascade_path is None and data is None):
            # OpenCV 5 builds dropped Haar cascades from the main package.
            log.warning("this OpenCV build has no Haar face detector (pip install \"opencv-python-headless<5\" "
                        "or install mediapipe); face tracking disabled, using the blurred-background layout")
            return
        path = cascade_path or (data.haarcascades + "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(path)
        if clf.empty():
            log.warning("Haar cascade %s not available; face tracking disabled", path)
        else:
            self.clf = clf

    def detect(self, frame: np.ndarray) -> list[Box]:
        if self.clf is None:
            return []
        import cv2

        h, w = frame.shape[:2]
        scale = min(1.0, 960 / w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        faces = self.clf.detectMultiScale(gray, 1.1, 5, minSize=(max(24, gray.shape[0] // 20),) * 2)
        return [tuple(int(v / scale) for v in f) for f in faces]


class MediaPipeFaceTracker:
    """MediaPipe face detection (lazy import). UNTESTED here (mediapipe is not installed in the build sandbox).
    Falls back to Haar if the legacy ``mp.solutions`` API is unavailable in the installed version."""

    def __init__(self, min_conf: float = 0.5):
        try:
            import mediapipe as mp  # lazy
            self._det = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=min_conf)
        except Exception as e:  # ImportError or AttributeError on newer mediapipe
            log.warning("MediaPipe unavailable (%s); using Haar fallback", e)
            self._det = None
            self._haar = HaarFaceTracker()

    def detect(self, frame: np.ndarray) -> list[Box]:
        if self._det is None:
            return self._haar.detect(frame)
        import cv2

        h, w = frame.shape[:2]
        res = self._det.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        out: list[Box] = []
        for d in res.detections or []:
            b = d.location_data.relative_bounding_box
            out.append((int(b.xmin * w), int(b.ymin * h), int(b.width * w), int(b.height * h)))
        return out


YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_FILE = "face_detection_yunet_2023mar.onnx"


def ensure_yunet(model_dir: Path) -> Path:
    """Download OpenCV's YuNet face detector (~230 KB, MIT licence) once into ``model_dir``."""
    path = Path(model_dir) / YUNET_FILE
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading YuNet face detector to %s", path)
    r = requests.get(YUNET_URL, timeout=60)
    r.raise_for_status()
    if len(r.content) < 100_000:
        raise RuntimeError(f"YuNet download looks wrong ({len(r.content)} bytes)")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(path)
    return path


class YuNetFaceTracker:
    """OpenCV YuNet (cv2.FaceDetectorYN): accurate, fast, finds small and side-on faces that Haar misses."""

    def __init__(self, model_dir: Path, score_threshold: float = 0.7, max_width: int = 960):
        import cv2

        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("this OpenCV build has no FaceDetectorYN (needs OpenCV >= 4.8)")
        self.det = cv2.FaceDetectorYN.create(str(ensure_yunet(model_dir)), "", (320, 320), score_threshold, 0.3, 5000)
        self.max_width = max_width

    def detect(self, frame: np.ndarray) -> list[Box]:
        import cv2

        h, w = frame.shape[:2]
        scale = min(1.0, self.max_width / w)
        img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        out: list[Box] = []
        for f in faces if faces is not None else []:
            x, y, bw, bh = (float(v) / scale for v in f[:4])
            out.append((int(x), int(y), int(bw), int(bh)))
        return out


def make_face_tracker(cfg: FaceCfg) -> FaceTracker:
    """Preferred backend first, then the others: yunet -> mediapipe -> haar."""
    order = {"yunet": ["yunet", "mediapipe", "haar"], "mediapipe": ["mediapipe", "haar"], "haar": ["haar"]}[cfg.backend]
    for name in order:
        try:
            if name == "yunet":
                return YuNetFaceTracker(cfg.model_dir)
            if name == "mediapipe":
                t = MediaPipeFaceTracker()
                if t._det is not None:
                    return t
                continue
            return HaarFaceTracker()
        except Exception as e:  # missing package/model/network: try the next backend
            log.warning("face detector %s unavailable (%s); trying the next one", name, e)
    return HaarFaceTracker()


# ----------------------------- crop path ----------------------------------
@dataclass
class FaceSample:
    t: float  # seconds from clip start
    box: Box | None


@dataclass
class CropPath:
    crop_w: int
    crop_h: int
    # (t, x_left, shot_index): linear interpolation inside a shot, jump at shot boundaries
    keys: list[tuple[float, float, int]]
    # top edge per key (same length as keys) when the window is shorter than the frame (zoomed on a face)
    y_keys: list[float] | None = None


def largest_box(boxes: list[Box]) -> Box | None:
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None


def detect_scene_cuts(thumbs: list[np.ndarray], times: list[float], threshold: float) -> list[float]:
    """Cut time = time of the first sample of a new shot, when mean |diff| (0..1) between consecutive
    thumbnails exceeds ``threshold``."""
    cuts = []
    for i in range(1, len(thumbs)):
        d = float(np.mean(np.abs(thumbs[i].astype(np.float32) - thumbs[i - 1].astype(np.float32)))) / 255.0
        if d > threshold:
            cuts.append(times[i])
    return cuts


def compute_crop_path(samples: list[FaceSample], cuts: list[float], src_w: int, src_h: int, alpha: float,
                      min_face_ratio: float = 0.5, aspect: float = 9 / 16) -> CropPath | None:
    """EMA-smoothed horizontal crop centre following the largest face; smoothing resets at scene cuts.

    Returns None (=> use the blurred-background fallback) if faces are missing in more than
    ``1 - min_face_ratio`` of the samples, or if the source is not wider than the target aspect.
    """
    crop_h = src_h - (src_h % 2)
    crop_w = int(round(crop_h * aspect / 2) * 2)
    if not samples or crop_w >= src_w:
        return None
    found = sum(1 for s in samples if s.box)
    if found / len(samples) < min_face_ratio:
        return None
    # assign shots
    shot, shots = 0, []
    cut_iter = sorted(cuts)
    ci = 0
    for s in samples:
        while ci < len(cut_iter) and s.t >= cut_iter[ci]:
            if shots:  # a cut at the very first sample does not start a new shot
                shot += 1
            ci += 1
        shots.append(shot)
    centres: list[float | None] = []
    for s in samples:
        centres.append(None if not s.box else s.box[0] + s.box[2] / 2)
    smoothed: list[float] = [src_w / 2] * len(samples)
    i = 0
    while i < len(samples):
        j = i
        while j < len(samples) and shots[j] == shots[i]:
            j += 1
        seg = centres[i:j]
        first = next((c for c in seg if c is not None), None)
        state = first if first is not None else src_w / 2  # leading gaps are back-filled with the first detection
        for k, c in enumerate(seg):
            if c is not None:
                state = alpha * c + (1 - alpha) * state
            smoothed[i + k] = state
        i = j
    half = crop_w / 2
    keys = [(s.t, float(min(max(c - half, 0), src_w - crop_w)), sh) for s, c, sh in zip(samples, smoothed, shots)]
    return CropPath(crop_w, crop_h, keys)


def crop_x_at(path: CropPath, t: float) -> float:
    k = path.keys
    if t < k[0][0]:
        return k[0][1]
    for (t0, x0, s0), (t1, x1, s1) in zip(k, k[1:]):
        if t0 <= t < t1:
            if s0 != s1:
                return x0
            return x0 + (x1 - x0) * (t - t0) / (t1 - t0)
    return k[-1][1]


def crop_x_expression(path: CropPath) -> str:
    """ffmpeg crop ``x`` expression (function of ``t``) equivalent to :func:`crop_x_at`, as a sum of
    mutually-exclusive indicator terms (no nested ifs, quoting-safe)."""
    k = path.keys
    f = lambda v: f"{v:.3f}"  # noqa: E731
    terms = [f"lt(t,{f(k[0][0])})*{f(k[0][1])}"]
    for (t0, x0, s0), (t1, x1, s1) in zip(k, k[1:]):
        if t1 <= t0:
            continue
        if s0 != s1 or abs(x1 - x0) < 0.01:
            terms.append(f"gte(t,{f(t0)})*lt(t,{f(t1)})*{f(x0)}")
        else:
            terms.append(f"gte(t,{f(t0)})*lt(t,{f(t1)})*({f(x0)}+({f(x1 - x0)})*(t-{f(t0)})/{f(t1 - t0)})")
    terms.append(f"gte(t,{f(k[-1][0])})*{f(k[-1][1])}")
    # ffmpeg evaluates the expression once while configuring the filter, with t = NAN. The interpolation terms
    # then give 0*NAN = NAN, which ffmpeg 8+ rejects ("Failed to configure input pad on Parsed_crop").
    return f"if(isnan(t),{f(k[0][1])},{'+'.join(terms)})"


def crop_segments(path: CropPath, length: float, min_len: float = 0.8, tol: float | None = None,
                  max_segments: int = 40) -> list[tuple[float, float, int, int]]:
    """Piecewise-constant camera: [(start, end, x)] covering [0, length]. A new segment starts at a hard cut
    (new shot) or when the frame moves more than ``tol`` px; runs shorter than ``min_len`` merge into the one
    before. Rendered with plain numeric crops, which behave the same in every ffmpeg version (expressions in
    ``t`` broke on ffmpeg 8+)."""
    tol = max(6.0, 0.06 * path.crop_w) if tol is None else tol  # small head moves do not reframe
    ys = path.y_keys if path.y_keys and len(path.y_keys) == len(path.keys) else [0.0] * len(path.keys)
    ytol = max(6.0, 0.06 * path.crop_h)
    runs: list[list] = []  # [start, x, shot, y]
    for (t, x, shot), y in zip(path.keys, ys):
        xi, yi = int(round(x / 2) * 2), int(round(y / 2) * 2)
        if not runs:
            runs.append([0.0, xi, shot, yi])
        elif shot != runs[-1][2] or abs(xi - runs[-1][1]) > tol or abs(yi - runs[-1][3]) > ytol:
            runs.append([t, xi, shot, yi])
    out: list[list] = []
    for i, (s, x, shot, y) in enumerate(runs):
        e = runs[i + 1][0] if i + 1 < len(runs) else length
        if e <= s:
            continue
        if out and (e - s < min_len or len(out) >= max_segments):
            out[-1][1] = e  # too short (or too many cuts): keep the previous framing a bit longer
            continue
        out.append([s, e, x, y])
    if not out:
        x0 = int(round(path.keys[0][1] / 2) * 2) if path.keys else 0
        return [(0.0, length, x0, int(round(ys[0] / 2) * 2) if ys else 0)]
    out[-1][1] = length
    return [(round(s, 4), round(e, 4), x, y) for s, e, x, y in out]


# ----------------------------- active speaker ------------------------------
@dataclass
class FrameFaces:
    t: float
    faces: list[tuple[int, Box, float]]  # (track id, box, mouth motion) for every face found in this sample
    voiced: bool = True                  # is there sound at this moment?


def _roi(gray: np.ndarray, box: Box, top: float, bottom: float) -> np.ndarray | None:
    import cv2

    x, y, w, h = box
    H, W = gray.shape[:2]
    y0, y1 = max(0, int(y + top * h)), min(H, int(y + bottom * h))
    x0, x1 = max(0, int(x + 0.2 * w)), min(W, int(x + 0.8 * w))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    return cv2.resize(gray[y0:y1, x0:x1], (24, 12), interpolation=cv2.INTER_AREA).astype(np.float32)


class _FaceTracks:
    """Links detections across samples (nearest centre) and measures mouth movement minus head movement."""

    def __init__(self) -> None:
        self.tracks: dict[int, dict] = {}
        self.next_id = 0

    def reset(self) -> None:
        self.tracks = {}

    def update(self, t: float, gray: np.ndarray, boxes: list[Box]) -> list[tuple[int, Box, float]]:
        out, used = [], set()
        for box in sorted(boxes, key=lambda b: -b[2] * b[3]):
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            best, best_d = None, None
            for tid, tr in self.tracks.items():
                if tid in used or t - tr["t"] > 1.0:
                    continue
                bx, by, bw, bh = tr["box"]
                d = ((bx + bw / 2 - cx) ** 2 + (by + bh / 2 - cy) ** 2) ** 0.5
                if d < 0.6 * max(bw, box[2]) and (best_d is None or d < best_d):
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"t": t, "box": box, "mouth": None, "upper": None}
            used.add(best)
            tr = self.tracks[best]
            mouth, upper = _roi(gray, box, 0.62, 1.0), _roi(gray, box, 0.15, 0.5)
            motion = 0.0
            if mouth is not None and tr["mouth"] is not None and t - tr["t"] <= 0.35:
                m = float(np.mean(np.abs(mouth - tr["mouth"])))
                u = float(np.mean(np.abs(upper - tr["upper"]))) if upper is not None and tr["upper"] is not None else 0.0
                motion = max(0.0, m - 0.7 * u)  # lips moving, not the whole head
            tr.update(t=t, box=box, mouth=mouth, upper=upper)
            out.append((best, box, motion))
        return out


def _voiced_flags(src: Path, start: float, times: list[float], length: float, threshold_db: float = -42.0) -> list[bool]:
    """True where the clip has sound (speech) around each sample time. On any error: all True."""
    try:
        from . import audio as au

        sr = 16000
        x = au.decode_mono_f32(src, sr, start, length)
        out = []
        for t in times:
            a, b = int(max(0.0, t - 0.15) * sr), int(min(length, t + 0.15) * sr)
            seg = x[a:b]
            rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
            out.append(20 * np.log10(max(rms, 1e-9)) > threshold_db)
        return out
    except Exception as e:  # noqa: BLE001 - audio is only a hint here
        log.warning("speech detection skipped (%s)", e)
        return [True] * len(times)


def compute_speaker_crop_path(frames: list[FrameFaces], cuts: list[float], src_w: int, src_h: int, cfg: FaceCfg,
                              aspect: float = 9 / 16, face_fill: float | None = None) -> CropPath | None:
    """Frame whoever is talking. Speaking score = mouth movement while there is sound, averaged over
    ``speech_window_s`` (centred: the whole clip is known, so cuts land when the person starts talking).
    Cuts are hard (no pans between people), happen only when the other person clearly leads for
    ``switch_confirm_s`` and the current shot has lasted ``min_hold_s``. Inside a shot the frame follows the
    speaker's head with a dead zone, so small movements do not wobble the picture."""
    crop_h = src_h - (src_h % 2)
    if face_fill:  # zoom in: the window is ``face_fill`` face-heights tall (OpenShorts-style close framing)
        heights = [b[3] for f in frames for _, b, _ in f.faces]
        if heights:
            crop_h = int(min(src_h, max(0.35 * src_h, float(np.median(heights)) * face_fill)) // 2 * 2)
    crop_w = int(round(crop_h * aspect / 2) * 2)
    if crop_w > src_w:
        crop_w = src_w - src_w % 2
        crop_h = int(round(crop_w / aspect / 2) * 2)
    if not frames or crop_w >= src_w:
        return None
    if sum(1 for f in frames if f.faces) / len(frames) < cfg.min_face_ratio:
        return None
    n = len(frames)
    dt = (frames[-1].t - frames[0].t) / max(1, n - 1) if n > 1 else 0.1
    half_w = max(1, int(round(cfg.speech_window_s / max(dt, 1e-3) / 2)))
    track_ids = {tid for f in frames for tid, _, _ in f.faces}
    raw = {tid: np.full(n, np.nan, np.float32) for tid in track_ids}
    for i, f in enumerate(frames):
        for tid, _, m in f.faces:
            if f.voiced:
                raw[tid][i] = m
    # Rolling MEDIAN of mouth movement while there is sound: a talker moves their lips most of the time, while a
    # listener's short bursts (drinking, laughing, a hand passing the face) do not move the median.
    score = {}
    for tid in track_ids:
        r = raw[tid]
        s = np.zeros(n, np.float32)
        for i in range(n):
            w = r[max(0, i - half_w):i + half_w + 1]
            w = w[~np.isnan(w)]
            if len(w) >= max(3, half_w // 2):
                s[i] = float(np.median(w))
        score[tid] = s
    # Faces whose lips never move with the sound are photos (e.g. in an on-screen graphic): never "the speaker"
    # while real people are on screen.
    avg = {tid: float(np.nanmedian(raw[tid])) if np.any(~np.isnan(raw[tid])) else 0.0 for tid in track_ids}
    live = {tid for tid, v in avg.items() if v >= 0.35}
    if live and len(live) < len(track_ids):
        for tid in track_ids - live:
            score[tid] = np.full(n, -1.0, np.float32)
        frames = [FrameFaces(f.t, [x for x in f.faces if x[0] in live] or f.faces, f.voiced) for f in frames]
    cut_set = sorted(cuts)
    shot, ci = 0, 0
    cur: int | None = None
    hold_since = frames[0].t
    challenger, ch_since = None, 0.0
    x_cur: float | None = None
    last_box: dict[int, Box] = {}
    last_seen: dict[int, float] = {}
    keys: list[tuple[float, float, int]] = []
    y_keys: list[float] = []
    y_cur: float | None = None
    for i, f in enumerate(frames):
        new_shot = False
        while ci < len(cut_set) and f.t >= cut_set[ci]:
            if i > 0:
                new_shot = True
            ci += 1
        for tid, box, _ in f.faces:
            last_box[tid] = box
            last_seen[tid] = f.t
        present = [tid for tid, _, _ in f.faces]
        if new_shot:
            shot += 1
            cur, x_cur, y_cur, challenger = None, None, None, None
            hold_since = f.t
        if cur is not None and f.t - last_seen.get(cur, -1e9) > 1.0:
            cur = None  # speaker not seen for over a second: pick again
        if present:
            best = max(present, key=lambda tid: (score[tid][i], last_box[tid][2] * last_box[tid][3]))
            if cur is None:
                cur, hold_since, challenger = best, f.t, None
                if x_cur is not None:
                    shot += 1
                x_cur = y_cur = None
            elif best != cur and score[best][i] > cfg.switch_ratio * score[cur][i] + 0.05:
                if challenger != best:
                    challenger, ch_since = best, f.t
                elif f.t - ch_since >= cfg.switch_confirm_s and f.t - hold_since >= cfg.min_hold_s:
                    cur, hold_since, challenger, x_cur, y_cur = best, f.t, None, None, None
                    shot += 1  # hard cut to the new speaker
            else:
                challenger = None
        if cur is not None and cur in last_box:
            bx, by, bw, bh = last_box[cur]
            c = bx + bw / 2
            if x_cur is None or abs(c - x_cur) > cfg.deadzone_ratio * crop_w:
                x_cur = c if x_cur is None else x_cur + cfg.alpha * (c - x_cur)
            cy = by + bh / 2
            if y_cur is None or abs(cy - y_cur) > cfg.deadzone_ratio * crop_h:
                y_cur = cy if y_cur is None else y_cur + cfg.alpha * (cy - y_cur)
        centre = x_cur if x_cur is not None else src_w / 2
        keys.append((f.t, float(min(max(centre - crop_w / 2, 0), src_w - crop_w)), shot))
        ymid = y_cur if y_cur is not None else src_h / 2
        y_keys.append(float(min(max(ymid - 0.42 * crop_h, 0), src_h - crop_h)))  # face a little above centre
    return CropPath(crop_w, crop_h, keys, y_keys if crop_h < src_h - 1 else None)


@dataclass
class FaceScan:
    """Faces sampled over one clip part: per-sample tracked faces (+ mouth motion, voiced), scene cuts, size."""
    frames: list[FrameFaces]
    samples: list[FaceSample]
    cuts: list[float]
    w: int
    h: int


def scan_faces(src: Path, start: float, length: float, tracker: FaceTracker, cfg: FaceCfg) -> FaceScan | None:
    """Sample [start, start+length) at ``cfg.sample_fps``: faces, mouth motion, sound, scene cuts."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {src} for face analysis")
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = max(2, int(length * cfg.sample_fps))
        times = [i / cfg.sample_fps for i in range(n) if i / cfg.sample_fps < length]
        samples, thumbs, frames = [], [], []
        tracks = _FaceTracks()
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pos = start
        for t in times:
            # read forward instead of seeking every sample (seeking is slow and imprecise)
            target = start + t
            frame = None
            while pos <= target + 0.5 / fps:
                ok, frame_ = cap.read()
                if not ok:
                    frame = None
                    break
                frame, pos = frame_, pos + 1.0 / fps
            if frame is None:
                break
            boxes = tracker.detect(frame)
            if boxes:  # drop detections far smaller than the biggest face (usually hands, logos, false hits)
                big = max(b[2] for b in boxes)
                boxes = [b for b in boxes if b[2] >= 0.5 * big]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (64, 36))
            if thumbs and float(np.mean(np.abs(thumb.astype(np.float32) - thumbs[-1].astype(np.float32)))) / 255.0 \
                    > cfg.scene_cut_threshold:
                tracks.reset()  # new shot: faces are different people/positions
            frames.append(FrameFaces(t, tracks.update(t, gray, boxes)))
            samples.append(FaceSample(t, largest_box(boxes)))
            thumbs.append(thumb)
    finally:
        cap.release()
    if not samples:
        return None
    cuts = detect_scene_cuts(thumbs, [s.t for s in samples], cfg.scene_cut_threshold)
    voiced = _voiced_flags(src, start, [f.t for f in frames], length)
    for f, v in zip(frames, voiced):
        f.voiced = v
    return FaceScan(frames, samples, cuts, w, h)


def only_people(scan: FaceScan) -> list[FrameFaces]:
    """Frames keeping only faces at seats that behave like real people (see find_people); photos and animated
    graphics are dropped. Unchanged when no seat qualifies."""
    people, _ = find_people(scan)
    if not people:
        return scan.frames
    near = 0.06 * scan.w

    def keep(box) -> bool:
        cx = box[0] + box[2] / 2
        return any(abs(cx - p.cx) <= max(near, box[2]) for p in people)
    return [FrameFaces(f.t, [x for x in f.faces if keep(x[1])], f.voiced) for f in scan.frames]


def crop_from_scan(scan: FaceScan, cfg: FaceCfg, alpha: float | None = None, aspect: float = 9 / 16,
                   face_fill: float | None = None) -> CropPath | None:
    if cfg.mode == "speaker":
        return compute_speaker_crop_path(only_people(scan), scan.cuts, scan.w, scan.h, cfg, aspect, face_fill)
    return compute_crop_path(scan.samples, scan.cuts, scan.w, scan.h, alpha if alpha is not None else cfg.alpha,
                             cfg.min_face_ratio, aspect)


def analyze_clip_faces(src: Path, start: float, length: float, tracker: FaceTracker, cfg: FaceCfg,
                       alpha: float | None = None, aspect: float = 9 / 16,
                       face_fill: float | None = None) -> CropPath | None:
    """Sample the clip at ``cfg.sample_fps``, detect faces + scene cuts, return a CropPath or None."""
    scan = scan_faces(src, start, length, tracker, cfg)
    return crop_from_scan(scan, cfg, alpha, aspect, face_fill) if scan else None


@dataclass
class Person:
    """A seat on screen: where a face keeps appearing, how often, and how much its lips move with sound."""
    cx: float
    cy: float
    face_h: float
    presence: float      # share of samples with this face
    motion: float        # median mouth movement while there is sound
    talk_share: float    # share of voiced samples where this person moves their lips most


def find_people(scan: FaceScan, bucket: float = 0.08) -> tuple[list[Person], list[Person]]:
    """Group faces by position across the part. Returns (people who move: real people, faces that never move:
    photos in an on-screen graphic). Both sorted by presence."""
    n = max(1, len(scan.frames))
    cells: dict[int, list[tuple[int, tuple[int, int, int, int], float, bool]]] = {}
    for i, f in enumerate(scan.frames):
        for _, box, m in f.faces:
            cells.setdefault(int((box[0] + box[2] / 2) / scan.w / bucket), []).append((i, box, m, f.voiced))
    groups: list[list] = []
    for k in sorted(cells):  # merge neighbouring cells: one seat can straddle two
        if groups and k - groups[-1][0] <= 1:
            groups[-1][0] = k
            groups[-1][1].extend(cells[k])
        else:
            groups.append([k, list(cells[k])])
    seats = []
    for _, items in groups:
        idx = {i for i, _, _, _ in items}
        voiced_m = [m for _, _, m, v in items if v]
        seats.append({"items": items, "presence": len(idx) / n,
                      "motion": float(np.median(voiced_m)) if voiced_m else 0.0,
                      "cx": float(np.median([b[0] + b[2] / 2 for _, b, _, _ in items])),
                      "cy": float(np.median([b[1] + b[3] / 2 for _, b, _, _ in items])),
                      "fh": float(np.median([b[3] for _, b, _, _ in items]))})
    real = [s for s in seats if s["presence"] >= 0.3 and s["motion"] >= 0.8]
    still = [s for s in seats if s["presence"] >= 0.3 and s["motion"] < 0.35]
    wins = {id(s): 0 for s in real}
    voiced_total = 0
    for i, f in enumerate(scan.frames):
        if not f.voiced:
            continue
        best, best_m = None, 0.0
        for s in real:
            ms = [m for j, _, m, _ in s["items"] if j == i]
            if ms and max(ms) > best_m:
                best, best_m = s, max(ms)
        if best is not None:
            wins[id(best)] += 1
            voiced_total += 1

    def person(s, share):
        return Person(s["cx"], s["cy"], s["fh"], s["presence"], s["motion"], share)
    people = [person(s, wins[id(s)] / max(1, voiced_total)) for s in real]
    return (sorted(people, key=lambda p: -p.presence), sorted((person(s, 0.0) for s in still), key=lambda p: -p.presence))


def decide_layout(scan: FaceScan | None) -> str:
    """Pick a layout from what is on screen:
    - ``stack`` when faces that never move are on screen (photos in a graphic: the question's options),
    - ``split`` when two people both talk a fair share (a back-and-forth),
    - ``speaker`` otherwise (one person talking)."""
    if scan is None:
        return "speaker"
    people, still = find_people(scan)
    if still:
        return "stack"
    talkers = sorted(people, key=lambda p: -p.talk_share)
    if len(talkers) >= 2 and talkers[1].talk_share >= 0.25:
        return "split"
    return "speaker"


Box4 = tuple[int, int, int, int]


def split_crops(scan: FaceScan, profile: Profile, face_fill: float = 2.8) -> tuple[Box4, Box4] | None:
    """`split` layout: (top window, bottom window) as (x, y, w, h) in source pixels. Bottom = whoever talks
    most in this part (the speaker), top = the other person (usually the host). None if there are not two."""
    people, _ = find_people(scan)
    if len(people) < 2:
        return None
    a, b = sorted(people[:2], key=lambda p: -p.talk_share)
    half = profile.height // 2
    aspect = profile.width / half

    def window(p: Person) -> Box4:
        ch = min(float(scan.h), max(0.3 * scan.h, p.face_h * face_fill))
        cw = ch * aspect
        if cw > scan.w:
            cw, ch = float(scan.w), scan.w / aspect
        cw_i, ch_i = int(cw) // 2 * 2, int(ch) // 2 * 2
        x = int(min(max(p.cx - cw_i / 2, 0), scan.w - cw_i)) // 2 * 2
        y = int(min(max(p.cy - 0.42 * ch_i, 0), scan.h - ch_i)) // 2 * 2
        return x, y, cw_i, ch_i
    return window(b), window(a)


# ----------------------------- segment rendering ---------------------------
def _enc(profile: Profile) -> list[str]:
    return ["-an", "-c:v", "libx264", "-preset", profile.preset, "-crf", str(profile.crf), "-pix_fmt", "yuv420p",
            "-r", str(profile.fps), "-fps_mode", "cfr", "-g", str(profile.fps * 2), "-movflags", "+faststart"]


def _common_tail(p: Profile) -> str:
    return f"scale={p.width}:{p.height}:flags=lanczos,setsar=1,fps={p.fps},format=yuv420p"


LAYOUTS = ("speaker", "stack", "split", "wide")


def stack_heights(profile: Profile, src_w: int, src_h: int) -> tuple[int, int]:
    """`stack` layout: the whole wide frame on top (full width), the speaker below. Returns (top_h, bottom_h)."""
    top = int(round(profile.width * src_h / max(src_w, 1) / 2) * 2)
    top = min(top, profile.height // 2)
    return top, profile.height - top


def layout_aspect(layout: str, profile: Profile, src_w: int, src_h: int) -> float:
    """Width/height of the speaker crop window for a layout."""
    if layout == "stack":
        return profile.width / stack_heights(profile, src_w, src_h)[1]
    return profile.width / profile.height


def _crop_chain(inp: str, crop: CropPath, length: float, out_w: int, out_h: int, out: str) -> list[str]:
    """Filter-graph lines: piecewise-constant numeric crops of ``inp`` (hard cuts between speakers), scaled to
    out_w x out_h, as ``out``. Numeric crops behave the same in every ffmpeg version."""
    segs = crop_segments(crop, length)
    cw, ch = crop.crop_w, crop.crop_h
    tail = f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
    if len(segs) == 1:
        return [f"{inp}crop={cw}:{ch}:{segs[0][2]}:{segs[0][3]},{tail}{out}"]
    n = len(segs)
    lines = [f"{inp}split={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, (a, b, x, y) in enumerate(segs):
        end = "" if i == n - 1 else f":end={b:.4f}"
        lines.append(f"[s{i}]trim=start={a:.4f}{end},setpts=PTS-STARTPTS,crop={cw}:{ch}:{x}:{y}[c{i}]")
    lines.append("".join(f"[c{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0,{tail}{out}")
    return lines


def render_clip_segment(src: Path, start: float, length: float, out: Path, profile: Profile,
                        crop: CropPath | None, layout: str = "speaker",
                        split: "tuple[Box4, Box4] | None" = None) -> Path:
    """Footage segment, video only. Layouts:
    - ``speaker``: 9:16 crop that follows whoever talks (``crop``); blurred-background if ``crop`` is None.
    - ``wide``: the whole frame, fitted over a blurred copy of itself (shows on-screen graphics).
    - ``stack``: the whole frame on top, the speaker below (graphics AND the speaker).
    - ``split``: two people, one above the other (``split`` = (top window, bottom window))."""
    W, H = profile.width, profile.height
    script = out.with_suffix(".filter")
    head = f"[0:v]fps={profile.fps},tpad=stop_mode=clone:stop=6"
    if layout == "split" and split is not None:
        (tx, ty, tw, th), (bx, by, bw, bh) = split
        half = H // 2
        graph = (f"{head},split=2[a][b];"
                 f"[a]crop={tw}:{th}:{tx}:{ty},scale={W}:{half}:flags=lanczos,setsar=1[top];"
                 f"[b]crop={bw}:{bh}:{bx}:{by},scale={W}:{H - half}:flags=lanczos,setsar=1[bot];"
                 f"[top][bot]vstack=inputs=2,{_common_tail(profile)}[v]")
    elif layout == "stack":
        info = ff.stream_summary(src)["video"]
        sw, sh = int(info["width"]), int(info["height"])
        top_h, bot_h = stack_heights(profile, sw, sh)
        lines = [f"{head},split=2[w][sp]", f"[w]scale={W}:{top_h}:flags=lanczos,setsar=1[top]"]
        if crop is not None:
            lines += _crop_chain("[sp]", crop, length, W, bot_h, "[bot]")
        else:  # no face found: centre crop of the right shape
            cw = min(sw, int(round(sh * W / bot_h / 2) * 2))
            lines.append(f"[sp]crop={cw}:{sh - sh % 2}:{(sw - cw) // 2}:0,scale={W}:{bot_h}:flags=lanczos,setsar=1[bot]")
        lines.append(f"[top][bot]vstack=inputs=2,{_common_tail(profile)}[v]")
        graph = ";".join(lines)
    elif crop is not None and layout == "speaker":
        lines = _crop_chain(f"{head},", crop, length, W, H, "[cv]")
        lines.append(f"[cv]{_common_tail(profile)}[v]")
        graph = ";".join(lines)
    else:  # wide (or speaker without a face)
        graph = (f"{head},split[a][b];"
                 f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=luma_radius=40:luma_power=2[bg];"
                 f"[b]scale={W}:-2:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,{_common_tail(profile)}[v]")
    script.write_text(graph, encoding="utf-8")
    ff.ffmpeg(["-ss", f"{start:.4f}", "-t", f"{length:.4f}", "-i", src, *ff.filter_complex_file(script),
               "-map", "[v]", "-frames:v", str(round(length * profile.fps)), *_enc(profile), out])
    script.unlink(missing_ok=True)
    return out


BROLL_TOP = 0.17      # photo card: top edge, fraction of the frame height
BROLL_BOX = (0.82, 0.30)  # max card size (fraction of width, fraction of height)


def overlay_broll(video: Path, items: list[tuple[Path, float, float]], out: Path, profile: Profile) -> Path:
    """Show each image as a card (white border, centred, upper part of the frame) between t0 and t1 (seconds of
    the output video). Video only; the caption burn adds the name label."""
    if not items:
        return video
    W, H = profile.width, profile.height
    bw, bh = int(W * BROLL_BOX[0]) // 2 * 2, int(H * BROLL_BOX[1]) // 2 * 2
    y = int(H * BROLL_TOP)
    lines, cur = [], "[0:v]"
    for k, (_, t0, t1) in enumerate(items, 1):
        lines.append(f"[{k}:v]scale={bw}:{bh}:force_original_aspect_ratio=decrease,setsar=1,"
                     f"pad=iw+16:ih+16:8:8:white,format=yuva420p[i{k}]")
        nxt = f"[o{k}]" if k < len(items) else "[v]"
        lines.append(f"{cur}[i{k}]overlay=x=(main_w-overlay_w)/2:y={y}:eof_action=repeat:"
                     f"enable='between(t,{t0:.3f},{t1:.3f})'{nxt}")
        cur = nxt
    script = out.with_suffix(".filter")
    script.write_text(";".join(lines), encoding="utf-8")
    args: list = ["-i", video]
    for path, _, _ in items:
        args += ["-i", path]
    ff.ffmpeg([*args, *ff.filter_complex_file(script), "-map", "[v]", *_enc(profile), out])
    script.unlink(missing_ok=True)
    return out


def render_image_segment(image: Path, length: float, out: Path, profile: Profile) -> Path:
    """Ken Burns: zoompan 1.0 -> kb_zoom_end over the segment, from an image pre-scaled by kb_prescale."""
    W, H, fps = profile.width, profile.height, profile.fps
    n = round(length * fps)
    pw, ph = int(math.ceil(W * profile.kb_prescale / 2) * 2), int(math.ceil(H * profile.kb_prescale / 2) * 2)
    z1 = profile.kb_zoom_end
    graph = (f"[0:v]scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},setsar=1,"
             f"zoompan=z='1+{z1 - 1:.4f}*on/{max(n - 1, 1)}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
             f"d={n + 2}:s={W}x{H}:fps={fps},{_common_tail(profile)}[v]")
    script = out.with_suffix(".filter")
    script.write_text(graph, encoding="utf-8")
    ff.ffmpeg(["-i", image, *ff.filter_complex_file(script), "-map", "[v]", "-frames:v", str(n), *_enc(profile), out])
    script.unlink(missing_ok=True)
    return out


def concat_videos(paths: list[Path], out: Path) -> Path:
    """Concat demuxer, stream copy: all inputs share identical codec parameters by construction."""
    if not paths:
        raise ValueError("nothing to concatenate")
    lst = out.with_suffix(".txt")
    lst.write_text("".join("file '" + Path(p).resolve().as_posix().replace("'", "'\\''") + "'\n" for p in paths),
                   encoding="utf-8")
    ff.ffmpeg(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
    lst.unlink(missing_ok=True)
    return out


def prepare_font(font: str, url: str, fallback: str, model_dir: Path, ass_dir: Path) -> str:
    """Make the caption font available to libass: download it once into ``model_dir/fonts`` (open-licence
    fonts only) and copy it to ``ass_dir/fonts`` (burn_and_mux passes that folder as fontsdir). Returns the font
    name to use in the .ass file: ``font`` if available, else ``fallback`` (e.g. Impact, installed on Windows)."""
    import shutil

    if not url:
        return font
    name = url.rsplit("/", 1)[-1]
    cached = Path(model_dir) / "fonts" / name
    try:
        if not cached.is_file() or cached.stat().st_size < 10_000:
            import requests

            cached.parent.mkdir(parents=True, exist_ok=True)
            log.info("downloading caption font %s", name)
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if len(r.content) < 10_000:
                raise RuntimeError(f"font download looks wrong ({len(r.content)} bytes)")
            cached.write_bytes(r.content)
        dst = ass_dir / "fonts"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dst / name)
        return font
    except Exception as e:  # noqa: BLE001 - captions still work with the fallback font
        log.warning("caption font %s unavailable (%s); using %s", font, e, fallback)
        return fallback


def burn_and_mux(video: Path, audio: Path, ass_path: Path, out: Path, profile: Profile, total: float) -> Path:
    """One re-encode: burn the .ass captions/credits and mux the mastered audio (AAC 48 kHz stereo).

    ffmpeg runs with cwd = the ass file's directory and a relative name, avoiding filter-path escaping issues.
    A ``fonts`` folder next to the .ass file (see prepare_font) is passed as fontsdir.
    """
    vf = f"ass={ass_path.name}" + (":fontsdir=fonts" if (ass_path.parent / "fonts").is_dir() else "")
    ff.ffmpeg(["-i", video.resolve(), "-i", audio.resolve(), "-vf", vf,
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", profile.preset,
               "-crf", str(profile.crf), "-pix_fmt", "yuv420p", "-r", str(profile.fps), "-fps_mode", "cfr",
               "-c:a", "aac", "-b:a", "192k", "-ar", str(profile.audio_rate), "-ac", "2",
               "-t", f"{total:.4f}", "-movflags", "+faststart", out.resolve()], cwd=ass_path.parent.resolve())
    return out


# ----------------------------- who says each sentence ------------------------------
def assign_speakers(samples: list[tuple[float, list[tuple[float, float]], bool]],
                    spans: list[tuple[int, float, float]], min_ratio: float = 1.3,
                    min_motion: float = 1.0) -> dict[int, str]:
    """Label each sentence with the person whose lips move most while it is spoken.

    ``samples``: (t, [(face centre x as a fraction of the frame width, mouth motion)], voiced).
    ``spans``: (sentence id, start, end). People are told apart by where they sit (x position, clustered
    left to right as A, B, C, ...), which fits studio and podcast set-ups with a fixed wide shot. A sentence gets
    no label when nobody clearly leads (close-ups of one face, silence, cross-talk)."""
    winners: dict[int, float] = {}
    for sid, a, b in spans:
        bins: dict[int, list[float]] = {}
        for t, faces, voiced in samples:
            if a <= t <= b and voiced:
                for x, m in faces:
                    bins.setdefault(int(x * 10), []).append(m)
        if not bins:
            continue
        med = sorted(((float(np.median(v)), k) for k, v in bins.items() if len(v) >= 2), reverse=True)
        if not med or med[0][0] < min_motion:
            continue
        if len(med) > 1 and med[0][0] < min_ratio * med[1][0]:
            continue
        winners[sid] = (med[0][1] + 0.5) / 10
    if not winners:
        return {}
    xs = sorted(set(winners.values()))
    clusters: list[list[float]] = [[xs[0]]]
    for x in xs[1:]:
        if x - clusters[-1][-1] > 0.15:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    label_of = {x: chr(ord("A") + ci) for ci, cl in enumerate(clusters) for x in cl}
    return {sid: label_of[x] for sid, x in winners.items()}


def label_sentence_speakers(src: Path, start: float, length: float, spans: list[tuple[int, float, float]],
                            tracker: FaceTracker, cfg: FaceCfg, fps: float = 5.0) -> dict[int, str]:
    """Run the face tracker over the whole slice and label each sentence's speaker (see assign_speakers)."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return {}
    try:
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1.0
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / fps)))
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        tracks = _FaceTracks()
        raw: list[tuple[float, list[tuple[float, float]]]] = []
        i, prev_thumb = 0, None
        while i / src_fps <= length:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                t = i / src_fps
                boxes = tracker.detect(frame)
                if boxes:
                    big = max(b[2] for b in boxes)
                    boxes = [b for b in boxes if b[2] >= 0.5 * big]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (64, 36)).astype(np.float32)
                if prev_thumb is not None and float(np.mean(np.abs(thumb - prev_thumb))) / 255 > cfg.scene_cut_threshold:
                    tracks.reset()
                prev_thumb = thumb
                faces = [((bx + bw / 2) / w, m) for _, (bx, _, bw, _), m in tracks.update(t, gray, boxes)]
                raw.append((t, faces))
            i += 1
    finally:
        cap.release()
    voiced = _voiced_flags(src, start, [t for t, _ in raw], length)
    return assign_speakers([(t, f, v) for (t, f), v in zip(raw, voiced)], spans)
