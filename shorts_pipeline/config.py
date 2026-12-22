"""Settings loaded from YAML + environment.

Secrets (API keys, OAuth tokens) are NEVER read from the YAML file: config files that contain
secret-looking keys are rejected, and code reads secrets with :func:`secret` from env vars.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .structures import STRUCTURES

_SECRET_KEY_RE = re.compile(r"(api_?key|token|secret|password|passwd)$", re.IGNORECASE)


class ConfigError(ValueError):
    pass


def secret(name: str, required: bool = True) -> str | None:
    """Read a secret from the environment (the only allowed source for secrets)."""
    val = os.environ.get(name)
    if required and not val:
        raise ConfigError(f"environment variable {name} is required but not set")
    return val or None


def _reject_inline_secrets(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            ks = str(k)
            if _SECRET_KEY_RE.search(ks) and not ks.lower().endswith("_env"):
                raise ConfigError(
                    f"config key '{p}' looks like a secret; secrets must come from environment variables "
                    f"(use a '*_env' key naming the variable instead)"
                )
            _reject_inline_secrets(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _reject_inline_secrets(v, f"{path}[{i}]")


class Profile(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    crf: int = 20
    preset: str = "veryfast"
    audio_rate: int = 48000
    kb_prescale: float = 2.0
    kb_zoom_end: float = 1.08

    @field_validator("width", "height")
    @classmethod
    def _even(cls, v: int) -> int:
        if v < 64 or v % 2:
            raise ValueError("width/height must be even and >= 64")
        return v

    @field_validator("fps")
    @classmethod
    def _fps(cls, v: int) -> int:
        if not 10 <= v <= 120:
            raise ValueError("fps must be 10..120")
        return v


class Budget(BaseModel):
    min_total_s: float = 35.0
    max_total_s: float = 55.0
    min_narration_share: float = 0.60
    max_clip_share: float = 0.40
    clip_min_s: float = 4.0
    clip_max_s: float = 12.0
    narration_wps: float = 2.6
    narration_words_min: int = 6
    narration_words_max: int = 45
    clip_tolerance_s: float = 0.6  # padding/quantisation tolerance when re-checking real clips


class ClipsCfg(BaseModel):
    """`format: clips`: pure clips cut from the source (no narration), like a paste-a-link clipper."""
    min_s: float = 15.0
    max_s: float = 59.0
    target_s: float | None = None   # length to aim for; None = learned from the playbook, else 35
    learn_length: bool = True       # use the playbook's learned length (raises min_s / target_s, never max_s)
    max_shorts: int = Field(3, ge=1, le=10)
    window_before_s: float = 60.0   # source window around the heatmap peak
    window_after_s: float = 120.0
    hook_seconds: float = 0.0       # seconds the hook title shows at the top (0 = off)
    include_question: bool = True   # start with the host's question, then jump to the answer
    question_lookback_s: float = 30.0  # how far before the answer to look for that question
    question_join_s: float = 6.0    # question ends this close to the answer: keep the lines between, no jump cut
    # auto = decide per part from what is on screen: stack (graphic with photos on screen: whole frame on top,
    # speaker below), split (two people talking: host on top, speaker below), speaker (one person).
    question_layout: Literal["auto", "speaker", "stack", "split", "wide"] = "auto"
    answer_layout: Literal["auto", "speaker", "stack", "split", "wide"] = "auto"
    broll: bool = False             # photo cards of people/things named in the clip (licensed images); off by default
    broll_seconds: float = 3.0
    broll_max: int = Field(3, ge=0, le=6)
    heat_weight: float = Field(0.4, ge=0, le=1)  # share of the ranking that comes from YouTube's replay graph
    playbook: str | None = None     # name of data/playbooks/<name>.md to follow (None = niche's own, if any)


class OllamaCfg(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:14b-instruct"
    timeout_s: float = 300.0
    temperature: float = 0.4


class TTSCfg(BaseModel):
    provider: Literal["kokoro", "edge"] = "kokoro"
    voice: str = "af_heart"
    speed: float = 1.0


class ImagesCfg(BaseModel):
    providers: list[Literal["wikimedia", "openverse", "pexels"]] = ["wikimedia", "openverse"]
    # Wikimedia asks for a descriptive UA with contact info. Set yours in config.yaml.
    user_agent: str = "shorts-pipeline/0.1 (set-your-contact-email-in-config.yaml)"
    max_candidates: int = 5


class FaceCfg(BaseModel):
    # yunet: OpenCV's YuNet detector (model downloaded once to models/); falls back to mediapipe, then haar
    backend: Literal["yunet", "mediapipe", "haar"] = "yunet"
    mode: Literal["speaker", "largest"] = "speaker"  # speaker = follow whoever is talking (mouth movement + sound)
    alpha: float = Field(0.3, gt=0, le=1)
    sample_fps: float = 10.0
    scene_cut_threshold: float = 0.30
    min_face_ratio: float = 0.5
    speaker_face_fill: float | None = None  # single-speaker layout: None = full frame height (9:16 window)
    stack_face_fill: float = 3.2   # stack layout: speaker window is this many face-heights tall (close framing)
    split_face_fill: float = 2.8   # split layout: each person's window, in face-heights
    min_hold_s: float = 1.5        # stay on a speaker at least this long before cutting away
    switch_confirm_s: float = 0.6  # the other person must clearly lead for this long before a cut
    switch_ratio: float = 1.6      # ...by this factor of mouth movement
    speech_window_s: float = 2.5   # rolling-median window for mouth movement
    deadzone_ratio: float = 0.08   # ignore small head movements (fraction of crop width)
    model_dir: Path = Path("models")


class AudioCfg(BaseModel):
    segment_target_lufs: float = -16.0
    master_lufs: float = -14.0
    true_peak: float = -1.5
    silence_db: float = -45.0
    short_segment_s: float = 3.0


class SubtitleCfg(BaseModel):
    # Modern short-form style: big condensed caps, 1-3 words, yellow active word that pops, low on the frame.
    font: str = "Anton"            # downloaded once (SIL Open Font Licence) into models/fonts; else font_fallback
    font_url: str = "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf"
    font_fallback: str = "Impact"  # installed on Windows
    font_size: int = 150           # px on a 1080x1920 canvas
    credit_font_size: int = 30
    outline: int = 8
    shadow: int = 3
    center_y_ratio: float = 0.80   # below the face, above the TikTok/Reels buttons
    words_min: int = 1
    words_max: int = 3
    max_chars: int = 14            # start a new caption rather than run past this many letters
    highlight: str = "#FFE600"     # active word colour
    pop: bool = True               # active word grows slightly


class PublishCfg(BaseModel):
    enabled: list[Literal["manual", "youtube", "tiktok", "instagram"]] = ["manual"]
    youtube_privacy: Literal["private", "unlisted", "public"] = "private"
    youtube_category_id: str = "25"
    disclose_synthetic: bool = True  # AI-voice/AI-assembled disclosure on platforms that have a flag
    youtube_token_file_env: str = "YOUTUBE_TOKEN_FILE"
    tiktok_token_env: str = "TIKTOK_ACCESS_TOKEN"
    instagram_token_env: str = "INSTAGRAM_ACCESS_TOKEN"
    instagram_user_id_env: str = "INSTAGRAM_USER_ID"
    # Public HTTPS base URL where YOU host the approved final.mp4 files (Reels API pulls from a URL).
    instagram_video_base_url: str | None = None


class NicheCfg(BaseModel):
    name: str
    description: str = ""
    keywords: list[str] = []
    playbook: str | None = None  # data/playbooks/<name>.md for this niche (default: <niche name>.md if present)
    channel_ids: list[str] = []  # empty = every allowlisted channel
    hashtags: list[str] = []
    structure_weights: dict[str, float] = Field(default_factory=lambda: {k: 1.0 for k in STRUCTURES})
    heatmap_fallback: Literal["middle", "skip"] = "middle"
    window_before_s: float = 30.0
    window_after_s: float = 60.0
    min_source_duration_s: float = 120.0

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", v):
            raise ValueError("niche name must match [A-Za-z0-9_-]{1,40}")
        return v

    @field_validator("structure_weights")
    @classmethod
    def _weights(cls, v: dict[str, float]) -> dict[str, float]:
        bad = set(v) - set(STRUCTURES)
        if bad:
            raise ValueError(f"unknown structures in weights: {sorted(bad)}")
        if any(w < 0 for w in v.values()) or sum(v.values()) <= 0:
            raise ValueError("weights must be >= 0 with a positive sum")
        return v


class Config(BaseModel):
    data_dir: Path = Path("data")
    sources_file: Path = Path("sources.yaml")
    profile: Profile = Profile()
    budget: Budget = Budget()
    ollama: OllamaCfg = OllamaCfg()
    tts: TTSCfg = TTSCfg()
    images: ImagesCfg = ImagesCfg()
    face: FaceCfg = FaceCfg()
    audio: AudioCfg = AudioCfg()
    subtitles: SubtitleCfg = SubtitleCfg()
    publish: PublishCfg = PublishCfg()
    test_mode: bool = False  # `try` accepts any YouTube channel; those Shorts are marked test_only (never publishable)
    format: Literal["clips", "commentary"] = "clips"  # clips = pure cuts, commentary = AI narration + clips
    clips: ClipsCfg = ClipsCfg()
    language: Literal["en", "tr"] = "en"  # output language: transcription, narration, voice, captions
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"
    youtube_api_key_env: str = "YOUTUBE_API_KEY"
    pexels_api_key_env: str = "PEXELS_API_KEY"
    clip_pad_start_s: float = 0.05
    clip_pad_end_s: float = 0.15
    niches: dict[str, NicheCfg] = {}

    @model_validator(mode="after")
    def _niche_names(self) -> "Config":
        for k, n in self.niches.items():
            if k != n.name:
                raise ValueError(f"niche key {k!r} != its name {n.name!r}")
        return self

    # ---- derived paths -------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "shorts.db"

    @property
    def playbooks_dir(self) -> Path:
        return self.data_dir / "playbooks"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def review_dir(self) -> Path:
        return self.data_dir / "review"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def locks_dir(self) -> Path:
        return self.data_dir / "locks"

    @property
    def packets_dir(self) -> Path:
        return self.data_dir / "packets"

    def niche(self, name: str, allow_default: bool = False) -> NicheCfg:
        if name in self.niches:
            return self.niches[name]
        if allow_default:
            return NicheCfg(name=name, description=f"{name} commentary")
        raise ConfigError(f"niche {name!r} is not defined in the config (known: {sorted(self.niches)})")


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load config from ``path`` (or ``$SHORTS_CONFIG``), else defaults. ``$SHORTS_DATA_DIR`` overrides data_dir."""
    path = path or os.environ.get("SHORTS_CONFIG")
    raw: dict[str, Any] = {}
    base = Path.cwd()
    if path:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ConfigError("config root must be a mapping")
        base = p.resolve().parent
    _reject_inline_secrets(raw)
    # niches given as mapping name -> body
    niches = raw.get("niches") or {}
    if isinstance(niches, dict):
        raw["niches"] = {k: {"name": k, **(v or {})} for k, v in niches.items()}
    if os.environ.get("SHORTS_DATA_DIR"):
        raw["data_dir"] = os.environ["SHORTS_DATA_DIR"]
    try:
        cfg = Config(**raw)
    except Exception as e:  # pydantic ValidationError
        raise ConfigError(f"invalid config: {e}") from e
    # resolve relative paths against the config file's directory
    if not cfg.data_dir.is_absolute():
        cfg.data_dir = (base / cfg.data_dir).resolve()
    if not cfg.sources_file.is_absolute():
        cfg.sources_file = (base / cfg.sources_file).resolve()
    return cfg
