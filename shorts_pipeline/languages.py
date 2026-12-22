"""Output language support. ``language`` in config.yaml (or ``--language`` on the CLI) selects one of these."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str            # ISO 639-1, also passed to Whisper
    name: str            # used in the script prompt
    edge_voice: str      # default edge-tts voice
    kokoro: bool         # does Kokoro have voices for it?
    narration_wps: float  # spoken words per second, for the duration estimate


LANGUAGES: dict[str, Language] = {
    "en": Language("en", "English", "en-US-AndrewNeural", True, 2.6),
    # Turkish words are long (agglutinative), so fewer words fit in a second of speech.
    "tr": Language("tr", "Turkish", "tr-TR-EmelNeural", False, 2.1),
}


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(f"unsupported language {code!r}; choose one of {sorted(LANGUAGES)}") from None


def upper(text: str, code: str) -> str:
    """Locale-correct uppercase. Turkish: i -> İ and ı -> I (plain str.upper() turns i into I)."""
    if code == "tr":
        text = text.replace("i", "İ").replace("ı", "I")
    return text.upper()
