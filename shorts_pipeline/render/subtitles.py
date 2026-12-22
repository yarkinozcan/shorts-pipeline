"""ASS subtitle generation from absolute word timings: grouped words, active-word highlight, credit overlay."""
from __future__ import annotations

from ..config import SubtitleCfg
from ..languages import upper
from .timeline import TimedWord, Timeline

YELLOW = "&H0000FFFF&"  # ASS colours are &HBBGGRR&
WHITE = "&H00FFFFFF&"


def escape_ass(text: str) -> str:
    """Escape ASS override-block delimiters and backslashes; flatten newlines."""
    return (text.replace("\\", "\u2216").replace("{", "\\{").replace("}", "\\}")
            .replace("\r", " ").replace("\n", " "))


def fmt_time(t: float) -> str:
    """H:MM:SS.cc (centiseconds, rounded, never negative)."""
    cs = max(0, int(round(t * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def ass_colour(hex_rgb: str) -> str:
    """#RRGGBB -> ASS &H00BBGGRR&."""
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        return YELLOW
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&".upper().replace("&H", "&H", 1)


def group_words(words: list[TimedWord], wmin: int = 2, wmax: int = 4, gap_s: float = 0.6,
                max_chars: int = 0) -> list[list[TimedWord]]:
    """Group into lines of ``wmin``..``wmax`` words; break at sentence punctuation or long pauses.

    A trailing group smaller than ``wmin`` is merged into the previous one when that keeps it <= wmax+1.
    """
    groups: list[list[TimedWord]] = []
    cur: list[TimedWord] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        hard = w.text.rstrip().endswith((".", "?", "!", "…")) or (nxt is not None and nxt.start - w.end > gap_s)
        too_long = bool(max_chars and nxt is not None and
                        len(" ".join(x.text for x in cur)) + 1 + len(nxt.text) > max_chars)
        if len(cur) >= wmax or (hard and len(cur) >= wmin) or too_long or nxt is None:
            groups.append(cur)
            cur = []
    if len(groups) > 1 and len(groups[-1]) < wmin and len(groups[-2]) + len(groups[-1]) <= wmax + 1:
        groups[-2].extend(groups.pop())
    return groups


def header(width: int, height: int, cfg: SubtitleCfg, font: str | None = None) -> str:
    k = height / 1920.0  # sizes in the config are specified for a 1080x1920 canvas
    fs, cfs = int(round(cfg.font_size * k)), int(round(cfg.credit_font_size * k))
    outline, shadow = max(1, round(cfg.outline * k)), max(1, round(cfg.shadow * k))
    margin_v = int(round(height * (1 - cfg.center_y_ratio) - fs / 2))
    credit_margin = int(round(height * 0.06))
    side = int(round(60 * k))
    font = font or cfg.font
    return (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Caption,{font},{fs},{WHITE},{WHITE},&H00000000&,&H99000000&,-1,0,0,0,100,100,1,0,1,"
        f"{outline},{shadow},2,{side},{side},{max(margin_v, 0)},1\n"
        f"Style: Credit,{font},{cfs},{WHITE},{WHITE},&H00000000&,&H80000000&,-1,0,0,0,100,100,0,0,1,"
        f"{max(1, round(3 * k))},1,8,{side},{side},{credit_margin},1\n"
        f"Style: Name,{font},{int(round(cfg.font_size * k * 0.7))},{WHITE},{WHITE},&H00000000&,&HA0000000&,"
        f"-1,0,0,0,100,100,0,0,3,{max(2, round(10 * k))},0,8,{side},{side},{int(round(height * 0.48)) + 24},1\n"
        f"Style: Hook,{font},{int(round(cfg.font_size * k * 0.95))},{WHITE},{WHITE},&H00000000&,&HA0000000&,"
        f"-1,0,0,0,100,100,0,0,3,{max(2, round(14 * k))},0,8,{side},{side},{int(round(height * 0.11))},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")


def build_ass(timeline: Timeline, width: int, height: int, cfg: SubtitleCfg | None = None,
              language: str = "en", hook: str | None = None, hook_seconds: float = 0.0,
              labels: list[tuple[str, float, float]] | None = None, font: str | None = None) -> str:
    cfg = cfg or SubtitleCfg()
    lines = [header(width, height, cfg, font)]
    hi = ass_colour(cfg.highlight)
    on = f"{{\\c{hi}\\fscx112\\fscy112}}" if cfg.pop else f"{{\\c{hi}}}"
    off = f"{{\\c{WHITE}\\fscx100\\fscy100}}" if cfg.pop else f"{{\\c{WHITE}}}"
    for grp in group_words(timeline.all_words(), cfg.words_min, cfg.words_max, max_chars=cfg.max_chars):
        texts = [escape_ass(upper(w.text.strip(), language).rstrip(",.;:")) or escape_ass(w.text) for w in grp]
        for i, w in enumerate(grp):
            start = w.start
            end = grp[i + 1].start if i + 1 < len(grp) else w.end
            end = max(end, start + 0.05)
            parts = [f"{on}{t}{off}" if j == i else t for j, t in enumerate(texts)]
            lines.append(f"Dialogue: 0,{fmt_time(start)},{fmt_time(end)},Caption,,0,0,0,,{' '.join(parts)}\n")
    for seg in timeline.segments:
        if seg.kind == "clip" and seg.credit:
            lines.append(f"Dialogue: 1,{fmt_time(seg.start)},{fmt_time(seg.end)},Credit,,0,0,0,,"
                         f"{escape_ass('Clip: ' + seg.credit)}\n")
    for text, t0, t1 in labels or []:  # names under the photo cards
        lines.append(f"Dialogue: 2,{fmt_time(t0)},{fmt_time(t1)},Name,,0,0,0,,{escape_ass(upper(text, language))}\n")
    if hook and hook.strip() and hook_seconds > 0:
        end = min(hook_seconds, timeline.total)
        lines.append(f"Dialogue: 2,{fmt_time(0.0)},{fmt_time(end)},Hook,,0,0,0,,"
                     f"{escape_ass(upper(hook.strip(), language))}\n")
    return "".join(lines)
