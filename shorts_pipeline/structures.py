"""The four narration/clip structure templates."""
from __future__ import annotations

N = "narration"
C = "clip"

STRUCTURES: dict[str, tuple[str, ...]] = {
    "hook_quote_context_quote_take": (N, C, N, C, N),
    "claim_evidence": (N, C, N),
    "explainer": (N, N, C, N),
    "two_sides": (N, C, N, C, N),
}

# Short guidance given to the LLM for each structure.
STRUCTURE_HINTS: dict[str, str] = {
    "hook_quote_context_quote_take": (
        "1) narration: a hook; 2) clip: first quote; 3) narration: background/context the clip "
        "lacks; 4) clip: second quote; 5) narration: your take/opinion."
    ),
    "claim_evidence": (
        "1) narration: state a claim; 2) clip: the evidence; 3) narration: add a number or counterpoint."
    ),
    "explainer": (
        "1) narration: question/hook; 2) narration: background explanation; 3) clip (short): "
        "illustration; 4) narration: what it means."
    ),
    "two_sides": (
        "1) narration: frame the debate; 2) clip: side A; 3) narration: bridge/context; "
        "4) clip: side B; 5) narration: closing question for viewers (must end with '?')."
    ),
}


def template(structure: str) -> tuple[str, ...]:
    try:
        return STRUCTURES[structure]
    except KeyError:
        raise ValueError(f"unknown structure {structure!r}; expected one of {sorted(STRUCTURES)}") from None
