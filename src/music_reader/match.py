"""Transposition-invariant melody matching (e.g. modern 5-line vs. Gregorian 4-line)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .backends import RecognitionOptions, get_backend
from .ir import Pitch, Voice
from .pdfinput import Document

_LETTERS = ("C", "D", "E", "F", "G", "A", "B")


@dataclass
class MelodyMatch:
    """Result of comparing two melodies independent of transposition."""

    semitone_similarity: float
    diatonic_similarity: float
    transposition_semitones: int | None
    first_notes: int
    second_notes: int


def _diatonic_index(p: Pitch) -> int:
    return p.octave * 7 + _LETTERS.index(p.step)


def _lcs_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of longest common subsequence between two integer sequences."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def _interval_similarity(seq_a: list[int], seq_b: list[int]) -> float:
    if not seq_a and not seq_b:
        return 1.0
    if not seq_a or not seq_b:
        return 0.0
    lcs = _lcs_len(seq_a, seq_b)
    return (2.0 * lcs) / (len(seq_a) + len(seq_b))


def compare_voices(first: Voice, second: Voice) -> MelodyMatch:
    """Compare two voices by semitone-interval and diatonic-step contours."""
    p1 = [e.pitch for e in first.expanded_events() if e.kind == "note" and e.pitch is not None]
    p2 = [e.pitch for e in second.expanded_events() if e.kind == "note" and e.pitch is not None]

    semi1 = [b.midi - a.midi for a, b in zip(p1, p1[1:])]
    semi2 = [b.midi - a.midi for a, b in zip(p2, p2[1:])]
    dia1 = [_diatonic_index(b) - _diatonic_index(a) for a, b in zip(p1, p1[1:])]
    dia2 = [_diatonic_index(b) - _diatonic_index(a) for a, b in zip(p2, p2[1:])]

    semi_sim = _interval_similarity(semi1, semi2)
    dia_sim = _interval_similarity(dia1, dia2)

    transposition: int | None = None
    if p1 and p2:
        diffs = Counter(b.midi - a.midi for a, b in zip(p1, p2))
        transposition = diffs.most_common(1)[0][0]

    return MelodyMatch(
        semitone_similarity=round(semi_sim, 4),
        diatonic_similarity=round(dia_sim, 4),
        transposition_semitones=transposition,
        first_notes=len(p1),
        second_notes=len(p2),
    )


def compare_dual_notation(
    doc: Document,
    pages: Sequence[int] | None = None,
    backend_name: str = "classical",
) -> MelodyMatch:
    """Recognize modern (5-line) and Gregorian (4-line) melodies on a document and compare them."""
    backend = get_backend(backend_name)
    page_list = list(pages) if pages is not None else None
    modern = backend.recognize(doc, RecognitionOptions(pages=page_list, notation="modern"))
    chant = backend.recognize(doc, RecognitionOptions(pages=page_list, notation="chant"))
    v_mod = modern.score.melody or Voice()
    v_ch = chant.score.melody or Voice()
    return compare_voices(v_mod, v_ch)
