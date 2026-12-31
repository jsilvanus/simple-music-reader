"""Finnish and English chord symbol parsing, MusicXML harmony mapping, and MIDI voicings.

Supports both English/international notation (``C``, ``Em``, ``B7``, ``Bb``, ``F#m7``,
``D/F#``, ``Gmaj7``, ``Dsus4``, ``Cdim``) and Finnish/Nordic notation (``H``, ``Hm``,
``H7``, ``B`` = Bb when ``H`` is present, ``Fis``, ``Cis``, ``Es``, ``As``, ``D/F♯``,
``G/H``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Finnish/German spelled roots (ordered longest first) -> (step, alter)
_NAMED_ROOTS: dict[str, tuple[str, int]] = {
    "Cis": ("C", 1), "Des": ("D", -1), "Dis": ("D", 1), "Es": ("E", -1),
    "Fis": ("F", 1), "Ges": ("G", -1), "Gis": ("G", 1), "As": ("A", -1),
    "Ais": ("A", 1), "Bes": ("B", -1), "Ces": ("C", -1), "Fes": ("F", -1),
}

_ROOT_PAT = (
    r"(?:Cis|Des|Dis|Es|Fis|Ges|Gis|As|Ais|Bes|Ces|Fes|[A-GH](?:[#♯b♭])?)"
)
_QUAL_PAT = (
    r"(?:"
    r"maj(?:7|9|11|13)?|M(?:7|9)|Δ(?:7)?|"
    r"min(?:7|9|11|6)?|m(?:aj7|7b5|7|9|11|6|add9)?|"
    r"dim(?:7)?|aug|\+|°|ø(?:7)?|"
    r"7sus4|sus(?:2|4)?|add(?:2|9|11)|"
    r"6/9|6|7|9|11|13|5"
    r")?"
)
_CHORD_RE = re.compile(
    rf"^(?P<root>{_ROOT_PAT})(?P<qual>{_QUAL_PAT})(?:/(?P<bass>{_ROOT_PAT}))?$"
)

# Common words/abbreviations that look superficially like roots/chords in prose
_NON_CHORDS = frozenset({
    "A.", "B.", "C.", "D.", "E.", "F.", "G.", "H.",
    "D.C.", "D.S.", "Fine", "Da", "Al", "Et", "In", "On", "Ja", "Ei", "Se",
})

# Quality -> (MusicXML <kind> value, semitone intervals above root)
_QUALITY_MAP: dict[str, tuple[str, tuple[int, ...]]] = {
    "": ("major", (0, 4, 7)),
    "m": ("minor", (0, 3, 7)),
    "min": ("minor", (0, 3, 7)),
    "7": ("dominant", (0, 4, 7, 10)),
    "m7": ("minor-seventh", (0, 3, 7, 10)),
    "min7": ("minor-seventh", (0, 3, 7, 10)),
    "maj7": ("major-seventh", (0, 4, 7, 11)),
    "M7": ("major-seventh", (0, 4, 7, 11)),
    "Δ": ("major-seventh", (0, 4, 7, 11)),
    "Δ7": ("major-seventh", (0, 4, 7, 11)),
    "maj": ("major", (0, 4, 7)),
    "maj9": ("major-ninth", (0, 4, 7, 11, 14)),
    "M9": ("major-ninth", (0, 4, 7, 11, 14)),
    "mmaj7": ("major-minor", (0, 3, 7, 11)),
    "dim": ("diminished", (0, 3, 6)),
    "°": ("diminished", (0, 3, 6)),
    "dim7": ("diminished-seventh", (0, 3, 6, 9)),
    "m7b5": ("half-diminished", (0, 3, 6, 10)),
    "ø": ("half-diminished", (0, 3, 6, 10)),
    "ø7": ("half-diminished", (0, 3, 6, 10)),
    "aug": ("augmented", (0, 4, 8)),
    "+": ("augmented", (0, 4, 8)),
    "sus": ("suspended-fourth", (0, 5, 7)),
    "sus4": ("suspended-fourth", (0, 5, 7)),
    "sus2": ("suspended-second", (0, 2, 7)),
    "7sus4": ("dominant", (0, 5, 7, 10)),
    "6": ("major-sixth", (0, 4, 7, 9)),
    "m6": ("minor-sixth", (0, 3, 7, 9)),
    "min6": ("minor-sixth", (0, 3, 7, 9)),
    "6/9": ("major-sixth", (0, 4, 7, 9, 14)),
    "9": ("dominant-ninth", (0, 4, 7, 10, 14)),
    "m9": ("minor-ninth", (0, 3, 7, 10, 14)),
    "min9": ("minor-ninth", (0, 3, 7, 10, 14)),
    "add9": ("major", (0, 4, 7, 14)),
    "madd9": ("minor", (0, 3, 7, 14)),
    "add2": ("major", (0, 2, 4, 7)),
    "add11": ("major", (0, 4, 7, 17)),
    "11": ("dominant-11th", (0, 4, 7, 10, 17)),
    "m11": ("minor-11th", (0, 3, 7, 10, 17)),
    "min11": ("minor-11th", (0, 3, 7, 10, 17)),
    "13": ("dominant-13th", (0, 4, 7, 10, 21)),
    "5": ("power", (0, 7)),
}


@dataclass(frozen=True)
class ParsedChord:
    """Canonical representation of a Finnish or English chord symbol."""

    display: str          # Clean printed symbol (e.g. "Em", "H7", "D/F#", "Bb")
    root_step: str        # MusicXML step "C".."B" (Finnish H -> "B")
    root_alter: int       # -1, 0, +1
    kind: str             # MusicXML <kind> value (e.g. "minor", "dominant", "major")
    kind_text: str        # Printed suffix for <kind text="..."> (e.g. "m", "7", "")
    intervals: tuple[int, ...]
    bass_step: Optional[str] = None
    bass_alter: int = 0
    uses_finnish_h: bool = False


def _parse_note_token(tok: str, *, finnish_h: bool = False) -> tuple[str, int, bool]:
    """Parse a root or bass token into ``(step, alter, used_h)``."""
    if tok in _NAMED_ROOTS:
        st, alt = _NAMED_ROOTS[tok]
        return st, alt, False
    letter = tok[0]
    acc = tok[1:] if len(tok) > 1 else ""
    if letter == "H":
        alt = 1 if acc in ("#", "♯") else (-1 if acc in ("b", "♭") else 0)
        return "B", alt, True
    if letter == "B" and not acc and finnish_h:
        # In Finnish/Nordic chord notation where H = B natural, bare B = B-flat.
        return "B", -1, False
    alt = 1 if acc in ("#", "♯") else (-1 if acc in ("b", "♭") else 0)
    return letter, alt, False


def normalize_chord_text(raw: str) -> str:
    """Normalize OCR/Unicode chord text (e.g. ``'D / F♯'`` -> ``'D/F#'``, ``'E m'`` -> ``'Em'``)."""
    t = raw.strip().strip(".,;:()[]")
    if not t:
        return ""
    t = t.replace("♯", "#").replace("♭", "b").replace("−", "-")
    # Collapse spaces around slash or between root and suffix (e.g. "D / F#" -> "D/F#", "H 7" -> "H7")
    t = re.sub(r"\s*/\s*", "/", t)
    t = re.sub(r"^([A-GH][#b]?)\s+(m|min|maj7|7|m7|dim|aug|sus4|sus2|6|9)$", r"\1\2", t)
    return t


def parse_chord_symbol(text: str, *, finnish_h: bool = False) -> Optional[ParsedChord]:
    """Parse a Finnish or English chord symbol, returning ``None`` if invalid."""
    raw = text.strip()
    if not raw or raw in _NON_CHORDS:
        return None
    norm = normalize_chord_text(raw)
    if not norm or norm in _NON_CHORDS:
        return None
    m = _CHORD_RE.match(norm)
    if not m:
        return None
    root_tok = m.group("root")
    qual_tok = m.group("qual") or ""
    bass_tok = m.group("bass")
    if qual_tok not in _QUALITY_MAP:
        return None

    r_step, r_alt, r_h = _parse_note_token(root_tok, finnish_h=finnish_h)
    b_step: Optional[str] = None
    b_alt = 0
    b_h = False
    if bass_tok:
        b_step, b_alt, b_h = _parse_note_token(bass_tok, finnish_h=finnish_h)

    kind, intervals = _QUALITY_MAP[qual_tok]
    return ParsedChord(
        display=norm,
        root_step=r_step,
        root_alter=r_alt,
        kind=kind,
        kind_text=qual_tok,
        intervals=intervals,
        bass_step=b_step,
        bass_alter=b_alt,
        uses_finnish_h=r_h or b_h,
    )


def is_chord_symbol(text: str) -> bool:
    """Return True if ``text`` parses cleanly as a Finnish or English chord symbol."""
    return parse_chord_symbol(text) is not None


def score_uses_finnish_h(chords: Sequence[str | None]) -> bool:
    """Return True if any chord in the score uses Finnish ``H`` (so bare ``B`` means ``Bb``)."""
    for ch in chords:
        if not ch:
            continue
        p = parse_chord_symbol(ch)
        if p is not None and p.uses_finnish_h:
            return True
    return False


def chord_midi_pitches(
    chord: ParsedChord | str,
    *,
    finnish_h: bool = False,
    bass_octave: int = 2,
    voicing_octave: int = 3,
) -> list[int]:
    """Build a warm, balanced 4-note MIDI voicing (bass + close-position upper chord)."""
    parsed = parse_chord_symbol(chord, finnish_h=finnish_h) if isinstance(chord, str) else chord
    if parsed is None:
        return []
    root_pc = (_PC[parsed.root_step] + parsed.root_alter) % 12
    bass_pc = (
        (_PC[parsed.bass_step] + parsed.bass_alter) % 12
        if parsed.bass_step is not None
        else root_pc
    )

    # Bass note in C2..B2 / C3 range (MIDI 40..53 feels warm without muddiness)
    bass_midi = 12 * (bass_octave + 1) + bass_pc
    if bass_midi < 40:
        bass_midi += 12
    elif bass_midi > 55:
        bass_midi -= 12

    # Upper chord tones centered comfortably in C3..G4 (MIDI 48..67)
    base_upper = 12 * (voicing_octave + 1) + root_pc
    if base_upper > 60:
        base_upper -= 12
    notes = [bass_midi]
    for iv in parsed.intervals:
        n = base_upper + iv
        while n <= bass_midi + 3:
            n += 12
        while n > 69:
            n -= 12
        if n not in notes:
            notes.append(n)
    return sorted(notes)
