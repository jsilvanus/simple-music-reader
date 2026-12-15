"""SMuFL and legacy music-font glyph mapping tables.

Maps Unicode codepoints (SMuFL Private Use Area U+E000..U+F8FF used by Bravura,
Leland, Petaluma, Edwin/MuseScore, Sebastian, November2) as well as legacy
encodings (LilyPond Emmentaler/Feta glyph names, Opus/Maestro/Sonata/Petrucci
ASCII/MacRoman codepoints) to canonical SMuFL glyph names and semantic symbol
attributes.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional


@dataclass(frozen=True)
class GlyphInfo:
    """Semantic description of a music-font glyph."""

    smufl: str  # canonical SMuFL glyph name, e.g. "gClef", "noteheadBlack"
    kind: str  # "clef" | "accidental" | "notehead" | "rest" | "flag" | "dot" | "time_sig" | "barline"
    value: Optional[str] = None  # e.g. "treble", "#", "w", "h", "q", "e", "s", "C", "C|", "4"
    duration: Optional[Fraction] = None
    hollow: Optional[bool] = None
    stem_dir: Optional[str] = None  # "up" | "down" for flags


# ---------------------------------------------------------------------------
# Canonical SMuFL definitions (by SMuFL name)
# ---------------------------------------------------------------------------
SMUFL_GLYPHS: dict[str, GlyphInfo] = {
    # Clefs
    "gClef": GlyphInfo("gClef", "clef", "treble"),
    "gClef8vb": GlyphInfo("gClef8vb", "clef", "treble"),
    "gClef8va": GlyphInfo("gClef8va", "clef", "treble"),
    "fClef": GlyphInfo("fClef", "clef", "bass"),
    "fClef8vb": GlyphInfo("fClef8vb", "clef", "bass"),
    "cClef": GlyphInfo("cClef", "clef", "alto"),
    # Accidentals
    "accidentalSharp": GlyphInfo("accidentalSharp", "accidental", "#"),
    "accidentalFlat": GlyphInfo("accidentalFlat", "accidental", "b"),
    "accidentalNatural": GlyphInfo("accidentalNatural", "accidental", "n"),
    "accidentalDoubleSharp": GlyphInfo("accidentalDoubleSharp", "accidental", "##"),
    "accidentalDoubleFlat": GlyphInfo("accidentalDoubleFlat", "accidental", "bb"),
    # Noteheads
    "noteheadDoubleWhole": GlyphInfo("noteheadDoubleWhole", "notehead", "breve", Fraction(2), hollow=True),
    "noteheadWhole": GlyphInfo("noteheadWhole", "notehead", "w", Fraction(1), hollow=True),
    "noteheadHalf": GlyphInfo("noteheadHalf", "notehead", "h", Fraction(1, 2), hollow=True),
    "noteheadBlack": GlyphInfo("noteheadBlack", "notehead", "q", Fraction(1, 4), hollow=False),
    # Precomposed notes (notehead + stem [+ flag])
    "noteWhole": GlyphInfo("noteWhole", "notehead", "w", Fraction(1), hollow=True),
    "noteHalfUp": GlyphInfo("noteHalfUp", "notehead", "h", Fraction(1, 2), hollow=True, stem_dir="up"),
    "noteHalfDown": GlyphInfo("noteHalfDown", "notehead", "h", Fraction(1, 2), hollow=True, stem_dir="down"),
    "noteQuarterUp": GlyphInfo("noteQuarterUp", "notehead", "q", Fraction(1, 4), hollow=False, stem_dir="up"),
    "noteQuarterDown": GlyphInfo("noteQuarterDown", "notehead", "q", Fraction(1, 4), hollow=False, stem_dir="down"),
    "note8thUp": GlyphInfo("note8thUp", "notehead", "e", Fraction(1, 8), hollow=False, stem_dir="up"),
    "note8thDown": GlyphInfo("note8thDown", "notehead", "e", Fraction(1, 8), hollow=False, stem_dir="down"),
    "note16thUp": GlyphInfo("note16thUp", "notehead", "s", Fraction(1, 16), hollow=False, stem_dir="up"),
    "note16thDown": GlyphInfo("note16thDown", "notehead", "s", Fraction(1, 16), hollow=False, stem_dir="down"),
    # Rests
    "restWhole": GlyphInfo("restWhole", "rest", "w", Fraction(1)),
    "restHalf": GlyphInfo("restHalf", "rest", "h", Fraction(1, 2)),
    "restQuarter": GlyphInfo("restQuarter", "rest", "q", Fraction(1, 4)),
    "rest8th": GlyphInfo("rest8th", "rest", "e", Fraction(1, 8)),
    "rest16th": GlyphInfo("rest16th", "rest", "s", Fraction(1, 16)),
    "rest32nd": GlyphInfo("rest32nd", "rest", "t", Fraction(1, 32)),
    # Flags
    "flag8thUp": GlyphInfo("flag8thUp", "flag", "1", stem_dir="up"),
    "flag8thDown": GlyphInfo("flag8thDown", "flag", "1", stem_dir="down"),
    "flag16thUp": GlyphInfo("flag16thUp", "flag", "2", stem_dir="up"),
    "flag16thDown": GlyphInfo("flag16thDown", "flag", "2", stem_dir="down"),
    "flag32ndUp": GlyphInfo("flag32ndUp", "flag", "3", stem_dir="up"),
    "flag32ndDown": GlyphInfo("flag32ndDown", "flag", "3", stem_dir="down"),
    # Dots
    "augmentationDot": GlyphInfo("augmentationDot", "dot", "."),
    # Time signatures
    "timeSigCommon": GlyphInfo("timeSigCommon", "time_sig", "C"),
    "timeSigCutCommon": GlyphInfo("timeSigCutCommon", "time_sig", "C|"),
    **{f"timeSig{d}": GlyphInfo(f"timeSig{d}", "time_sig", str(d)) for d in range(10)},
    # Barlines & repeats
    "barlineSingle": GlyphInfo("barlineSingle", "barline", "|"),
    "barlineDouble": GlyphInfo("barlineDouble", "barline", "||"),
    "barlineFinal": GlyphInfo("barlineFinal", "barline", "|]"),
    "repeatLeft": GlyphInfo("repeatLeft", "barline", "|:"),
    "repeatRight": GlyphInfo("repeatRight", "barline", ":|"),
    "repeatRightLeft": GlyphInfo("repeatRightLeft", "barline", ":|:"),
}

# ---------------------------------------------------------------------------
# Standard SMuFL Unicode PUA codepoints (U+E000..U+F8FF)
# Used by Bravura, Leland, Petaluma, MuseScore (Edwin/MScore), Sebastian, etc.
# ---------------------------------------------------------------------------
SMUFL_CODEPOINTS: dict[int, str] = {
    # Clefs
    0xE050: "gClef",
    0xE052: "gClef8vb",
    0xE053: "gClef8va",
    0xE05C: "cClef",
    0xE062: "fClef",
    0xE064: "fClef8vb",
    # Time signatures (U+E080..U+E08B)
    **{0xE080 + d: f"timeSig{d}" for d in range(10)},
    0xE08A: "timeSigCommon",
    0xE08B: "timeSigCutCommon",
    # Noteheads
    0xE0A0: "noteheadDoubleWhole",
    0xE0A2: "noteheadWhole",
    0xE0A3: "noteheadHalf",
    0xE0A4: "noteheadBlack",
    # Precomposed notes
    0xE1D2: "noteWhole",
    0xE1D3: "noteHalfUp",
    0xE1D4: "noteHalfDown",
    0xE1D5: "noteQuarterUp",
    0xE1D6: "noteQuarterDown",
    0xE1D7: "note8thUp",
    0xE1D8: "note8thDown",
    0xE1D9: "note16thUp",
    0xE1DA: "note16thDown",
    # Augmentation dot
    0xE1E7: "augmentationDot",
    # Flags
    0xE240: "flag8thUp",
    0xE241: "flag8thDown",
    0xE242: "flag16thUp",
    0xE243: "flag16thDown",
    0xE244: "flag32ndUp",
    0xE245: "flag32ndDown",
    # Accidentals
    0xE260: "accidentalFlat",
    0xE261: "accidentalNatural",
    0xE262: "accidentalSharp",
    0xE263: "accidentalDoubleSharp",
    0xE264: "accidentalDoubleFlat",
    # Rests
    0xE4E3: "restWhole",
    0xE4E4: "restHalf",
    0xE4E5: "restQuarter",
    0xE4E6: "rest8th",
    0xE4E7: "rest16th",
    0xE4E8: "rest32nd",
    # Barlines & repeats
    0xE030: "barlineSingle",
    0xE031: "barlineDouble",
    0xE032: "barlineFinal",
    0xE040: "repeatLeft",
    0xE041: "repeatRight",
    0xE042: "repeatRightLeft",
    # Standard Unicode Musical Symbols block (U+1D100..U+1D1FF)
    0x1D11E: "gClef",
    0x1D122: "fClef",
    0x1D121: "cClef",
    0x1D15D: "noteWhole",
    0x1D15E: "noteHalfUp",
    0x1D15F: "noteQuarterUp",
    0x1D160: "note8thUp",
    0x1D161: "note16thUp",
    0x1D13B: "restWhole",
    0x1D13C: "restHalf",
    0x1D13D: "restQuarter",
    0x1D13E: "rest8th",
    0x1D13F: "rest16th",
    0x1D134: "timeSigCommon",
    0x1D135: "timeSigCutCommon",
    0x1D100: "barlineSingle",
    0x1D101: "barlineDouble",
    0x1D102: "barlineFinal",
    0x1D106: "repeatLeft",
    0x1D107: "repeatRight",
    0x266F: "accidentalSharp",
    0x266D: "accidentalFlat",
    0x266E: "accidentalNatural",
}

# ---------------------------------------------------------------------------
# LilyPond Emmentaler / Feta glyph name mapping
# ---------------------------------------------------------------------------
EMMENTALER_GLYPH_NAMES: dict[str, str] = {
    "clefs.G": "gClef",
    "clefs.G_change": "gClef",
    "clefs.F": "fClef",
    "clefs.F_change": "fClef",
    "clefs.C": "cClef",
    "accidentals.sharp": "accidentalSharp",
    "accidentals.flat": "accidentalFlat",
    "accidentals.natural": "accidentalNatural",
    "accidentals.doublesharp": "accidentalDoubleSharp",
    "accidentals.flatflat": "accidentalDoubleFlat",
    "noteheads.s0": "noteheadWhole",
    "noteheads.s1": "noteheadHalf",
    "noteheads.s2": "noteheadBlack",
    "rests.0": "restWhole",
    "rests.1": "restHalf",
    "rests.2": "restQuarter",
    "rests.3": "rest8th",
    "rests.4": "rest16th",
    "flags.u3": "flag8thUp",
    "flags.d3": "flag8thDown",
    "flags.u4": "flag16thUp",
    "flags.d4": "flag16thDown",
    "dots.dot": "augmentationDot",
    "timesig.C44": "timeSigCommon",
    "timesig.C22": "timeSigCutCommon",
}

# ---------------------------------------------------------------------------
# Legacy ASCII / MacRoman music fonts (Opus, Maestro, Sonata, Petrucci)
# ---------------------------------------------------------------------------
LEGACY_ASCII_FONTS: dict[str, dict[str, str]] = {
    "opus": {
        "&": "gClef",
        "?": "fClef",
        "B": "cClef",
        "#": "accidentalSharp",
        "b": "accidentalFlat",
        "n": "accidentalNatural",
        "w": "noteheadWhole",
        "h": "noteheadHalf",
        "q": "noteheadBlack",
        "j": "flag8thUp",
        "J": "flag8thDown",
        "k": "flag16thUp",
        "K": "flag16thDown",
        ".": "augmentationDot",
        "c": "timeSigCommon",
        "C": "timeSigCutCommon",
        "Î": "restQuarter",
        "ä": "rest8th",
        "Å": "rest16th",
    },
    "maestro": {
        "&": "gClef",
        "?": "fClef",
        "#": "accidentalSharp",
        "b": "accidentalFlat",
        "n": "accidentalNatural",
        "w": "noteheadWhole",
        "ú": "noteheadHalf",
        "œ": "noteheadBlack",
        "j": "flag8thUp",
        "J": "flag8thDown",
        "k": "flag16thUp",
        "K": "flag16thDown",
        ".": "augmentationDot",
        "c": "timeSigCommon",
        "C": "timeSigCutCommon",
        "Œ": "restQuarter",
        "‰": "rest8th",
        "≈": "rest16th",
    },
    "capella": {
        "A": "gClef",
        "E": "fClef",
        "Q": "accidentalFlat",
        "R": "accidentalNatural",
        "S": "accidentalSharp",
        "J": "restHalf",
        "K": "restQuarter",
        "L": "rest8th",
        ".": "augmentationDot",
        ":": "timeSigCommon",
        ";": "timeSigCutCommon",
        "\xe3": "noteheadWhole",
        "\xe4": "noteheadHalf",
        "\xe5": "noteheadBlack",
        "\xe6": "flag8thUp",
        "\xea": "flag8thDown",
    },
}
# Sonata & Petrucci share the Adobe Sonata legacy layout with Maestro
LEGACY_ASCII_FONTS["sonata"] = LEGACY_ASCII_FONTS["maestro"]
LEGACY_ASCII_FONTS["petrucci"] = LEGACY_ASCII_FONTS["maestro"]
LEGACY_ASCII_FONTS["finale"] = LEGACY_ASCII_FONTS["maestro"]


def lookup_glyph_name(glyph_name: str) -> Optional[GlyphInfo]:
    """Resolve a SMuFL or Emmentaler/Feta glyph name to ``GlyphInfo``."""
    if glyph_name in SMUFL_GLYPHS:
        return SMUFL_GLYPHS[glyph_name]
    mapped = EMMENTALER_GLYPH_NAMES.get(glyph_name)
    if mapped is not None:
        return SMUFL_GLYPHS.get(mapped)
    return None


def lookup_glyph(char: str, font_name: str = "") -> Optional[GlyphInfo]:
    """Resolve a single character and optional PDF font name to ``GlyphInfo``.

    Checks SMuFL PUA / Unicode Musical Symbols codepoints first, then falls
    back to legacy ASCII music-font tables when ``font_name`` matches a known
    legacy font (Opus, Maestro, Sonata, Petrucci, Finale).
    """
    if not char:
        return None
    cp = ord(char[0])
    smufl_name = SMUFL_CODEPOINTS.get(cp)
    if smufl_name is not None:
        return SMUFL_GLYPHS.get(smufl_name)

    low_font = font_name.lower()
    for family, table in LEGACY_ASCII_FONTS.items():
        if family in low_font:
            smufl_name = table.get(char)
            if smufl_name is None and 0xF000 <= cp <= 0xF0FF:
                smufl_name = table.get(chr(cp - 0xF000))
            if smufl_name is not None:
                return SMUFL_GLYPHS.get(smufl_name)
    if 0xF000 <= cp <= 0xF0FF and ("symbol" in low_font):
        smufl_name = LEGACY_ASCII_FONTS["capella"].get(chr(cp - 0xF000))
        if smufl_name is not None:
            return SMUFL_GLYPHS.get(smufl_name)
    return None
