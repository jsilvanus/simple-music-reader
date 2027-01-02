"""Gregorian GABC exporter (compatible with GregorioTeX, GregoBase, and Exsurge).

Works purely from the Music IR; knows nothing about recognition.
"""
from __future__ import annotations

import re

from ..ir import Event, Pitch, Score, Voice

_GABC_LETTERS = "abcdefghijklm"  # a=-3 .. d=0 (line 1) .. j=6 (line 4) .. m=9
_GABC_CLEF_BASE: dict[str, int] = {
    "c1": 28,  # C4 on line 1
    "c2": 26,  # C4 on line 2
    "c3": 24,  # C4 on line 3
    "c4": 22,  # C4 on line 4
    "f1": 24,  # F3 on line 1
    "f2": 22,  # F3 on line 2
    "f3": 20,  # F3 on line 3
    "f4": 18,  # F3 on line 4
}
_PREFERRED_CLEFS = ("c4", "c3", "c2", "c1", "f3", "f4")
_DIVISIO_TOKEN = {
    "minima": ",",
    "minor": ";",
    "major": ":",
    "finalis": "::",
}


_NATURAL_SEMITONES = (0, 2, 4, 5, 7, 9, 11)


def _diatonic_transposition_to_c(fifths: int) -> tuple[int, int]:
    """Return ``(delta_diatonic, delta_semitones)`` to transpose a key of ``fifths`` to 0 sharps/flats.

    Native Gregorian keys (``fifths in (0, -1)``) return ``(0, 0)`` untouched.
    """
    if fifths in (0, -1):
        return 0, 0
    k = -fifths
    d = k * 4
    s = k * 7
    while d > 3:
        d -= 7
        s -= 12
    while d < -3:
        d += 7
        s += 12
    return d, s


def _transpose_pitch(p: Pitch, delta_diatonic: int, delta_semitones: int) -> Pitch:
    if delta_diatonic == 0 and delta_semitones == 0:
        return p
    d_new = p.diatonic + delta_diatonic
    midi_new = p.midi + delta_semitones
    octave = d_new // 7
    step_idx = d_new % 7
    natural_midi = (octave + 1) * 12 + _NATURAL_SEMITONES[step_idx]
    alter_new = midi_new - natural_midi
    return Pitch.from_diatonic(d_new, alter_new)


def _choose_clef_and_shift(
    voice: Voice | None,
    initial_clef: str | None,
    delta_diatonic: int = 0,
) -> tuple[str, int]:
    """Return ``(gabc_clef, octave_shift_diatonic)`` for a voice.

    If ``initial_clef`` is already a 4-line Gregorian clef (``c1..c4``, ``f1..f4``),
    it is preserved with zero octave shift. Otherwise (e.g. a 5-line treble/bass
    melody), pick a Gregorian clef and optional octave shift so pitches sit inside
    the 4-line GABC range ``a..m``.
    """
    if initial_clef in _GABC_CLEF_BASE:
        return initial_clef, 0
    if voice is None:
        return "c4", 0
    diatonics = [
        e.pitch.diatonic + delta_diatonic
        for e in voice.events()
        if e.kind == "note" and e.pitch is not None
    ]
    if not diatonics:
        return "c4", 0

    best_clef = "c4"
    best_shift = 0
    best_score = float("inf")
    # Try octave shifts 0, -1, +1 so high treble melodies fit cleanly on a c-clef.
    for oct_shift in (0, -7, 7, -14):
        shifted = [d + oct_shift for d in diatonics]
        for clef in _PREFERRED_CLEFS:
            base = _GABC_CLEF_BASE[clef]
            oob = sum(1 for d in shifted if not (-3 <= d - base <= 9))
            # Prefer pitches centered near the middle of the 4-line staff (pos ~ 3)
            center_dist = sum(abs((d - base) - 3.0) for d in shifted) / len(shifted)
            score = oob * 100.0 + abs(oct_shift) * 0.5 + center_dist
            if score < best_score:
                best_score = score
                best_clef = clef
                best_shift = oct_shift
    return best_clef, best_shift


def _clef_token(clef: str, key_b_flat: bool) -> str:
    if key_b_flat and len(clef) == 2:
        return f"{clef[0]}b{clef[1]}"
    return clef


def _pitch_to_gabc_letter(p: Pitch, clef: str, diatonic_shift: int = 0) -> str:
    base = _GABC_CLEF_BASE[clef]
    pos = (p.diatonic + diatonic_shift) - base
    # Clamp safely into a..m if an extreme ledger note exceeds 2 ledger spaces
    idx = max(0, min(len(_GABC_LETTERS) - 1, pos + 3))
    return _GABC_LETTERS[idx]


def _sanitize_header(text: str) -> str:
    return re.sub(r"[;\r\n]+", " ", text).strip()


def _sanitize_lyric(text: str) -> str:
    # Parentheses delimit GABC neumes; replace any stray parens in lyrics
    return text.replace("(", "[").replace(")", "]").strip()


def _note_gabc(
    e: Event,
    clef: str,
    diatonic_shift: int,
    key_b_flat: bool,
    active_acc: dict[int, int],
    *,
    transpose_d: int = 0,
    transpose_s: int = 0,
) -> str:
    assert e.pitch is not None
    p = _transpose_pitch(e.pitch, transpose_d, transpose_s)
    d = p.diatonic + diatonic_shift
    letter = _pitch_to_gabc_letter(p, clef, diatonic_shift)
    in_force = active_acc.get(d, -1 if (key_b_flat and d % 7 == 6) else 0)

    prefix = ""
    if p.alter != in_force:
        if p.alter == -1:
            prefix = f"{letter}x"
        elif p.alter == 0:
            prefix = f"{letter}y"
        elif p.alter == 1:
            prefix = f"{letter}#"
        active_acc[d] = p.alter

    dot = "." if e.dots >= 1 else ""
    return f"{prefix}{letter}{dot}"


def export_gabc(score: Score, title: str | None = None, verse: int = 0) -> str:
    """Export ``score.melody`` to Gregorio / Exsurge GABC text.

    Parameters
    ----------
    score:
        Recognized ``Score`` IR.
    title:
        Optional title for the ``name:`` header field.
    verse:
        0-based lyric verse index to attach (default ``0`` = first lyric line).
    """
    name = _sanitize_header(title or score.metadata.get("title") or "Untitled")
    lines = [f"name: {name};", "%%"]
    for d in score.diagnostics:
        if d.severity == "error":
            lines.append(f"% {d}")

    voice = score.melody
    if voice is None or not voice.measures:
        lines.append("(c4)")
        return "\n".join(lines) + "\n"

    # Determine initial clef from the first measure or first 4-line staff in PageInfo.
    init_clef = next((m.clef for m in voice.measures if m.clef), None)
    if init_clef is None:
        for pg in score.pages:
            for sys in pg.systems:
                for st in sys.staves:
                    if st.clef in _GABC_CLEF_BASE:
                        init_clef = st.clef
                        break
                if init_clef:
                    break
            if init_clef:
                break

    # For modern 5-line scores in sharp or multi-flat keys, transpose to Gregorian diatonic
    # notation (0 sharps/flats) so key-signature sharps do not clutter neumes with medieval
    # diagonal '#' glyphs while preserving exact melodic intervals and chromatic accidentals.
    is_native_chant = score.notation == "chant" or init_clef in _GABC_CLEF_BASE
    transpose_d, transpose_s = (
        (0, 0) if is_native_chant else _diatonic_transposition_to_c(score.key.fifths)
    )
    clef, shift = _choose_clef_and_shift(voice, init_clef, delta_diatonic=transpose_d)
    key_b_flat = (score.key.fifths == -1) if (transpose_d == 0 and transpose_s == 0) else False
    active_acc: dict[int, int] = {}

    # Check if the melody has any usable lyric syllables on the requested verse.
    has_lyrics = any(
        e.kind == "note"
        and verse < len(e.lyrics)
        and e.lyrics[verse] not in ("", "*", "_")
        for e in voice.events()
    )

    tokens: list[str] = [f"({_clef_token(clef, key_b_flat)})"]

    # Syllable assembly buffer for lyrical chant:
    # A syllable starts on a note with non-empty lyric (not "*" / "_") and absorbs
    # subsequent melisma notes until the next syllable or divisio.
    cur_text = ""
    cur_neumes: list[str] = []
    cur_hyphen = False  # True if syllable ended with "-" (joins next syllable with no space)

    def flush_syllable(force_space: bool = False) -> None:
        nonlocal cur_text, cur_neumes, cur_hyphen
        if not cur_neumes and not cur_text:
            return
        chunk = f"{cur_text}({''.join(cur_neumes)})"
        if tokens and not tokens[-1].endswith("\x00"):
            tokens.append(" " + chunk)
        else:
            if tokens and tokens[-1].endswith("\x00"):
                tokens[-1] = tokens[-1][:-1]
            tokens.append(chunk)
        if cur_hyphen and not force_space:
            # Sentinel marking no space before the immediately following syllable
            tokens[-1] += "\x00"
        cur_text = ""
        cur_neumes = []
        cur_hyphen = False

    n_measures = len(voice.measures)
    for mi, m in enumerate(voice.measures):
        if m.clef in _GABC_CLEF_BASE and m.clef != clef:
            flush_syllable(force_space=True)
            clef = m.clef
            shift = 0
            active_acc.clear()
            tokens.append(f" ({_clef_token(clef, key_b_flat)})")
        if m.key_fifths is not None:
            if is_native_chant:
                new_b_flat = m.key_fifths == -1
                if new_b_flat != key_b_flat:
                    flush_syllable(force_space=True)
                    key_b_flat = new_b_flat
                    active_acc.clear()
                    tokens.append(f" ({_clef_token(clef, key_b_flat)})")
            else:
                new_td, new_ts = _diatonic_transposition_to_c(m.key_fifths)
                new_b_flat = (m.key_fifths == -1) if (new_td == 0 and new_ts == 0) else False
                if (new_td, new_ts) != (transpose_d, transpose_s) or new_b_flat != key_b_flat:
                    flush_syllable(force_space=True)
                    transpose_d, transpose_s = new_td, new_ts
                    key_b_flat = new_b_flat
                    active_acc.clear()
                    tokens.append(f" ({_clef_token(clef, key_b_flat)})")

        for e in m.events:
            if e.kind != "note" or e.pitch is None:
                continue
            g = _note_gabc(
                e,
                clef,
                shift,
                key_b_flat,
                active_acc,
                transpose_d=transpose_d,
                transpose_s=transpose_s,
            )
            if not has_lyrics:
                tokens.append(f" ({g})")
                continue

            raw_syl = e.lyrics[verse] if verse < len(e.lyrics) else ""
            if raw_syl and raw_syl not in ("*", "_"):
                flush_syllable()
                clean = _sanitize_lyric(raw_syl)
                if clean.endswith("-") and len(clean) > 1:
                    cur_text = clean[:-1]
                    cur_hyphen = True
                else:
                    cur_text = clean
                    cur_hyphen = False
                cur_neumes = [g]
            else:
                if cur_neumes or cur_text:
                    cur_neumes.append(g)
                else:
                    # Leading notes before first recognized syllable
                    tokens.append(f" ({g})")

        flush_syllable(force_space=True)

        # Emit divisio at the end of the measure/phrase
        is_last = mi == n_measures - 1
        div = m.divisio
        if div is None:
            div = "finalis" if is_last else "major"
        div_tok = _DIVISIO_TOKEN.get(div, ":")
        if div in ("minor", "major", "finalis"):
            active_acc.clear()
        tokens.append(f" ({div_tok})")

    # Strip any trailing no-space sentinel and format neatly into wrapped lines (~88 chars)
    body = "".join(t.replace("\x00", "") for t in tokens).strip()
    wrapped: list[str] = []
    cur_line = ""
    for piece in body.split(" "):
        if not piece:
            continue
        if cur_line and len(cur_line) + 1 + len(piece) > 88:
            wrapped.append(cur_line)
            cur_line = piece
        else:
            cur_line = f"{cur_line} {piece}" if cur_line else piece
    if cur_line:
        wrapped.append(cur_line)

    lines.extend(wrapped)
    return "\n".join(lines) + "\n"
