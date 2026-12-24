"""Tests for transposition-invariant modern vs. Gregorian melody matching."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from music_reader.ir import Event, Measure, Pitch, Voice
from music_reader.match import compare_dual_notation, compare_voices
from music_reader.pdfinput import Document
from tests.test_chant import _blank_page, _draw_c_clef, _draw_punctum, _draw_staff


def _voice_from_pitches(specs: list[tuple[str, int, int]]) -> Voice:
    events = [Event(kind="note", pitch=Pitch(step=step, alter=alter, octave=octave), duration=Fraction(1, 4)) for step, alter, octave in specs]
    return Voice(id="1", measures=[Measure(1, events)])


def test_compare_voices_transposed_and_modal():
    v_mod = _voice_from_pitches([("G", 0, 4), ("G", 0, 4), ("B", 0, 4), ("C", 0, 5), ("D", 0, 5)])
    # Transposed down a 4th in C/D Dorian (F natural instead of F# -> modal diatonic match)
    v_ch = _voice_from_pitches([("D", 0, 4), ("D", 0, 4), ("F", 0, 4), ("G", 0, 4), ("A", 0, 4)])
    m = compare_voices(v_mod, v_ch)
    assert m.first_notes == 5 and m.second_notes == 5
    assert m.diatonic_similarity == 1.0
    assert m.semitone_similarity == 0.5  # 2 of 4 intervals match chromatically

    # Exact chromatic transposition (+5 semitones)
    v_ch_exact = _voice_from_pitches([("D", 0, 4), ("D", 0, 4), ("F", 1, 4), ("G", 0, 4), ("A", 0, 4)])
    m2 = compare_voices(v_mod, v_ch_exact)
    assert m2.semitone_similarity == 1.0
    assert m2.diatonic_similarity == 1.0
    assert m2.transposition_semitones == -5


def test_compare_dual_notation_on_mixed_page(tmp_path: Path):
    sp = 16
    img = _blank_page(w=800, h=420)

    # Top staff: 5-line modern treble staff with quarter notes G4, G4, B4, C5, D5, D5
    m_lines = _draw_staff(img, x0=50, x1=750, y0=70, sp=sp, n_lines=5)
    # Treble-like tall clef marker at left (height >= 5*sp so treble clef is confirmed)
    cv2.rectangle(img, (65, int(m_lines[0] - sp)), (88, int(m_lines[4] + sp)), 0, -1)
    # Note positions on 5-line treble: G4=lines[3], B4=lines[2], C5=mid(lines[1],lines[2]), D5=lines[1]
    y_g4 = m_lines[3]
    y_b4 = m_lines[2]
    y_c5 = (m_lines[1] + m_lines[2]) / 2
    y_d5 = m_lines[1]
    for x, y in [(210, y_g4), (280, y_g4), (350, y_b4), (420, y_c5), (490, y_d5), (560, y_d5)]:
        cx, cy = int(round(x)), int(round(y))
        cv2.ellipse(img, (cx, cy), (9, 7), -20, 0, 360, 0, -1)
        cv2.line(img, (cx + 8, cy), (cx + 8, cy - 3 * sp), 0, 2)

    # Bottom staff: 4-line Gregorian chant staff (c4 clef) with G3, G3, B3, C4, D4, D4
    c_lines = _draw_staff(img, x0=50, x1=750, y0=250, sp=sp, n_lines=4)
    _draw_c_clef(img, 65, c_lines[0], sp=sp)
    # With c4 clef: lines[0]=C4, lines[1]=A3, lines[2]=F3, lines[3]=D3;
    # G3 = space between lines[1] and lines[2]; B3 = space between lines[0] and lines[1];
    # C4 = lines[0]; D4 = space above lines[0]
    y_g3_c = (c_lines[1] + c_lines[2]) / 2
    y_b3_c = (c_lines[0] + c_lines[1]) / 2
    y_c4_c = c_lines[0]
    y_d4_c = c_lines[0] - 0.5 * sp
    for x, y in [(210, y_g3_c), (280, y_g3_c), (350, y_b3_c), (420, y_c4_c), (490, y_d4_c), (560, y_d4_c)]:
        _draw_punctum(img, x, y, sp=sp)

    png_path = tmp_path / "dual_notation.png"
    cv2.imwrite(str(png_path), img)
    match = compare_dual_notation(Document(png_path))
    assert match.first_notes == 6
    assert match.second_notes == 6
    assert match.diatonic_similarity == 1.0
