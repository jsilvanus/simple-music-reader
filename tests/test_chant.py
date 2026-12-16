"""Synthetic tests for Gregorian chant 4-line staff and square-note recognition."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from music_reader.assemble import CLEF_BASE, build_voice
from music_reader.backends import RecognitionOptions
from music_reader.backends.classical import ClassicalBackend
from music_reader.cv import chant as cvchant
from music_reader.cv import staff as cvstaff
from music_reader.cv import symbols as cvsym
from music_reader.ir import KeySignature, Measure, Pitch, Score, Voice
from music_reader.pdfinput import Document
from music_reader.validate import validate


def _blank_page(w: int = 900, h: int = 240) -> np.ndarray:
    """White-paper grayscale page (255 = paper, 0 = ink)."""
    return np.full((h, w), 255, dtype=np.uint8)


def _draw_staff(img: np.ndarray, x0: int = 60, x1: int = 840, y0: int = 70, sp: int = 16, n_lines: int = 4, thickness: int = 2) -> list[float]:
    lines = [float(y0 + i * sp) for i in range(n_lines)]
    for y in lines:
        yi = int(round(y))
        cv2.line(img, (x0, yi), (x1, yi), 0, thickness)
    return lines


def _draw_c_clef(img: np.ndarray, x: int, y_center: float, sp: int = 16) -> None:
    """Draw a Gregorian C (Do) clef centered on y_center."""
    yc = int(round(y_center))
    h_half = int(round(0.75 * sp))
    w = int(round(0.75 * sp))
    arm_h = max(3, int(round(0.32 * sp)))
    stem_w = max(3, int(round(0.22 * sp)))
    # Left vertical spine
    cv2.rectangle(img, (x, yc - h_half), (x + stem_w, yc + h_half), 0, -1)
    # Top and bottom arms
    cv2.rectangle(img, (x, yc - h_half), (x + w, yc - h_half + arm_h), 0, -1)
    cv2.rectangle(img, (x, yc + h_half - arm_h), (x + w, yc + h_half), 0, -1)


def _draw_f_clef(img: np.ndarray, x: int, y_center: float, sp: int = 16) -> None:
    """Draw a Gregorian F (Fa) clef centered on y_center."""
    yc = int(round(y_center))
    sq = max(6, int(round(0.55 * sp)))
    # Left punctum
    cv2.rectangle(img, (x, yc - sq // 2), (x + sq, yc + sq // 2), 0, -1)
    # Right C-clef-like pair of arms
    _draw_c_clef(img, x + sq + max(2, int(0.2 * sp)), y_center, sp)


def _draw_punctum(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    r = max(4, int(round(0.38 * sp)))
    yc = int(round(cy))
    cv2.rectangle(img, (cx - r, yc - r), (cx + r, yc + r), 0, -1)


def _draw_virga(img: np.ndarray, cx: int, cy: float, sp: int = 16, stem_down: bool = True) -> None:
    _draw_punctum(img, cx, cy, sp)
    r = max(4, int(round(0.38 * sp)))
    yc = int(round(cy))
    stem_len = int(round(1.4 * sp))
    sx = cx + r - 1
    if stem_down:
        cv2.line(img, (sx, yc - r), (sx, yc + r + stem_len), 0, 2)
    else:
        cv2.line(img, (sx, yc - r - stem_len), (sx, yc + r), 0, 2)


def _draw_podatus(img: np.ndarray, cx: int, cy_low: float, cy_high: float, sp: int = 16) -> None:
    _draw_punctum(img, cx, cy_low, sp)
    _draw_punctum(img, cx, cy_high, sp)
    r = max(4, int(round(0.38 * sp)))
    cv2.line(img, (cx + r - 1, int(round(cy_high))), (cx + r - 1, int(round(cy_low))), 0, 2)


def _draw_clivis(img: np.ndarray, cx: int, cy_high: float, cy_low: float, sp: int = 16) -> None:
    r = max(4, int(round(0.38 * sp)))
    x1 = cx
    x2 = cx + 2 * r + 2
    _draw_punctum(img, x1, cy_high, sp)
    _draw_punctum(img, x2, cy_low, sp)
    # Left tail descending from upper head + connector
    cv2.line(img, (x1 - r, int(round(cy_high))), (x1 - r, int(round(cy_high + 1.2 * sp))), 0, 2)
    cv2.line(img, (x1 + r, int(round(cy_high))), (x2 - r, int(round(cy_low))), 0, 2)


def _draw_diamond(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    r = max(5, int(round(0.48 * sp)))
    yc = int(round(cy))
    pts = np.array([[cx, yc - r], [cx + r, yc], [cx, yc + r], [cx - r, yc]], dtype=np.int32)
    cv2.fillPoly(img, [pts], 0)


def _draw_dot(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    r = max(2, int(round(0.18 * sp)))
    cv2.circle(img, (cx, int(round(cy))), r, 0, -1)


def _draw_episema(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    hw = max(4, int(round(0.45 * sp)))
    cv2.line(img, (cx - hw, int(round(cy))), (cx + hw, int(round(cy))), 0, 2)


def _draw_flat(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    yc = int(round(cy))
    stem_top = yc - int(round(1.7 * sp))
    stem_bot = yc + int(round(0.6 * sp))
    sx = cx - int(round(0.25 * sp))
    cv2.line(img, (sx, stem_top), (sx, stem_bot), 0, 2)
    rx, ry = int(round(0.35 * sp)), int(round(0.38 * sp))
    by = yc + int(round(0.15 * sp))
    cv2.ellipse(img, (sx + 1, by), (rx, ry), 0, -90, 90, 0, 2)


def _draw_natural(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    yc = int(round(cy))
    hw = max(3, int(round(0.25 * sp)))
    cv2.line(img, (cx - hw, yc - int(round(1.1 * sp))), (cx - hw, yc + int(round(0.4 * sp))), 0, 2)
    cv2.line(img, (cx + hw, yc - int(round(0.4 * sp))), (cx + hw, yc + int(round(1.1 * sp))), 0, 2)
    cv2.line(img, (cx - hw, yc - int(round(0.25 * sp))), (cx + hw, yc - int(round(0.35 * sp))), 0, 2)
    cv2.line(img, (cx - hw, yc + int(round(0.35 * sp))), (cx + hw, yc + int(round(0.25 * sp))), 0, 2)


def _draw_custos(img: np.ndarray, cx: int, cy: float, sp: int = 16) -> None:
    r = max(3, int(round(0.28 * sp)))
    yc = int(round(cy))
    cv2.rectangle(img, (cx - r, yc - r), (cx + r, yc + r), 0, -1)
    cv2.line(img, (cx + r, yc), (cx + r, yc - int(round(1.4 * sp))), 0, 2)


def _prep_staff(img: np.ndarray, line_count: int | None = 4):
    bw = cvstaff.binarize(img)
    staves, mask = cvstaff.detect_staves(bw, line_count=line_count)
    res = cvstaff.remove_staff_lines(bw, staves, mask)
    res, ledgers = cvstaff.remove_ledger_lines(res, staves)
    return staves, res, ledgers


# ---------------------------------------------------------------------------
# Phase 1 tests: 4-line staff detection, auto mode, CLEF_BASE, validation
# ---------------------------------------------------------------------------


def test_detect_4line_and_5line_staves_auto():
    # 4-line staff in auto mode
    img4 = _blank_page()
    _draw_staff(img4, n_lines=4, sp=16)
    staves4, _ = cvstaff.detect_staves(cvstaff.binarize(img4), line_count=None)
    assert len(staves4) == 1
    assert staves4[0].n_lines == 4
    assert len(staves4[0].lines) == 4
    assert staves4[0].position(staves4[0].bottom) == pytest.approx(0.0)
    assert staves4[0].position(staves4[0].top) == pytest.approx(6.0)

    # 5-line staff in auto mode must NOT be misdetected as 4-line
    img5 = _blank_page()
    _draw_staff(img5, n_lines=5, sp=16)
    staves5, _ = cvstaff.detect_staves(cvstaff.binarize(img5), line_count=None)
    assert len(staves5) == 1
    assert staves5[0].n_lines == 5
    assert len(staves5[0].lines) == 5
    assert staves5[0].position(staves5[0].top) == pytest.approx(8.0)


@pytest.mark.parametrize(
    "clef,pos,expected",
    [
        ("c1", 0, "C4"),
        ("c2", 2, "C4"),
        ("c3", 4, "C4"),
        ("c4", 6, "C4"),
        ("c4", 4, "A3"),
        ("f1", 0, "F3"),
        ("f2", 2, "F3"),
        ("f3", 4, "F3"),
        ("f4", 6, "F3"),
        ("f3", 6, "A3"),
    ],
)
def test_clef_base_pitches(clef: str, pos: int, expected: str):
    d = CLEF_BASE[clef] + pos
    assert str(Pitch.from_diatonic(d)) == expected


def test_validate_skips_no_meter_for_chant():
    m = Measure(0, events=[])
    v = Voice("1", "melody", [m])
    chant_score = Score(voices=[v], notation="chant", meter=None)
    diags_chant = validate(chant_score)
    assert all(d.code != "NO_METER" for d in diags_chant)

    modern_score = Score(voices=[v], notation="modern", meter=None)
    diags_modern = validate(modern_score)
    assert any(d.code == "NO_METER" for d in diags_modern)


# ---------------------------------------------------------------------------
# Phase 2 tests: clefs, custos, neumes, modifiers, divisiones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("line_idx,expected_clef", [(0, "c4"), (1, "c3"), (2, "c2"), (3, "c1")])
def test_c_clefs_all_lines(line_idx: int, expected_clef: str):
    img = _blank_page()
    lines = _draw_staff(img, n_lines=4, sp=16)
    _draw_c_clef(img, 85, lines[line_idx], sp=16)
    _draw_punctum(img, 160, lines[line_idx], sp=16)

    staves, res, ledgers = _prep_staff(img)
    assert len(staves) == 1
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)
    assert sr.clef == expected_clef
    assert sr.clef_confirmed is True

    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    assert len(notes) == 1
    assert str(notes[0].pitch) == "C4"


@pytest.mark.parametrize("line_idx,expected_clef", [(0, "f4"), (1, "f3"), (2, "f2"), (3, "f1")])
def test_f_clefs_all_lines(line_idx: int, expected_clef: str):
    img = _blank_page()
    lines = _draw_staff(img, n_lines=4, sp=16)
    _draw_f_clef(img, 85, lines[line_idx], sp=16)
    _draw_punctum(img, 175, lines[line_idx], sp=16)

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)
    assert sr.clef == expected_clef
    assert sr.clef_confirmed is True

    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    assert len(notes) == 1
    assert str(notes[0].pitch) == "F3"


def test_mid_system_clef_change_and_custos_excluded():
    img = _blank_page()
    lines = _draw_staff(img, x0=60, x1=760, n_lines=4, sp=16)
    # Header c4 (top line = C4)
    _draw_c_clef(img, 85, lines[0], sp=16)
    # Punctum on top line -> C4
    _draw_punctum(img, 160, lines[0], sp=16)
    # Mid-system clef change to c3 (2nd line from top = C4)
    _draw_c_clef(img, 240, lines[1], sp=16)
    # Punctum on top line -> now E4
    _draw_punctum(img, 320, lines[0], sp=16)
    # Finalis double bar
    cv2.line(img, (680, int(lines[0])), (680, int(lines[3])), 0, 2)
    cv2.line(img, (690, int(lines[0])), (690, int(lines[3])), 0, 2)
    # Custos at right end of staff
    _draw_custos(img, 735, lines[2], sp=16)

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)

    assert sr.clef == "c4"
    assert any(it.kind == "clef_change" and it.clef == "c3" for it in sr.items)
    assert any(m["kind"] == "custos" for m in sr.marks)

    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    # Custos is excluded, so only the 2 puncta remain
    assert [str(n.pitch) for n in notes] == ["C4", "E4"]


def test_neumes_mora_episema_accidentals_and_divisiones():
    img = _blank_page(w=1100, h=240)
    lines = _draw_staff(img, x0=60, x1=1040, n_lines=4, sp=16)
    sp = 16
    # Header c4 (lines[0] = C4, lines[1] = A3, lines[2] = F3, lines[3] = D3)
    _draw_c_clef(img, 80, lines[0], sp=sp)

    # 1. Punctum on C4 with mora dot -> duration 1/4
    _draw_punctum(img, 150, lines[0], sp=sp)
    _draw_dot(img, 170, lines[0] - 4, sp=sp)

    # 2. Virga on A3 with horizontal episema above -> duration 1/8
    _draw_virga(img, 220, lines[1], sp=sp)
    _draw_episema(img, 220, lines[1] - 12, sp=sp)

    # 3. Minima divisio (top line only) - does NOT close measure
    cv2.line(img, (265, int(lines[0] - 8)), (265, int(lines[0] + 10)), 0, 2)

    # 4. Podatus: lower F3 (lines[2]), upper A3 (lines[1]) -> F3 then A3
    _draw_podatus(img, 315, lines[2], lines[1], sp=sp)

    # 5. Minor divisio (middle lines 1..2) - does NOT close measure
    cv2.line(img, (365, int(lines[1] - 4)), (365, int(lines[2] + 4)), 0, 2)

    # 6. Clivis: upper C4 (lines[0]), lower A3 (lines[1]) -> C4 then A3
    _draw_clivis(img, 415, lines[0], lines[1], sp=sp)

    # 7. Major divisio (full staff) - CLOSES measure 0
    cv2.line(img, (485, int(lines[0])), (485, int(lines[3])), 0, 2)

    # 8. Climacus (3 descending diamonds): C4, B3, A3
    _draw_diamond(img, 540, lines[0], sp=sp)
    _draw_diamond(img, 575, (lines[0] + lines[1]) / 2, sp=sp)
    _draw_diamond(img, 610, lines[1], sp=sp)

    # 9. Flat on B3 (space between lines[0] and lines[1]) + punctum on B3 -> Bb3
    b3_y = (lines[0] + lines[1]) / 2
    _draw_flat(img, 665, b3_y, sp=sp)
    _draw_punctum(img, 700, b3_y, sp=sp)

    # 10. Natural on B3 + punctum on B3 -> B3
    _draw_natural(img, 755, b3_y, sp=sp)
    _draw_punctum(img, 790, b3_y, sp=sp)

    # 11. Finalis (double bar) - CLOSES measure 1
    cv2.line(img, (855, int(lines[0])), (855, int(lines[3])), 0, 2)
    cv2.line(img, (867, int(lines[0])), (867, int(lines[3])), 0, 2)

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)

    bars = [it for it in sr.items if it.kind == "bar"]
    assert [b.bar_kind for b in bars] == ["minima", "minor", "major", "finalis"]
    assert any(m["kind"] == "episema" for m in sr.marks)

    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    assert len(voice.measures) == 2
    assert voice.measures[0].divisio == "major"
    assert voice.measures[1].divisio == "finalis"

    m0_notes = voice.measures[0].events
    assert [str(e.pitch) for e in m0_notes] == ["C4", "A3", "F3", "A3", "C4", "A3"]
    assert m0_notes[0].duration == Fraction(1, 4)  # mora dot doubled 1/8 -> 1/4
    assert m0_notes[0].dots == 1
    assert all(e.duration == Fraction(1, 8) for e in m0_notes[1:])

    m1_notes = voice.measures[1].events
    assert [str(e.pitch) for e in m1_notes] == ["C4", "B3", "A3", "Bb3", "B3"]


def test_classical_backend_auto_detects_chant_png(tmp_path: Path):
    img = _blank_page(w=700, h=220)
    lines = _draw_staff(img, x0=50, x1=650, n_lines=4, sp=16)
    _draw_c_clef(img, 80, lines[0], sp=16)
    _draw_punctum(img, 160, lines[0], sp=16)
    _draw_punctum(img, 220, lines[1], sp=16)
    cv2.line(img, (320, int(lines[0])), (320, int(lines[3])), 0, 2)

    png_path = tmp_path / "chant_sample.png"
    cv2.imwrite(str(png_path), img)

    result = ClassicalBackend().recognize(Document(png_path), RecognitionOptions(notation="auto"))
    score = result.score
    assert score.notation == "chant"
    assert score.meter is None
    assert all(d.code != "NO_METER" for d in score.diagnostics)
    assert score.melody is not None
    assert [str(e.pitch) for e in score.melody.events()] == ["C4", "A3"]
