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


def test_split_fa_clef_with_descending_stem():
    sp = 16
    img = _blank_page(w=400, h=200)
    lines = _draw_staff(img, x0=30, x1=370, n_lines=4, sp=sp)
    # f3 clef: square on line 3 (lines[1]) with descending stem + two squares on the right
    y3 = int(round(lines[1]))
    _draw_punctum(img, 70, y3, sp=sp)
    cv2.line(img, (75, y3), (75, y3 + 2 * sp), 0, 2)
    r_dot = max(3, int(round(0.22 * sp)))
    cv2.rectangle(img, (90 - r_dot, y3 - sp // 2 - r_dot), (90 + r_dot, y3 - sp // 2 + r_dot), 0, -1)
    cv2.rectangle(img, (90 - r_dot, y3 + sp // 2 - r_dot), (90 + r_dot, y3 + sp // 2 + r_dot), 0, -1)
    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)
    assert sr.clef == "f3"
    assert sr.clef_confirmed is True


def test_porrectus_and_liquescent_heads():
    sp = 16.0
    # 1. Porrectus: thick diagonal descending band + ascending stem to final note
    m = np.zeros((32, 36), dtype=bool)
    for x in range(22):
        y = int(round(4 + 0.65 * x))
        m[y : y + 7, x] = True
    m[6:25, 22:25] = True  # ascending vertical connector
    m[4:13, 24:34] = True  # final square head
    comp_p = cvsym.Comp(1, 100, 50, 136, 82, int(m.sum()), m)
    heads_p = cvchant.find_chant_heads(comp_p, sp)
    assert len(heads_p) == 3
    assert [kind for _, kind in heads_p] == ["porrectus", "porrectus", "porrectus"]
    assert heads_p[0][0].cy < heads_p[1][0].cy and heads_p[2][0].cy < heads_p[1][0].cy

    # 2. Liquescent ("niekku") smaller square notehead (~0.38 * sp)
    ml = np.ones((6, 6), dtype=bool)
    comp_l = cvsym.Comp(2, 160, 60, 166, 66, 36, ml)
    heads_l = cvchant.find_chant_heads(comp_l, sp)
    assert len(heads_l) == 1


def test_divisio_rejects_psalm_tone_bracket():
    from types import SimpleNamespace as NS

    sp = 16.0
    staff = NS(spacing=sp, top=70.0, bottom=118.0, height=48.0, lines=[70.0, 86.0, 102.0, 118.0])
    # Left bracket '[': 2px vertical spine + 6px top/bottom horizontal serifs
    m = np.zeros((48, 6), dtype=bool)
    m[:, 0:2] = True
    m[0:2, 0:6] = True
    m[46:48, 0:6] = True
    bracket = cvsym.Comp(1, 100, 70, 106, 118, int(m.sum()), m)
    assert cvchant.classify_divisio(bracket, staff, sp) is None


def test_psalm_tone_hollow_reciting_tone_and_custos(tmp_path: Path):
    sp = 16
    img = _blank_page(w=600, h=220)
    lines = _draw_staff(img, x0=40, x1=560, n_lines=4, sp=sp)
    _draw_c_clef(img, 65, lines[0], sp=sp)
    # Filled punctum on lines[1] (A3)
    _draw_punctum(img, 140, lines[1], sp=sp)
    # Hollow square reciting tone (tenor) in space between lines[0] and lines[1] (B3)
    y_b3 = int(round((lines[0] + lines[1]) / 2))
    cv2.rectangle(img, (210, y_b3 - 6), (226, y_b3 + 6), 0, 2)
    # Another filled punctum on lines[0] (C4)
    _draw_punctum(img, 300, lines[0], sp=sp)
    # Trailing custos at right end of staff (no finalis)
    _draw_punctum(img, 548, lines[1], sp=sp)
    cv2.line(img, (554, int(round(lines[1]))), (554, int(round(lines[1] + 1.1 * sp))), 0, 2)

    png_path = tmp_path / "psalm_tone.png"
    cv2.imwrite(str(png_path), img)
    result = ClassicalBackend().recognize(Document(png_path), RecognitionOptions(notation="chant"))
    notes = [e for e in result.score.melody.events() if e.kind == "note"]
    assert [str(n.pitch) for n in notes] == ["A3", "B3", "C4"]
    assert notes[1].duration == Fraction(1, 4)  # hollow reciting tone gets CHANT_MORA


def test_touching_climacus_diamonds_and_parenthesized_minima():
    from types import SimpleNamespace as NS

    sp = 16.0
    # 1. Two touching descending diamond heads (climacus)
    img = np.full((60, 60), 255, dtype=np.uint8)
    _draw_diamond(img, 20, 20, sp=sp)
    _draw_diamond(img, 31, 31, sp=sp)
    bw = img < 128
    comp = cvsym.Comp(1, 100, 70, 160, 130, int(bw.sum()), bw)
    heads = cvchant.find_chant_heads(comp, sp)
    assert len(heads) == 2
    assert heads[0][0].cy < heads[1][0].cy

    # 2. Curved parenthesis '(' beside a minima barline is not classified as minima
    staff = NS(spacing=sp, top=70.0, bottom=118.0, height=48.0, lines=[70.0, 86.0, 102.0, 118.0])
    pm = np.zeros((16, 5), dtype=bool)
    pm[0:2, 3:5] = True
    pm[2:4, 1:3] = True
    pm[4:12, 0:2] = True
    pm[12:14, 1:3] = True
    pm[14:16, 3:5] = True
    paren = cvsym.Comp(2, 100, 62, 105, 78, int(pm.sum()), pm)
    assert cvchant.classify_divisio(paren, staff, sp) is None


def test_detect_staves_chant_handles_segmented_staff_lines():
    img = _blank_page(w=1200, h=200)
    lines = _draw_staff(img, x0=200, x1=950, n_lines=4, sp=16)
    # Break staff lines with 2px whiteout gaps every 110px (< 0.12 * w = 144px)
    for gx in range(300, 900, 110):
        img[:, gx : gx + 2] = 255
    bw = cvstaff.binarize(img)
    staves, _ = cvstaff.detect_staves(bw, line_count=4)
    assert len(staves) == 1
    assert len(staves[0].lines) == 4


def test_chant_small_square_punctum_not_eaten_as_mora_dot_and_virga_not_flat():
    img = _blank_page(w=600, h=200)
    lines = _draw_staff(img, x0=60, x1=540, n_lines=4, sp=16)
    _draw_c_clef(img, 80, lines[0], sp=16)
    # Small square punctum (~0.50 sp, area/sp^2 ~ 0.25 > 0.18) on A3 (lines[1])
    cv2.rectangle(img, (150, int(lines[1]) - 4), (158, int(lines[1]) + 4), 0, -1)
    # Solid-headed stem-up virga on C4 (lines[0]) that might resemble a flat's silhouette
    cv2.rectangle(img, (220, int(lines[0]) + 10), (228, int(lines[0]) + 18), 0, -1)
    cv2.line(img, (221, int(lines[0]) - 10), (221, int(lines[0]) + 16), 0, 2)

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)
    notes = [it for it in sr.items if it.kind == "note"]
    assert len(notes) == 2
    assert not any(it.accidental == "b" for it in notes)


def test_try_split_fa_clef_rejects_wide_punctum_plus_neume():
    from types import SimpleNamespace as NS

    sp = 16.0
    staff = NS(spacing=sp, top=70.0, bottom=118.0, height=48.0, lines=[70.0, 86.0, 102.0, 118.0])
    c0 = cvsym.Comp(1, 300, 82, 308, 90, 64, np.ones((8, 8), bool))
    # Wide 2-note neume (w = 0.9*sp > 0.75*sp) with top/bottom blobs
    m1 = np.zeros((24, 15), dtype=bool)
    m1[0:8, :] = True
    m1[16:24, :] = True
    c1 = cvsym.Comp(2, 314, 78, 329, 102, int(m1.sum()), m1)
    assert cvchant._try_split_fa_clef([c0, c1], 0, staff, sp) is None


def test_detect_staves_auto_finds_segmented_4line_chant_staff():
    img = _blank_page(w=1200, h=320)
    # Top 5-line modern staff (sp=10)
    _draw_staff(img, x0=100, x1=1100, y0=40, sp=10, n_lines=5, thickness=1)
    # Bottom segmented 4-line chant staff (sp=16) with 2px whiteout gaps every 110px
    _draw_staff(img, x0=250, x1=950, y0=200, sp=16, n_lines=4, thickness=1)
    for gx in range(340, 900, 110):
        img[190:260, gx : gx + 2] = 255
    bw = cvstaff.binarize(img)
    staves, _ = cvstaff.detect_staves(bw, line_count=None)
    assert [s.n_lines for s in staves] == [5, 4]


def test_chant_grazed_and_split_do_clef():
    sp = 16
    # 1. C-clef whose left spine is slightly grazed by a staff line (spine_run ~ 0.56*h, left_cov >= 0.85)
    img1 = _blank_page(w=400, h=200)
    lines1 = _draw_staff(img1, x0=40, x1=360, n_lines=4, sp=sp)
    _draw_c_clef(img1, 40, lines1[1], sp=sp)
    staves1, res1, ledgers1 = _prep_staff(img1)
    comps1 = cvsym.extract_components(res1, staves1[0].spacing)
    # Nick 2px on the far-left spine at mid-height
    for c in comps1:
        if c.x0 <= staves1[0].x0 + sp and c.h >= 1.2 * sp:
            c.mask[c.h // 2 - 1 : c.h // 2 + 1, 0] = False
    sr1 = cvchant.analyze_chant_staff(staves1[0], comps1, ledgers1, 1, 0)
    assert sr1.clef == "c3"
    assert sr1.clef_confirmed is True

    # 2. C-clef split cleanly into upper and lower halves by staff-line removal
    img2 = _blank_page(w=400, h=200)
    lines2 = _draw_staff(img2, x0=40, x1=360, n_lines=4, sp=sp)
    _draw_c_clef(img2, 42, lines2[0], sp=sp)
    # Force a 2px horizontal cut across the clef on the top line
    y_top = int(round(lines2[0]))
    img2[y_top - 1 : y_top + 1, 40:60] = 255
    bw2 = cvstaff.binarize(img2)
    staves2, mask2 = cvstaff.detect_staves(bw2, line_count=4)
    res2 = cvstaff.remove_staff_lines(bw2, staves2, mask2)
    comps2 = cvsym.extract_components(res2, staves2[0].spacing)
    sr2 = cvchant.analyze_chant_staff(staves2[0], comps2, [], 1, 0)
    assert sr2.clef == "c4"
    assert sr2.clef_confirmed is True


def test_segmented_4line_staff_recovers_full_extent():
    img = _blank_page(w=1000, h=200)
    lines = _draw_staff(img, x0=100, x1=900, n_lines=4, sp=16, thickness=1)
    # Break middle staff line near left/right edges so long horizontal opening stops early,
    # while >=3 of the 4 staff lines remain continuous across the outer segments.
    for gx in (150, 260, 820):
        img[int(lines[2]) - 2 : int(lines[2]) + 3, gx : gx + 8] = 255
    _draw_c_clef(img, 108, lines[1], sp=16)
    bw = cvstaff.binarize(img)
    staves, mask = cvstaff.detect_staves(bw, line_count=4)
    assert len(staves) == 1
    assert staves[0].x0 <= 115
    assert staves[0].x1 >= 885
    res = cvstaff.remove_staff_lines(bw, staves, mask)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, [], 1, 0)
    assert sr.clef == "c3"
    assert sr.clef_confirmed is True
    assert sr.key_fifths == 0


def test_split_fa_clef_interleaved_lyric_and_no_false_mid_clefs():
    from types import SimpleNamespace as NS

    sp = 16.0
    lines = [70.0, 86.0, 102.0, 118.0]
    staff = cvstaff.Staff(lines, 60, 600, sp, 1.5, n_lines=4)
    # 1. Split f3 clef with an interleaved lyric letter far above the staff between left & right parts
    left_m = np.zeros((24, 8), dtype=bool)
    left_m[:9, :] = True
    left_m[:, 7] = True
    c_left = cvsym.Comp(1, 62, 82, 70, 106, int(left_m.sum()), left_m)
    lyric_above = cvsym.Comp(2, 71, 20, 81, 30, 50, np.ones((10, 10), dtype=bool))
    c_right_m = np.zeros((26, 8), dtype=bool)
    c_right_m[:, 0:2] = True
    c_right_m[:9, :] = True
    c_right_m[17:, :] = True
    c_right = cvsym.Comp(3, 72, 73, 80, 99, int(c_right_m.sum()), c_right_m)
    fa = cvchant._try_split_fa_clef([c_left, lyric_above, c_right], 0, staff, sp)
    assert fa == ("f3", [0, 2])

    # 2. Standalone C-clef followed by lyric letters above & below must NOT become a Fa clef
    lyric_below = cvsym.Comp(4, 84, 160, 94, 170, 50, np.ones((10, 10), dtype=bool))
    lyric_above2 = cvsym.Comp(5, 85, 20, 95, 30, 50, np.ones((10, 10), dtype=bool))
    assert cvchant._try_split_fa_clef([c_right, lyric_below, lyric_above2], 0, staff, sp) is None

    # 3. Right-stemmed cephalicus neume must NOT be misclassified as a Do clef
    ceph_m = np.zeros((28, 9), dtype=bool)
    ceph_m[:9, :] = True
    ceph_m[:, 0] = True
    ceph_m[:, 8] = True
    ceph_m[20:26, 4:] = True
    ceph = cvsym.Comp(6, 200, 82, 209, 110, int(ceph_m.sum()), ceph_m)
    assert cvchant.detect_chant_clef(ceph, staff, sp) is None

    # 4. Hollow psalm-tone bracket '[' before two dots must NOT be misclassified as a Fa clef
    br_m = np.zeros((38, 8), dtype=bool)
    br_m[:, 0] = True
    br_m[0, :] = True
    br_m[-1, :] = True
    br = cvsym.Comp(7, 250, 72, 258, 110, int(br_m.sum()), br_m)
    d1 = cvsym.Comp(8, 262, 76, 268, 82, 36, np.ones((6, 6), dtype=bool))
    d2 = cvsym.Comp(9, 262, 92, 268, 98, 36, np.ones((6, 6), dtype=bool))
    assert cvchant._try_split_fa_clef([br, d1, d2], 0, staff, sp) is None
    _ = NS  # keep import clean if unused


def test_clivis_staircase_liquescents_diamond_and_podatus_plus_head():
    sp = 16.0
    # 1. Clivis with 1-row overlap in opened mask -> splits cleanly into 2 descending heads
    cm = np.zeros((24, 16), dtype=bool)
    cm[0:9, 0:8] = True
    cm[8:17, 8:16] = True
    cm[8:24, 0] = True  # left descending tail
    clivis_c = cvsym.Comp(1, 100, 70, 116, 94, int(cm.sum()), cm)
    clivis_h = cvchant.find_chant_heads(clivis_c, sp)
    assert len(clivis_h) == 2
    assert clivis_h[0][0].cy < clivis_h[1][0].cy

    # 2. Epiphonus (full lower head + small upper-right liquescent) -> lower first, then upper
    em = np.zeros((19, 8), dtype=bool)
    em[0:6, 4:8] = True
    em[6:11, 7] = True
    em[10:19, 0:8] = True
    epi_c = cvsym.Comp(2, 140, 70, 148, 89, int(em.sum()), em)
    epi_h = cvchant.find_chant_heads(epi_c, sp)
    assert len(epi_h) == 2
    assert [k for _, k in epi_h] == ["epiphonus", "epiphonus"]
    assert epi_h[0][0].cy > epi_h[1][0].cy

    # 3. Cephalicus (full upper head + small lower-right liquescent) -> upper first, then lower
    fm = np.zeros((25, 9), dtype=bool)
    fm[0:8, 0:9] = True
    fm[8:25, 0] = True
    fm[8:14, 8] = True
    fm[13:19, 4:9] = True
    ceph_c = cvsym.Comp(3, 180, 70, 189, 95, int(fm.sum()), fm)
    ceph_h = cvchant.find_chant_heads(ceph_c, sp)
    assert len(ceph_h) == 2
    assert [k for _, k in ceph_h] == ["cephalicus", "cephalicus"]
    assert ceph_h[0][0].cy < ceph_h[1][0].cy

    # 4. Narrow punctum inclinatum diamond (0.38*sp wide x 0.62*sp tall)
    dm = np.zeros((10, 6), dtype=bool)
    dm[0, 1:3] = True
    dm[1, 1:4] = True
    dm[2:7, 0:5] = True
    dm[6, 0:6] = True
    dm[7, 1:5] = True
    dm[8:10, 2:4] = True
    dia_c = cvsym.Comp(4, 220, 70, 226, 80, int(dm.sum()), dm)
    dia_h = cvchant.find_chant_heads(dia_c, sp)
    assert len(dia_h) == 1 and dia_h[0][1] == "diamond"

    # 5. Tall podatus blob + separate punctum in one component -> preserves all 3 heads
    pm = np.zeros((28, 22), dtype=bool)
    pm[0:26, 0:9] = True  # tall podatus blob (h=26 > 1.45*sp)
    pm[10:12, 9:14] = True  # thin connector (eroded by square opening)
    pm[8:17, 14:22] = True  # third square head
    p3_c = cvsym.Comp(5, 260, 70, 282, 98, int(pm.sum()), pm)
    p3_h = cvchant.find_chant_heads(p3_c, sp)
    assert len(p3_h) == 3
    assert p3_h[0][0].cy > p3_h[1][0].cy  # podatus lower before upper


def test_chant_short_ledger_small_hollow_tenor_flat_scoping_and_confidence():
    sp = 16
    img = _blank_page(w=820, h=240)
    lines = _draw_staff(img, x0=50, x1=760, n_lines=4, sp=sp, thickness=1)
    # Header c4 (lines[0]=C4, space=B3, lines[1]=A3, lines[2]=F3, lines[3]=D3, ledger below=B2)
    _draw_c_clef(img, 75, lines[0], sp=sp)

    # 1. Short 1.0*sp ledger line below the staff with a punctum on it (pos = -2 -> B2)
    y_led = int(round(lines[3] + sp))
    cv2.line(img, (152, y_led), (168, y_led), 0, 2)
    _draw_punctum(img, 160, y_led, sp=sp)

    # 2. Small hollow square reciting tone (~0.56*sp) flanked by vertical breve bars |□| in G3 space
    y_g3 = int(round((lines[1] + lines[2]) / 2))
    cv2.line(img, (232, y_g3 - 10), (232, y_g3 + 10), 0, 1)
    cv2.rectangle(img, (237, y_g3 - 4), (245, y_g3 + 4), 0, 1)
    cv2.line(img, (250, y_g3 - 10), (250, y_g3 + 10), 0, 1)

    # 3. Flat on B3 followed by A3 then B3 -> A3 stays natural, B3 becomes Bb3
    y_b3 = (lines[0] + lines[1]) / 2.0
    _draw_flat(img, 320, y_b3, sp=sp)
    _draw_punctum(img, 355, lines[1], sp=sp)  # A3
    _draw_punctum(img, 395, y_b3, sp=sp)      # Bb3

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)

    # Flanking breve bars must be suppressed (not emitted as divisiones)
    assert not [it for it in sr.items if it.kind == "bar"]
    note_items = [it for it in sr.items if it.kind == "note"]
    assert len(note_items) == 4
    # Real alignment confidence (reflects vertical position rather than hardcoded 0.85)
    confs = [it.conf for it in note_items]
    assert all(c != 0.85 and c >= 0.80 for c in confs), f"unexpected confs: {confs}"
    assert any(c > 0.95 for c in confs), f"expected well-centered note > 0.95: {confs}"
    assert note_items[1].hollow is True and note_items[1].duration == Fraction(1, 4)

    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    assert [str(n.pitch) for n in notes] == ["B2", "G3", "A3", "Bb3"]


def test_4line_staves_never_grouped_and_ledger_clamped_to_midpoints():
    sp = 16
    img = _blank_page(w=600, h=260)
    # Dark scanned-book gutter bar to the left of both 4-line staves
    cv2.rectangle(img, (20, 20), (32, 240), 0, -1)
    lines1 = _draw_staff(img, x0=50, x1=550, y0=40, n_lines=4, sp=sp, thickness=1)
    lines2 = _draw_staff(img, x0=50, x1=550, y0=148, n_lines=4, sp=sp, thickness=1)
    # High ledger line above Staff 2 (pos = +8 on Staff 2; within 5*sp below Staff 1!)
    y_led2 = int(round(lines2[0] - sp))
    cv2.line(img, (180, y_led2), (206, y_led2), 0, 2)
    _draw_c_clef(img, 70, lines2[0], sp=sp)
    _draw_punctum(img, 193, y_led2, sp=sp)

    bw = cvstaff.binarize(img)
    staves, mask = cvstaff.detect_staves(bw, line_count=4)
    assert len(staves) == 2
    systems = cvstaff.group_systems(staves, bw)
    assert len(systems) == 2  # 4-line staves must NEVER merge into a multi-staff system

    res = cvstaff.remove_staff_lines(bw, staves, mask)
    res, ledgers = cvstaff.remove_ledger_lines(res, staves)
    assert any(l.staff == staves[1].uid for l in ledgers)
    assert not any(l.staff == staves[0].uid and abs(l.y - y_led2) <= 4 for l in ledgers)


def test_liber_usualis_merged_f3_bisected_c_clef_and_key_flat():
    sp = 16.0
    lines = [70.0, 86.0, 102.0, 118.0]
    staff = cvstaff.Staff(lines, 40, 540, sp, 2.0, n_lines=4)

    # 1. Compact merged GregorioTeX f3 clef (w = 1.06*sp, centered left square + right C-clef)
    fm = np.zeros((28, 17), dtype=bool)
    fm[10:19, 0:8] = True   # centered left head on line 3 (y=86)
    fm[0:9, 9:17] = True    # upper-right square
    fm[19:28, 9:17] = True  # lower-right square
    fm[8:20, 8:10] = True   # connecting spine
    f3_c = cvsym.Comp(1, 42, 72, 59, 100, int(fm.sum()), fm)
    assert cvchant.detect_chant_clef(f3_c, staff, sp) == "f3"

    # 2. Vintage-scanned c4 clef bisected horizontally by a 3px residual staff line
    cm = np.zeros((32, 10), dtype=bool)
    cm[:, 0:3] = True       # left vertical spine
    cm[0:11, :] = True      # top arm
    cm[21:32, :] = True     # bottom arm
    cm[15:18, :] = True     # 3px residual staff line across middle gap (leaving open rows 11..14 & 18..20)
    c4_c = cvsym.Comp(2, 42, 54, 52, 86, int(cm.sum()), cm)
    assert cvchant.detect_chant_clef(c4_c, staff, sp) == "c4"

    # 3. Compact GregorioTeX flat (h = 1.19*sp) right after header clef sets key_fifths = -1
    bm = np.zeros((19, 8), dtype=bool)
    bm[:, 0] = True          # left stem
    bm[10:19, 1:8] = True    # bowl
    bm[12:17, 2:6] = False   # hollow interior of bowl
    flat_c = cvsym.Comp(3, 58, 65, 66, 84, int(bm.sum()), bm)
    # Punctum on B3 (space between line 4 and line 3, y=78) after a major divisio
    bar_c = cvsym.Comp(4, 100, 70, 102, 118, 96, np.ones((48, 2), dtype=bool))
    p_b3 = cvsym.Comp(5, 140, 74, 149, 83, 81, np.ones((9, 9), dtype=bool))
    sr = cvchant.analyze_chant_staff(staff, [c4_c, flat_c, bar_c, p_b3], [], 1, 0)
    assert sr.clef == "c4" and sr.key_fifths == -1
    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    assert [str(n.pitch) for n in notes] == ["Bb3"]


def test_clivis_third_order_quilisma_pes_trailing_custos_and_minor_divisio():
    sp = 16.0
    # 1. Clivis of a 3rd (horizontal offset ~0.50*sp, vertical drop 1.0*sp): MUST be upper before lower!
    cm = np.zeros((28, 17), dtype=bool)
    cm[0:9, 0:8] = True     # upper-left head
    cm[8:26, 0] = True      # left descending tail
    cm[8:17, 7] = True      # connecting stem
    cm[15:24, 8:17] = True  # lower-right head (a 3rd below!)
    cliv3 = cvsym.Comp(1, 100, 70, 117, 98, int(cm.sum()), cm)
    h_cliv3 = cvchant.find_chant_heads(cliv3, sp)
    assert len(h_cliv3) == 2
    assert [k for _, k in h_cliv3] == ["clivis", "clivis"]
    assert h_cliv3[0][0].cy < h_cliv3[1][0].cy

    # 2. Quilisma-pes: lower-left head + jagged middle quilisma + upper-right head -> 3 ascending notes
    qm = np.zeros((28, 18), dtype=bool)
    qm[19:28, 0:9] = True   # lower-left square head
    qm[0:9, 9:18] = True    # upper-right square head
    # Jagged quilisma in the middle (rows 11..18, cols 9..17) with 1px notches that erode under 6x6 open
    qm[12:17, 10:17] = True
    qm[11, 11] = qm[11, 14] = qm[11, 16] = True
    qm[17, 10] = qm[17, 13] = qm[17, 15] = True
    qpes = cvsym.Comp(2, 160, 70, 178, 98, int(qm.sum()), qm)
    h_qpes = cvchant.find_chant_heads(qpes, sp)
    assert len(h_qpes) == 3
    assert h_qpes[0][0].cy > h_qpes[1][0].cy > h_qpes[2][0].cy  # strictly ascending

    # 3. Last neume standing before a rightmost custos is kept, while the custos itself is excluded;
    #    and a minor divisio resets a mid-phrase B-flat back to natural B.
    img = _blank_page(w=640, h=220)
    lines = _draw_staff(img, x0=50, x1=590, n_lines=4, sp=16, thickness=1)
    _draw_c_clef(img, 70, lines[0], sp=16)
    y_b3 = (lines[0] + lines[1]) / 2.0
    _draw_flat(img, 140, y_b3, sp=16)
    _draw_punctum(img, 175, y_b3, sp=16)  # Bb3
    # Minor divisio between lines[1] and lines[2]
    cv2.line(img, (225, int(lines[1] - 4)), (225, int(lines[2] + 4)), 0, 2)
    _draw_punctum(img, 265, y_b3, sp=16)  # B3 natural (reset by minor divisio!)
    # Real last podatus near right end (x=558) followed by actual custos at staff.x1 (x=586)
    _draw_podatus(img, 558, lines[2], lines[1], sp=16)  # F3, A3
    cv2.rectangle(img, (584, int(lines[1]) - 3), (589, int(lines[1]) + 3), 0, -1)
    cv2.line(img, (588, int(lines[1]) - 16), (588, int(lines[1]) + 3), 0, 1)

    staves, res, ledgers = _prep_staff(img)
    comps = cvsym.extract_components(res, staves[0].spacing)
    sr = cvchant.analyze_chant_staff(staves[0], comps, ledgers, 1, 0)
    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    assert len(voice.measures) == 1  # minor divisio did NOT close the measure
    notes = list(voice.events())
    assert [str(n.pitch) for n in notes] == ["Bb3", "B3", "F3", "A3"]


def test_stepwise_torculus_porrectus_flexus_split_c_clef_and_pre_clef_skip():
    sp = 16.0
    lines = [70.0, 86.0, 102.0, 118.0]
    staff = cvstaff.Staff(lines, 60, 540, sp, 2.0, n_lines=4)

    # 1. 3-note stepwise torculus (1-row overlap merging all 3 heads into one 1.56*sp blob) -> 3 heads (low, high, low)
    tm = np.zeros((19, 25), dtype=bool)
    tm[9:18, 0:8] = True    # left lower head
    tm[0:10, 8:17] = True   # middle upper head (1-row overlap at row 9)
    tm[9:18, 17:25] = True  # right lower head
    torc_c = cvsym.Comp(1, 120, 90, 145, 109, int(tm.sum()), tm)
    torc_h = cvchant.find_chant_heads(torc_c, sp)
    assert len(torc_h) == 3
    assert torc_h[0][0].cy > torc_h[1][0].cy and torc_h[2][0].cy > torc_h[1][0].cy

    # 2. 4-note porrectus flexus (thick descending ribbon on left + 2-note clivis on right) -> 4 heads (H, L, H, L)
    pfm = np.zeros((32, 48), dtype=bool)
    for x in range(28):
        y0 = int(round(4 + 0.55 * x))
        pfm[y0 : y0 + 7, x] = True
    pfm[10:26, 28:30] = True     # ascending connector
    pfm[8:16, 30:39] = True      # 3rd note (upper-left of clivis)
    pfm[16:24, 39:48] = True     # 4th note (lower-right of clivis)
    pf_c = cvsym.Comp(2, 200, 74, 248, 106, int(pfm.sum()), pfm)
    pf_h = cvchant.find_chant_heads(pf_c, sp)
    assert len(pf_h) == 4
    assert pf_h[0][0].cy < pf_h[1][0].cy and pf_h[2][0].cy < pf_h[1][0].cy and pf_h[2][0].cy < pf_h[3][0].cy

    # 3. Vintage split C-clef (two solid 0.70*sp halves separated by a 0.25*sp staff-line gap) +
    #    left-margin mode numeral before the clef must NOT become a note.
    mode_num = cvsym.Comp(3, 35, 70, 44, 79, 81, np.ones((9, 9), dtype=bool))  # x1=44 < staff.x0=60
    c_top = cvsym.Comp(4, 62, 57, 72, 68, 110, np.ones((11, 10), dtype=bool))  # pos ~ 7
    c_bot = cvsym.Comp(5, 62, 72, 72, 83, 110, np.ones((11, 10), dtype=bool))  # pos ~ 5 (gap=4=0.25*sp -> c4!)
    p1 = cvsym.Comp(6, 120, 66, 129, 75, 81, np.ones((9, 9), dtype=bool))      # C4
    sr = cvchant.analyze_chant_staff(staff, [mode_num, c_top, c_bot, p1], [], 1, 0)
    assert sr.clef == "c4" and sr.clef_confirmed is True
    notes = [it for it in sr.items if it.kind == "note"]
    assert len(notes) == 1 and notes[0].pos == 6


def test_podatus_order_preserved_custos_after_major_divisio_and_compact_natural():
    sp = 16.0
    lines = [70.0, 86.0, 102.0, 118.0]
    staff = cvstaff.Staff(lines, 50, 560, sp, 1.5, n_lines=4)

    # Header c4 clef on lines[0] (y=70)
    cm = np.zeros((24, 9), dtype=bool)
    cm[:, 0:2] = True
    cm[0:8, :] = True
    cm[16:24, :] = True
    c4_clef = cvsym.Comp(1, 54, 58, 63, 82, int(cm.sum()), cm)

    # 1. Quilisma-pes where upper head centroid lies fractionally LEFT of the lower quilisma:
    #    analyze_chant_staff's final x-sort must NEVER reverse (lower -> upper).
    qm = np.zeros((28, 18), dtype=bool)
    qm[19:28, 0:9] = True   # A3 (pos=4)
    qm[0:9, 8:17] = True    # C4 (pos=6, slightly left of quilisma at cols 10..17!)
    qm[12:17, 10:17] = True
    qm[11, 11] = qm[11, 14] = qm[11, 16] = True
    qm[17, 10] = qm[17, 13] = qm[17, 15] = True
    qpes = cvsym.Comp(2, 120, 66, 138, 94, int(qm.sum()), qm)

    # 2. Compact Gregorian natural (w=0.38*sp, h=1.62*sp) on B3 (pos=5) cancelling a prior B-flat
    bm = np.zeros((19, 8), dtype=bool)
    bm[:, 0] = True
    bm[10:19, 1:8] = True
    bm[12:17, 2:6] = False
    flat_b3 = cvsym.Comp(3, 180, 65, 188, 84, int(bm.sum()), bm)
    p_bb3 = cvsym.Comp(4, 200, 74, 209, 83, 81, np.ones((9, 9), dtype=bool))

    nm = np.zeros((26, 6), dtype=bool)
    nm[0:19, 0] = True       # left stem extending upward
    nm[7:26, 4:6] = True     # right stem extending downward
    nm[7:10, :] = True       # upper crossbar
    nm[16:19, :] = True      # lower crossbar
    nat_b3 = cvsym.Comp(5, 240, 65, 246, 91, int(nm.sum()), nm)
    p_b3 = cvsym.Comp(6, 260, 74, 269, 83, 81, np.ones((9, 9), dtype=bool))

    # 3. Mid-staff major divisio followed by a real trailing punctum (inside last 3.5*sp!) + final custos
    maj = cvsym.Comp(7, 340, 70, 342, 118, 96, np.ones((48, 2), dtype=bool))
    last_real = cvsym.Comp(8, 520, 82, 529, 91, 81, np.ones((9, 9), dtype=bool))  # A3
    cust_m = np.zeros((24, 4), dtype=bool)
    cust_m[10:18, :] = True
    cust_m[0:18, 3] = True
    cust = cvsym.Comp(9, 554, 72, 558, 96, int(cust_m.sum()), cust_m)

    sr = cvchant.analyze_chant_staff(
        staff, [c4_clef, qpes, flat_b3, p_bb3, nat_b3, p_b3, maj, last_real, cust], [], 1, 0
    )
    voice = build_voice([(sr, 1, 0)], KeySignature(), [])
    notes = list(voice.events())
    # qpes strictly ascending (A3, B3, C4), then Bb3, then B3 natural, then A3 after major divisio (custos excluded)
    assert [str(n.pitch) for n in notes] == ["A3", "B3", "C4", "Bb3", "B3", "A3"]


def test_porrectus_ribbon_not_over_split_top_line_diamond_not_minima_and_torculus_liquescens():
    sp = 16.0
    lines = [70.0, 86.0, 102.0, 118.0]
    staff = cvstaff.Staff(lines, 50, 540, sp, 1.5, n_lines=4)

    # 1. Wide 3-note porrectus (w=1.69*sp) whose descending diagonal ribbon survives opening as 1 wide blob:
    #    must produce 3 notes (H, L, H), NOT 4 staircase slices.
    pm = np.zeros((26, 27), dtype=bool)
    for x in range(18):
        y0 = int(round(3 + 0.50 * x))
        pm[y0 : y0 + 7, x] = True
    pm[4:19, 17:19] = True
    pm[2:10, 19:27] = True
    porr_c = cvsym.Comp(1, 120, 72, 147, 98, int(pm.sum()), pm)
    porr_h = cvchant.find_chant_heads(porr_c, sp)
    assert len(porr_h) == 3
    assert porr_h[0][0].cy < porr_h[1][0].cy and porr_h[2][0].cy < porr_h[1][0].cy

    # 2. 4-note pes + porrectus (ghgh): lower left head + 1-step descending diagonal ribbon + upper right head
    #    must produce exactly 4 heads (no spurious 5th head from _find_quilisma_heads inside the ribbon).
    gm = np.zeros((22, 36), dtype=bool)
    gm[12:20, 0:8] = True    # 1st note (low)
    gm[8:14, 7:9] = True     # thin connecting stem
    for x in range(9, 34):
        y0 = int(round(5 + 0.32 * (x - 9)))
        gm[y0 : y0 + 7, x] = True
    gm[0:8, 27:36] = True    # 4th note (high, above the right end of the ribbon)
    gm[8:14, 34:36] = True   # right ascending connector stem
    ghgh_c = cvsym.Comp(2, 180, 74, 216, 96, int(gm.sum()), gm)
    ghgh_h = cvchant.find_chant_heads(ghgh_c, sp)
    assert len(ghgh_h) == 4

    # 3. Top-line diamond (w=0.41*sp, h=0.76*sp, fill~0.70) must NOT be misclassified as a minima divisio.
    dm = np.zeros((13, 7), dtype=bool)
    dm[0:2, 2:5] = True
    dm[2:11, 0:7] = True
    dm[11:13, 2:5] = True
    top_dia = cvsym.Comp(3, 240, 64, 247, 77, int(dm.sum()), dm)
    assert cvchant.classify_divisio(top_dia, staff, sp) is None

    # 4. Shaved diminished diamond sitting on a staff line (w=0.25*sp, h=0.62*sp, tapered top/bottom)
    sm = np.zeros((10, 4), dtype=bool)
    sm[0, 1] = True
    sm[1, 0:3] = True
    sm[2:8, :] = True
    sm[8, 1:3] = True
    sm[9, 2] = True
    shaved_dia = cvsym.Comp(4, 270, 97, 274, 107, int(sm.sum()), sm)
    assert cvchant.is_diamond_head(shaved_dia, sp) is True

    # 5. 3-note torculus liquescens (low, high, small 0.25*sp trailing liquescent below high):
    #    trailing liquescent must stay LAST (not swapped before the upper head).
    lm = np.zeros((24, 19), dtype=bool)
    lm[12:20, 0:8] = True     # lower left head
    lm[2:10, 9:17] = True     # upper right head
    lm[10:18, 17:19] = True   # descending liquescent tail
    lm[15:21, 15:19] = True   # small 4x6 trailing liquescent subhead
    tl_c = cvsym.Comp(5, 310, 70, 329, 94, int(lm.sum()), lm)
    tl_h = cvchant.find_chant_heads(tl_c, sp)
    assert len(tl_h) == 3
    assert tl_h[0][0].cy > tl_h[1][0].cy and tl_h[2][0].cy > tl_h[1][0].cy


def test_vintage_clef_trimming_open_right_and_curved_4line_staff_extent():
    sp = 24.0
    lines = [100.0, 124.0, 148.0, 172.0]
    staff = cvstaff.Staff(lines, 100, 900, sp, 3.0, n_lines=4)

    # 1. Vintage C3 clef with thin horizontal residual staff-line tail extending right (w=1.8*sp)
    tm = np.zeros((40, 44), dtype=bool)
    tm[:, 0:4] = True
    tm[0:14, 0:12] = True
    tm[26:40, 0:12] = True
    tm[19:21, 0:44] = True  # thin 2px residual staff-line tail
    c_tail = cvsym.Comp(1, 102, 104, 146, 144, int(tm.sum()), tm)
    trimmed_h = cvchant._trim_header_clef_candidate(c_tail, sp)
    assert trimmed_h is not None
    assert cvchant.detect_chant_clef(trimmed_h, staff, sp) == "c3"

    # 2. Vintage C4 clef with thin vertical page-margin hairline attached above it (h=2.4*sp)
    vm = np.zeros((58, 12), dtype=bool)
    vm[0:20, 0:2] = True    # 2px margin border hairline above the clef
    vm[20:58, 0:4] = True   # left spine
    vm[20:33, :] = True     # top arm
    vm[45:58, :] = True     # bottom arm
    c_vtail = cvsym.Comp(2, 102, 61, 114, 119, int(vm.sum()), vm)
    trimmed_v = cvchant._trim_header_clef_candidate(c_vtail, sp)
    assert trimmed_v is not None
    assert cvchant.detect_chant_clef(trimmed_v, staff, sp) == "c4"

    # 3. Curved 4-line staff whose left segment drifts down by 2px + dark vertical left border
    #    separated by a rubric gap: x0 recovers the curved left segment without jumping to the border.
    img = _blank_page(w=900, h=240)
    cv2.rectangle(img, (0, 20), (8, 220), 0, -1)  # dark book-gutter bar at x=0..8
    y0 = 70
    for i in range(4):
        yi = y0 + i * 20
        # Main staff lines x=220..850
        cv2.line(img, (220, yi), (850, yi), 0, 2)
        # Slightly curved left segment x=160..215 shifted down by 2px
        cv2.line(img, (160, yi + 2), (215, yi + 2), 0, 2)
    bw = cvstaff.binarize(img)
    staves, _ = cvstaff.detect_staves(bw, line_count=4)
    assert len(staves) == 1
    assert 150 <= staves[0].x0 <= 170  # recovered curved segment, did NOT jump across gap to x=0!
