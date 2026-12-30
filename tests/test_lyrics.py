"""Tests for lyrics tokenization, vector extraction, forced alignment, and ABC/MusicXML export."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pytest

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.backends.classical import _assign_lyrics_to_groups
from music_reader.cli import build_parser
from music_reader.cv import lyrics_ocr as cvlyrics
from music_reader.cv.staff import Staff
from music_reader.cv.symbols import Item, StaffResult
from music_reader.export.abc import export_abc
from music_reader.export.json_export import export_json
from music_reader.export.musicxml import export_musicxml
from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from music_reader.lyrics import (
    LyricToken,
    align_syllables_to_events,
    align_tokens_to_notes,
    apply_lyrics_to_score,
    extract_verse,
    syllabify_word,
    tokenize_lyrics,
)
from music_reader.pdfinput import Document

from tests.synth import Note, StaffSpec, SystemSpec, render_pdf

VIRSIKIRJA_DIR = Path(r"C:\Users\jsilv\musicus-data\sources\virsikirja")
TAIZE_DIR = Path(r"C:\Users\jsilv\musicus-data\sources\taize")
GREGOBASE_DIR = Path(r"C:\Users\jsilv\musicus-data\sources\gregobase-liber")
MUTOPIA_DIR = Path(r"C:\Users\jsilv\musicus-data\sources\mutopia-bach-satb")


def test_syllabify_and_tokenize_finnish():
    assert syllabify_word("Jeesus") == ["Jee-", "sus"]
    assert syllabify_word("Avaja") == ["A-", "va-", "ja"]
    assert syllabify_word("Poika,") == ["Poi-", "ka,"]
    assert tokenize_lyrics("Jee - sus, o-ve-si!") == ["Jee-", "sus,", "o-", "ve-", "si!"]


def test_extract_verse():
    txt = "1.\nAvaja porttis,\novesi,\n\n2.\nHyvyyden Jeesus\nmyötään tuo."
    assert extract_verse(txt, 1) == "Avaja porttis,\novesi,"
    assert extract_verse(txt, 2) == "Hyvyyden Jeesus\nmyötään tuo."


def test_align_tokens_to_notes_monotonic():
    note_xs = [100.0, 140.0, 180.0, 220.0]
    tokens = [
        LyricToken("Jee-", 95.0, 10.0, 110.0, 20.0),
        LyricToken("sus", 175.0, 10.0, 190.0, 20.0),
    ]
    assert align_tokens_to_notes(note_xs, tokens, max_dist=30.0) == ["Jee-", "", "sus", ""]


def test_align_syllables_to_events_ties_and_melisma():
    notes = [
        Event("note", Fraction(1, 4), Pitch("C", 4)),
        Event("note", Fraction(1, 4), Pitch("C", 4), tie_stop=True),
        Event("note", Fraction(1, 8), Pitch("D", 4)),
        Event("note", Fraction(1, 8), Pitch("E", 4)),
        Event("note", Fraction(1, 4), Pitch("F", 4)),
    ]
    # 3 syllables across 4 untied notes (5 total with tie_stop)
    aligned = align_syllables_to_events(notes, ["Jee-", "sus", "on"])
    assert aligned[0] == "Jee-"
    assert aligned[1] == "_"  # tie_stop always gets "_"
    assert len(aligned) == 5
    assert [s for s in aligned if s not in ("_", "*")] == ["Jee-", "sus", "on"]


def test_export_abc_and_musicxml_lyrics():
    m = Measure(
        0,
        events=[
            Event("note", Fraction(1, 4), Pitch("C", 4), lyrics=["Ho-"]),
            Event("note", Fraction(1, 4), Pitch("D", 4), lyrics=["si-"]),
            Event("note", Fraction(1, 4), Pitch("E", 4), lyrics=["an-"]),
            Event("note", Fraction(1, 4), Pitch("F", 4), lyrics=["na"]),
        ],
    )
    m2 = Measure(
        1,
        events=[
            Event("note", Fraction(1, 2), Pitch("G", 4), lyrics=["on"]),
            Event("note", Fraction(1, 2), Pitch("G", 4), lyrics=["_"]),
        ],
    )
    score = Score(
        key=KeySignature(0),
        meter=Meter(4, 4),
        voices=[Voice("1", "melody", [m, m2])],
    )

    abc = export_abc(score, title="Test")
    assert "w: Ho- si- an- na on _" in abc

    xml = export_musicxml(score, title="Test")
    root = ET.fromstring(xml.split("\n", 2)[2])
    syllabics = [el.text for el in root.findall(".//lyric/syllabic")]
    texts = [el.text for el in root.findall(".//lyric/text")]
    extends = root.findall(".//lyric/extend")
    assert syllabics == ["begin", "middle", "middle", "end", "single"]
    assert texts == ["Ho", "si", "an", "na", "on"]
    assert len(extends) == 1

    js = export_json(score, title="Test")
    assert '"Ho-"' in js


def test_vector_backend_extracts_synth_lyrics(tmp_path):
    pdf_path = tmp_path / "with_lyrics.pdf"
    measures = [[Note("C4", "q"), Note("D4", "q"), Note("E4", "q"), Note("F4", "q")] for _ in range(4)]
    render_pdf(
        pdf_path,
        [[SystemSpec([StaffSpec(measures=measures, lyrics=True)])]],
        lyrics=True,
    )
    res = get_backend("vector").recognize(Document(pdf_path), RecognitionOptions())
    notes = [e for e in res.score.melody.events() if e.kind == "note"]
    assert len(notes) == 16
    ooo_notes = [e for e in notes if e.lyrics == ["ooo"]]
    assert len(ooo_notes) == 8  # synth.py draws "ooo" on items[::2]
    abc = export_abc(res.score)
    assert "w: ooo *" in abc
    xml = export_musicxml(res.score)
    assert "<text>ooo</text>" in xml


@pytest.mark.skipif(not VIRSIKIRJA_DIR.exists(), reason="virsikirja dataset not present")
@pytest.mark.parametrize("hymn", [f"virsikirja-{i:03d}" for i in range(1, 6)])
def test_virsikirja_forced_alignment(hymn):
    hdir = VIRSIKIRJA_DIR / hymn
    ltxt = (hdir / "lyrics.txt").read_text(encoding="utf-8")
    res = get_backend("classical").recognize(
        Document(hdir / "score.png"),
        RecognitionOptions(lyrics_text=ltxt, lyrics_verse=1),
    )
    notes = [e for e in res.score.melody.events() if e.kind == "note"]
    assert notes
    assert all(len(e.lyrics) == 1 for e in notes)
    abc = export_abc(res.score, title=hymn)
    assert "w: " in abc
    xml = export_musicxml(res.score, title=hymn)
    assert "<lyric " in xml


# ---------------------------------------------------------------------------
# Lyric band cropping, masking, filtering, and OCR box splitting
# ---------------------------------------------------------------------------
def _make_staff(top: float = 40.0, sp: float = 16.0, x0: int = 30, x1: int = 600, uid: int = 0, system: int = 0, index: int = 0) -> Staff:
    lines = [top + i * sp for i in range(5)]
    return Staff(lines=lines, x0=x0, x1=x1, spacing=sp, thickness=2.0, system=system, index=index, uid=uid)


def test_lyric_band_cropping_masks_staff_stems_and_skips_empty():
    sp = 16.0
    s0 = _make_staff(top=40.0, sp=sp, x0=30, x1=520, uid=0, system=0, index=0)
    s1 = _make_staff(top=220.0, sp=sp, x0=30, x1=520, uid=1, system=0, index=1)
    gray = np.full((340, 560), 255, dtype=np.uint8)
    # Draw staff lines
    for st in (s0, s1):
        for y in st.lines:
            gray[int(y) - 1 : int(y) + 1, st.x0 : st.x1] = 0
    # Draw downward stem hanging from s0 into the upper part of the lyric band
    gray[int(s0.bottom) - 2 : int(s0.bottom + 2.2 * sp), 120:124] = 0
    # Draw upward stem rising from s1 into the lower part of the lyric band
    gray[int(s1.top - 2.2 * sp) : int(s1.top) + 2, 240:244] = 0

    bw = (gray < 128).astype(np.uint8) * 255
    # With ONLY stems attached to staves and no lyric text, band should be skipped (None)
    assert cvlyrics.crop_and_clean_lyric_band(gray, bw, s0, next_staff=s1) is None

    # Now add detached text ink in the middle of the lyric band
    cv2.putText(gray, "Al-le-lu-ia", (80, int(s0.bottom + 4.2 * sp)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    bw2 = (gray < 128).astype(np.uint8) * 255
    prepared = cvlyrics.crop_and_clean_lyric_band(gray, bw2, s0, next_staff=s1)
    assert prepared is not None
    crop_img, (cx0, cy0, cx1, cy1), scale, pad = prepared
    assert cy0 >= int(s0.bottom)
    assert cy1 <= int(s1.top)
    # Staff-attached stem column at x=122 should have been painted white inside the crop
    if cx0 <= 122 < cx1 and cy0 <= int(s0.bottom + 1.5 * sp) < cy1:
        px = int(round(pad + (122 - cx0) * scale))
        py = int(round(pad + (int(s0.bottom + 1.5 * sp) - cy0) * scale))
        assert crop_img[py, px] > 200


def test_filtering_music_fonts_dynamics_numbers_and_footnotes():
    assert cvlyrics.is_music_font("Emmentaler-20")
    assert cvlyrics.is_music_font("Bravura")
    assert cvlyrics.is_music_font("greciliae")
    assert not cvlyrics.is_music_font("LibertinusSerif-Regular")
    assert not cvlyrics.is_music_font("CenturySchL-Roma")

    for non_lyric in ("mf", "pp", "ff", "cresc.", "dim.", "Fine", "rit.", "12", "1.", "(3)", "D.C.", "V."):
        assert cvlyrics.is_non_lyric_token(non_lyric), f"expected {non_lyric!r} filtered"
    for valid in ("Al-", "le-", "lu-", "ia,", "Jee-", "sus", "a", "-"):
        assert not cvlyrics.is_non_lyric_token(valid), f"expected {valid!r} kept"

    # Footnote translation line & tempo line are rejected
    fn_toks = [
        LyricToken(w, i * 30.0, 10.0, i * 30.0 + 25.0, 22.0)
        for i, w in enumerate(["(Alleluia!", "Glory", "be", "to", "you,", "O", "Lord.", "/", "Gloria", "a", "te)"])
    ]
    assert cvlyrics.is_non_lyric_line(fn_toks)
    assert cvlyrics.is_non_lyric_line([
        LyricToken("D.C.", 10.0, 10.0, 30.0, 22.0),
        LyricToken("al", 35.0, 10.0, 50.0, 22.0),
        LyricToken("Fine", 55.0, 10.0, 80.0, 22.0),
    ])
    assert not cvlyrics.is_non_lyric_line([
        LyricToken("Al-", 10.0, 10.0, 30.0, 22.0),
        LyricToken("le-", 50.0, 10.0, 70.0, 22.0),
        LyricToken("lu-", 90.0, 10.0, 110.0, 22.0),
        LyricToken("ia", 130.0, 10.0, 150.0, 22.0),
    ])


def test_split_ocr_box_hyphenated_and_melisma_extenders():
    box = cvlyrics.OCRBox("Dum - ne - ze-u-le,", 100.0, 20.0, 290.0, 36.0, confidence=0.95)
    toks = cvlyrics.split_ocr_box_to_tokens(box)
    assert [t.text for t in toks] == ["Dum-", "ne-", "ze-", "u-", "le,"]
    # Strictly increasing x-centers mapped across [100, 290]
    cxs = [t.cx for t in toks]
    assert cxs == sorted(cxs)
    assert cxs[0] < 140.0 and cxs[-1] > 240.0

    box2 = cvlyrics.OCRBox("Bo-go-ro - di -tse___Die", 50.0, 20.0, 300.0, 36.0, confidence=0.93)
    toks2 = cvlyrics.split_ocr_box_to_tokens(box2)
    assert [t.text for t in toks2] == ["Bo-", "go-", "ro-", "di-", "tse", "Die"]

    # Low-confidence and CJK-garbled boxes are dropped
    assert cvlyrics.split_ocr_box_to_tokens(cvlyrics.OCRBox("Al-le", 0, 0, 50, 15, confidence=0.3)) == []
    assert cvlyrics.split_ocr_box_to_tokens(cvlyrics.OCRBox("孔a", 0, 0, 20, 15, confidence=0.8)) == []


# ---------------------------------------------------------------------------
# Tier 2: Mock OCR engine (runs in CI without optional OCR deps) + graceful fallback
# ---------------------------------------------------------------------------
class _MockOCREngine:
    name = "mock"

    def __init__(self, boxes_by_call: list[list[cvlyrics.OCRBox]]) -> None:
        self._boxes = list(boxes_by_call)
        self.calls = 0

    def recognize(self, image: np.ndarray) -> list[cvlyrics.OCRBox]:
        idx = self.calls
        self.calls += 1
        return self._boxes[idx] if idx < len(self._boxes) else []


def test_raster_ocr_pipeline_with_mock_engine_and_multi_verse():
    sp = 16.0
    s0 = _make_staff(top=30.0, sp=sp, x0=20, x1=520, uid=0)
    gray = np.full((260, 560), 255, dtype=np.uint8)
    for y in s0.lines:
        gray[int(y) - 1 : int(y) + 1, s0.x0 : s0.x1] = 0
    # Draw two verse rows of ink below staff s0
    cv2.putText(gray, "Al-le-lu-ia", (80, int(s0.bottom + 3.0 * sp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(gray, "Jee-sus on", (80, int(s0.bottom + 5.5 * sp)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    bw = (gray < 128).astype(np.uint8) * 255

    # Inspect prepared crop to place mock OCR boxes at matching crop coordinates
    prep = cvlyrics.crop_and_clean_lyric_band(gray, bw, s0)
    assert prep is not None
    crop_img, (cx0, cy0, _cx1, _cy1), scale, pad = prep
    # Verse 1 at y ~ 20, Verse 2 at y ~ 60 inside padded crop; x spans 4 notes
    mock = _MockOCREngine([[
        cvlyrics.OCRBox("1.", pad + 0.0, pad + 5.0, pad + 14.0, pad + 20.0, 0.99),
        cvlyrics.OCRBox("Al-le-lu-ia", pad + 20.0 * scale, pad + 5.0, pad + 220.0 * scale, pad + 22.0, 0.96),
        cvlyrics.OCRBox("2.", pad + 0.0, pad + 42.0 * scale, pad + 14.0, pad + 58.0 * scale, 0.99),
        cvlyrics.OCRBox("Jee-sus", pad + 20.0 * scale, pad + 42.0 * scale, pad + 120.0 * scale, pad + 58.0 * scale, 0.95),
        cvlyrics.OCRBox("on", pad + 150.0 * scale, pad + 42.0 * scale, pad + 190.0 * scale, pad + 58.0 * scale, 0.97),
        cvlyrics.OCRBox("mf", pad + 250.0 * scale, pad + 5.0, pad + 275.0 * scale, pad + 22.0, 0.95),
    ]])

    lines_by_uid = cvlyrics.extract_raster_lyric_lines(gray, bw, [s0], ocr_engine=mock)
    assert mock.calls == 1
    assert 0 in lines_by_uid
    assert len(lines_by_uid[0]) == 2
    assert [t.text for t in lines_by_uid[0][0]] == ["Al-", "le-", "lu-", "ia"]
    assert [t.text for t in lines_by_uid[0][1]] == ["Jee-", "sus", "on"]

    # Attach to a StaffResult with 4 notes and check multi-verse lyrics
    res = StaffResult(s0, items=[
        Item("note", cx0 + 45.0, (cx0 + 40, 50, cx0 + 50, 62), 1.0, 1, pos=2, duration=Fraction(1, 4)),
        Item("note", cx0 + 95.0, (cx0 + 90, 50, cx0 + 100, 62), 1.0, 2, pos=3, duration=Fraction(1, 4)),
        Item("note", cx0 + 145.0, (cx0 + 140, 50, cx0 + 150, 62), 1.0, 3, pos=4, duration=Fraction(1, 4)),
        Item("note", cx0 + 195.0, (cx0 + 190, 50, cx0 + 200, 62), 1.0, 4, pos=5, duration=Fraction(1, 4)),
    ])
    assert cvlyrics.attach_lyric_lines_to_staff_result(res, lines_by_uid[0])
    assert [it.lyrics[0] for it in res.items] == ["Al-", "le-", "lu-", "ia"]
    assert [it.lyrics[1] for it in res.items if it.lyrics[1] != "*"] == ["Jee-", "sus", "on"]


def test_raster_ocr_graceful_fallback_when_no_engine(monkeypatch):
    monkeypatch.setattr(cvlyrics, "get_ocr_engine", lambda preferred=None: None)
    s0 = _make_staff(top=30.0, sp=16.0)
    gray = np.full((200, 400), 255, dtype=np.uint8)
    bw = np.zeros_like(gray)
    assert cvlyrics.extract_raster_lyric_lines(gray, bw, [s0]) == {}


# ---------------------------------------------------------------------------
# Tier 1: ClassicalBackend embedded PDF text extraction (including multi-verse & modes)
# ---------------------------------------------------------------------------
def test_classical_backend_embedded_pdf_lyrics_and_modes(tmp_path):
    pdf_path = tmp_path / "embedded_lyrics.pdf"
    measures = [[Note("C4", "q"), Note("D4", "q"), Note("E4", "q"), Note("F4", "q")] for _ in range(2)]
    render_pdf(
        pdf_path,
        [[SystemSpec([StaffSpec(measures=measures, lyrics=True)])]],
        lyrics=True,
    )

    res_pdf = get_backend("classical").recognize(Document(pdf_path), RecognitionOptions(lyrics_mode="pdf"))
    notes = [e for e in res_pdf.score.melody.events() if e.kind == "note"]
    assert len(notes) == 8
    assert sum(1 for e in notes if e.lyrics == ["ooo"]) >= 4
    abc = export_abc(res_pdf.score, title="Embedded")
    assert "w: " in abc and "ooo" in abc
    xml = export_musicxml(res_pdf.score, title="Embedded")
    assert "<text>ooo</text>" in xml

    # lyrics_mode="off" disables automatic extraction cleanly
    res_off = get_backend("classical").recognize(Document(pdf_path), RecognitionOptions(lyrics_mode="off"))
    assert all(not e.lyrics for e in res_off.score.melody.events() if e.kind == "note")


def test_classical_backend_embedded_pdf_multi_verse(tmp_path):
    """Two stacked verse lines in an embedded-text PDF export as two w: lines and lyric number=1,2."""
    from reportlab.pdfgen import canvas

    pdf_path = tmp_path / "multiverse.pdf"
    measures = [[Note("E4", "q"), Note("G4", "q"), Note("A4", "q"), Note("B4", "q")]]
    base_pdf = tmp_path / "base.pdf"
    render_pdf(base_pdf, [[SystemSpec([StaffSpec(measures=measures, lyrics=False)])]], sp=6.0, lyrics=False)

    # Overlay two clean embedded verse lines directly onto the base PDF using PyMuPDF
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open(str(base_pdf))
    page = doc[0]
    # Find note x positions roughly by probing staff via classical backend
    probe = get_backend("classical").recognize(Document(base_pdf), RecognitionOptions(lyrics_mode="off"))
    scale = probe.pages[0].dpi / 72.0
    st = probe.pages[0].staves[0]
    note_xs_pt = [e.source.bbox[0] / scale for e in probe.score.melody.events() if e.kind == "note" and e.source and e.source.bbox]
    assert len(note_xs_pt) == 4
    sp_pt = st.spacing / scale
    y_v1 = st.bottom / scale + 2.5 * sp_pt
    y_v2 = st.bottom / scale + 4.8 * sp_pt
    for x, s1, s2 in zip(note_xs_pt, ["Al-", "le-", "lu-", "ia"], ["Jee-", "sus", "el-", "ää"]):
        page.insert_text((x, y_v1), s1, fontsize=9.5)
        page.insert_text((x, y_v2), s2, fontsize=9.5)
    # Also insert a dynamic marking and measure number that must be filtered out
    page.insert_text((note_xs_pt[0] - 2.0 * sp_pt, y_v1), "1.", fontsize=9.0)
    page.insert_text((note_xs_pt[-1] + 5.0 * sp_pt, y_v1), "mf", fontsize=9.0)
    doc.save(str(pdf_path))
    doc.close()

    res = get_backend("classical").recognize(Document(pdf_path), RecognitionOptions(lyrics_mode="pdf"))
    notes = [e for e in res.score.melody.events() if e.kind == "note"]
    assert len(notes) == 4
    assert [e.lyrics[0] for e in notes] == ["Al-", "le-", "lu-", "ia"]
    assert [e.lyrics[1] for e in notes] == ["Jee-", "sus", "el-", "ää"]

    abc = export_abc(res.score, title="MultiVerse")
    w_lines = [ln for ln in abc.splitlines() if ln.startswith("w: ")]
    assert len(w_lines) == 2
    assert "Al- le- lu- ia" in w_lines[0]
    assert "Jee- sus el- ää" in w_lines[1]

    xml = export_musicxml(res.score, title="MultiVerse")
    root = ET.fromstring(xml.split("\n", 2)[2])
    v1_texts = [el.text for el in root.findall('.//lyric[@number="1"]/text')]
    v2_texts = [el.text for el in root.findall('.//lyric[@number="2"]/text')]
    assert v1_texts == ["Al", "le", "lu", "ia"]
    assert v2_texts == ["Jee", "sus", "el", "ää"]


# ---------------------------------------------------------------------------
# Multi-voice / SATB lyric assignment (2-staff grand staff & 4-staff open score)
# ---------------------------------------------------------------------------
def _make_staff_result_with_notes(staff: Staff, xs: list[float], clef: str = "treble") -> StaffResult:
    items = [
        Item("note", x, (x - 5, int(staff.top + 8), x + 5, int(staff.top + 20)), 1.0, i + 1, pos=2, duration=Fraction(1, 4))
        for i, x in enumerate(xs)
    ]
    return StaffResult(staff=staff, clef=clef, clef_confirmed=True, items=items)


def test_satb_2staff_shared_and_independent_lyrics_export():
    xs = [100.0, 160.0, 220.0, 280.0]
    toks_upper = [
        LyricToken("Ho-", 92.0, 120.0, 112.0, 134.0),
        LyricToken("si-", 152.0, 120.0, 172.0, 134.0),
        LyricToken("an-", 212.0, 120.0, 232.0, 134.0),
        LyricToken("na", 272.0, 120.0, 292.0, 134.0),
    ]
    # Case A: 2-staff grand staff where lyrics sit between treble & bass -> all 4 voices share them
    s0 = _make_staff(top=40.0, sp=16.0, uid=0, system=0, index=0)
    s1 = _make_staff(top=180.0, sp=16.0, uid=1, system=0, index=1)
    r0 = _make_staff_result_with_notes(s0, xs, "treble")
    r0._alt_bottom = _make_staff_result_with_notes(s0, xs, "treble")
    r0._lyric_lines = [toks_upper]
    r1 = _make_staff_result_with_notes(s1, xs, "bass")
    r1._alt_bottom = _make_staff_result_with_notes(s1, xs, "bass")

    _assign_lyrics_to_groups([([r0, r1], 1, 0)], satb_mode=True)
    for res in (r0, r0._alt_bottom, r1, r1._alt_bottom):
        assert [it.lyrics for it in res.items] == [["Ho-"], ["si-"], ["an-"], ["na"]]

    # Case B: 2-staff where staff 2 has its OWN separate lyrics -> each staff keeps its own
    toks_lower = [
        LyricToken("A-", 92.0, 260.0, 112.0, 274.0),
        LyricToken("men", 152.0, 260.0, 178.0, 274.0),
        LyricToken("hal-", 212.0, 260.0, 236.0, 274.0),
        LyricToken("le", 272.0, 260.0, 294.0, 274.0),
    ]
    r0b = _make_staff_result_with_notes(s0, xs, "treble")
    r0b._alt_bottom = _make_staff_result_with_notes(s0, xs, "treble")
    r0b._lyric_lines = [toks_upper]
    r1b = _make_staff_result_with_notes(s1, xs, "bass")
    r1b._alt_bottom = _make_staff_result_with_notes(s1, xs, "bass")
    r1b._lyric_lines = [toks_lower]

    _assign_lyrics_to_groups([([r0b, r1b], 1, 0)], satb_mode=True)
    assert [it.lyrics[0] for it in r0b.items] == ["Ho-", "si-", "an-", "na"]
    assert [it.lyrics[0] for it in r1b.items] == ["A-", "men", "hal-", "le"]
    assert [it.lyrics[0] for it in r1b._alt_bottom.items] == ["A-", "men", "hal-", "le"]


def test_satb_4staff_open_score_individual_and_paired_lyrics():
    xs = [100.0, 160.0, 220.0]
    staves = [_make_staff(top=40.0 + i * 120.0, sp=16.0, uid=i, system=0, index=i) for i in range(4)]

    # Case A: each of the 4 staves has its own lyrics
    words = [
        ["Sop-", "ra-", "no"],
        ["Al-", "to", "line"],
        ["Te-", "nor", "line"],
        ["Bas-", "so", "line"],
    ]
    group_a = []
    for k, (st, ws) in enumerate(zip(staves, words)):
        r = _make_staff_result_with_notes(st, xs, "bass" if k == 3 else "treble")
        r._lyric_lines = [[LyricToken(w, x - 8, st.bottom + 30, x + 12, st.bottom + 44) for x, w in zip(xs, ws)]]
        group_a.append(r)

    _assign_lyrics_to_groups([(group_a, 1, 0)], satb_mode=True)
    for k, ws in enumerate(words):
        assert [it.lyrics[0] for it in group_a[k].items] == ws

    # Case B: paired open score (lyrics below Soprano & Tenor only -> Alto & Bass inherit)
    group_b = []
    for k, st in enumerate(staves):
        r = _make_staff_result_with_notes(st, xs, "bass" if k == 3 else "treble")
        if k in (0, 2):
            ws = ["Lo-", "bet", "Gott"]
            r._lyric_lines = [[LyricToken(w, x - 8, st.bottom + 30, x + 12, st.bottom + 44) for x, w in zip(xs, ws)]]
        group_b.append(r)

    _assign_lyrics_to_groups([(group_b, 1, 0)], satb_mode=True)
    for k in range(4):
        assert [it.lyrics[0] for it in group_b[k].items] == ["Lo-", "bet", "Gott"]


def test_satb_multi_voice_abc_and_musicxml_export_with_lyrics():
    v_s = Voice("S", "Soprano", [Measure(0, events=[
        Event("note", Fraction(1, 2), Pitch("G", 4), lyrics=["Al-"]),
        Event("note", Fraction(1, 2), Pitch("A", 4), lyrics=["le"]),
    ])])
    v_b = Voice("B", "Bass", [Measure(0, clef="bass", events=[
        Event("note", Fraction(1, 2), Pitch("G", 3), lyrics=["Al-"]),
        Event("note", Fraction(1, 2), Pitch("D", 3), lyrics=["le"]),
    ])])
    score = Score(key=KeySignature(0), meter=Meter(4, 4), voices=[v_s, v_b])

    abc = export_abc(score, title="SATB")
    assert abc.count("w: Al- le") == 2

    xml = export_musicxml(score, title="SATB")
    root = ET.fromstring(xml.split("\n", 2)[2])
    parts = root.findall("part")
    assert len(parts) == 2
    for part in parts:
        assert [el.text for el in part.findall(".//lyric/text")] == ["Al", "le"]


def test_cli_lyrics_mode_flag():
    parser = build_parser()
    args = parser.parse_args(["score.pdf", "--lyrics-mode", "pdf"])
    assert args.lyrics_mode == "pdf"
    args_default = parser.parse_args(["score.pdf"])
    assert args_default.lyrics_mode == "auto"


@pytest.mark.skipif(cvlyrics.get_ocr_engine() is None, reason="no raster OCR engine installed")
@pytest.mark.skipif(
    not (TAIZE_DIR / "taize-sfinte-dumnezeule" / "score.png").exists(),
    reason="taize dataset not present",
)
def test_real_ocr_taize_satb_lyrics():
    res = get_backend("classical").recognize(
        Document(TAIZE_DIR / "taize-sfinte-dumnezeule" / "score.png"),
        RecognitionOptions(voice="satb", lyrics_mode="ocr"),
    )
    assert len(res.score.voices) == 4
    for v in res.score.voices:
        syls = [s for e in v.events() if e.kind == "note" for s in e.lyrics if s not in ("", "*", "_")]
        assert len(syls) >= 10, f"voice {v.label} got too few syllables: {syls}"
    abc = export_abc(res.score, title="Sfinte")
    assert "w: " in abc and "Sfin-" in abc
    xml = export_musicxml(res.score, title="Sfinte")
    assert "<lyric " in xml
