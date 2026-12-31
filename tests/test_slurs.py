"""Tests for slur detection (detached, touching, staff-line-cut) and ABC/MusicXML/IR export."""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from music_reader.cv.staff import Staff
from music_reader.cv.symbols import Comp, Item, StaffResult, _apply_tie, _detect_touching_arcs, _tie_from_halves
from music_reader.export import export
from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from music_reader.mobile_bridge import deserialize_score, serialize_score


def test_slur_abc_musicxml_and_ir_roundtrip():
    m0 = Measure(
        0,
        clef="treble",
        events=[
            Event("note", F(1, 4), Pitch.parse("G4"), slur_start=True),
            Event("note", F(1, 4), Pitch.parse("F#4"), slur_stop=True),
            Event("note", F(1, 4), Pitch.parse("E4")),
            Event("note", F(1, 4), Pitch.parse("D4")),
        ],
    )
    score = Score(meter=Meter(4, 4), key=KeySignature(1), voices=[Voice("1", "Melody", [m0])])

    abc = export(score, "abc", title="SlurTest")
    assert "(G F) E D" in abc

    xml = export(score, "musicxml", title="SlurTest")
    root = ET.fromstring(xml.split('dtd">\n', 1)[1])
    slurs = root.findall("part/measure/note/notations/slur")
    assert [s.get("type") for s in slurs] == ["start", "stop"]

    # Lossless IR serialization round-trip preserves slur flags
    restored = deserialize_score(serialize_score(score))
    evs = restored.melody.measures[0].events
    assert evs[0].slur_start is True and evs[0].slur_stop is False
    assert evs[1].slur_start is False and evs[1].slur_stop is True


def test_detached_slur_and_lyric_band_tie_rejection():
    sp = 10.0
    staff = Staff(index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], x0=0, x1=300, spacing=sp, thickness=1.5)
    res = StaffResult(staff)
    n1 = Item("note", 100.0, (94, 35, 106, 45), 0.9, 1, pos=4)
    n2 = Item("note", 140.0, (134, 40, 146, 50), 0.9, 2, pos=3)
    n3 = Item("note", 180.0, (174, 35, 186, 45), 0.9, 3, pos=4)
    n4 = Item("note", 220.0, (214, 35, 226, 45), 0.9, 4, pos=4)
    notes = [n1, n2, n3, n4]

    # Detached slur arc between n1 (pos=4) and n2 (pos=3)
    slur_c = Comp(10, 99, 50, 141, 56, 60, np.ones((6, 42), bool))
    assert _apply_tie(res, notes, slur_c, sp, lambda *a: None, staff=staff) is True
    assert n1.slur_start is True and n2.slur_stop is True

    # Lyric text fragments 4*sp below staff must NEVER become a tie between n3 and n4
    lyric_l = Comp(11, 179, 98, 195, 108, 40, np.ones((10, 16), bool))
    lyric_r = Comp(12, 205, 98, 221, 108, 40, np.ones((10, 16), bool))
    assert _apply_tie(res, notes, Comp(13, 179, 98, 221, 108, 80, np.ones((10, 42), bool)), sp, lambda *a: None, staff=staff) is False
    _tie_from_halves(res, notes, [], [lyric_l, lyric_r], staff, sp)
    assert n3.tie_start is False


def test_touching_slur_inside_merged_note_component():
    sp = 10.0
    staff = Staff(index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], x0=0, x1=250, spacing=sp, thickness=1.5)
    res = StaffResult(staff)

    # Single merged component x=90..150, y=15..65 holding two noteheads + a smile slur below
    mask = np.zeros((50, 60), dtype=bool)
    mask[20:30, 0:12] = True   # notehead a at page x=90..102, y=35..45
    mask[25:35, 44:56] = True  # notehead b at page x=134..146, y=40..50
    for dx in range(6, 50):
        t = (dx - 28) / 22.0
        ry = int(round(40 - 6 * (t * t)))  # smooth downward bow (smile)
        mask[ry : ry + 2, dx] = True

    comp = Comp(1, 90, 15, 150, 65, int(mask.sum()), mask)
    n1 = Item("note", 96.0, (90, 35, 102, 45), 0.9, 1, pos=4)
    n2 = Item("note", 140.0, (134, 40, 146, 50), 0.9, 1, pos=3)
    _detect_touching_arcs(res, [n1, n2], [], {1: comp}, [], staff, sp)
    assert n1.slur_start is True and n2.slur_stop is True


def test_virsikirja_011_recognizes_all_five_slurs():
    p = Path(r"C:\Users\jsilv\musicus-data\sources\virsikirja\virsikirja-011\score.png")
    if not p.exists():
        pytest.skip("external virsikirja corpus not present")
    from music_reader.backends import RecognitionOptions, get_backend
    from music_reader.pdfinput import Document

    res = get_backend("classical").recognize(Document(p), RecognitionOptions(lyrics_mode="off"))
    abc = export(res.score, "abc")
    mxml = export(res.score, "musicxml")
    assert "(G F)" in abc
    assert "(B c)" in abc
    assert "(A G)" in abc
    assert "(B A)" in abc
    assert mxml.count("<slur ") == 10  # 5 start + 5 stop
    assert mxml.count("<tied ") == 0   # no false lyric tie


def test_single_voice_musicxml_hides_left_melody_label():
    m0 = Measure(0, clef="treble", events=[Event("note", F(1, 4), Pitch.parse("G4"))])
    score = Score(meter=Meter(4, 4), key=KeySignature(0), voices=[Voice("1", "Melody", [m0])])
    xml = export(score, "musicxml", title="Solo")
    root = ET.fromstring(xml.split('dtd">\n', 1)[1])
    pn = root.find("part-list/score-part/part-name")
    assert pn is not None and pn.get("print-object") == "no"


def test_ocr_zero_as_o_hyphen_merge_and_centered_repeat_fold():
    from music_reader.cv.lyrics_ocr import OCRBox, group_tokens_to_lyric_lines, split_ocr_box_to_tokens
    from music_reader.lyrics import LyricToken

    # Standalone "0" (OCR misread of serif "o") + standalone CJK dash "一" -> "o-"
    b_o = OCRBox("0", 100.0, 20.0, 120.0, 45.0, 0.72)
    b_dash = OCRBox("\u4e00", 140.0, 30.0, 150.0, 36.0, 0.60)
    b_dot = OCRBox("dot-taa", 180.0, 20.0, 280.0, 45.0, 0.98)
    toks = split_ocr_box_to_tokens(b_o) + split_ocr_box_to_tokens(b_dash) + split_ocr_box_to_tokens(b_dot)
    lines = group_tokens_to_lyric_lines(toks, sp=11.0)
    assert len(lines) == 1
    assert [t.text for t in lines[0]] == ["o-", "dot-", "taa"]

    # Centered single-stanza continuation after repeat barline folds into verse 1 instead of verse 3
    v1_l = [LyricToken("ko-", 50, 10, 80, 30), LyricToken("si", 100, 10, 120, 30)]
    v2_l = [LyricToken("vii-", 50, 52, 80, 72), LyricToken("vyt", 100, 52, 125, 72)]
    mid_r = [LyricToken("Oi,", 220, 31, 255, 51), LyricToken("mil-", 275, 31, 315, 51)]
    folded = group_tokens_to_lyric_lines(v1_l + v2_l + mid_r, sp=11.0)
    assert len(folded) == 2
    assert [t.text for t in folded[0]] == ["ko-", "si", "Oi,", "mil-"]
    assert [t.text for t in folded[1]] == ["vii-", "vyt"]
