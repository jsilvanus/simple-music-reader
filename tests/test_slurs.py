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


def test_remove_ledger_lines_preserves_below_staff_slur_and_removes_real_ledger():
    from music_reader.cv.staff import remove_ledger_lines

    sp = 12.0
    staff = Staff(index=0, lines=[40.0, 52.0, 64.0, 76.0, 88.0], x0=10, x1=280, spacing=sp, thickness=1.5)
    img = np.zeros((160, 300), dtype=np.uint8)

    # 1. Real isolated C4 ledger line at y = 100 (staff.bottom + 1*sp, width 1.6*sp)
    img[99:101, 40:60] = 255

    # 2. Detached smile slur below staff whose flat apex grazes y = 100 (staff.bottom + 1*sp),
    #    spanning 3.6*sp horizontally between two notes.
    for x in range(130, 174):
        t = (x - 152) / 22.0
        y = int(round(100 - 7 * (t * t)))
        img[y : y + 2, x] = 255

    res, ledgers = remove_ledger_lines(img, [staff])
    # Real C4 ledger line must be detected and erased
    assert any(l.x0 <= 45 and l.x1 >= 55 for l in ledgers)
    assert int((res[98:102, 42:58] > 0).sum()) == 0
    # Slur apex must be preserved intact
    assert int((res[98:103, 142:162] > 0).sum()) >= 20


def test_slur_aware_lyric_alignment_and_printed_hyphen_recovery():
    from music_reader.cv.lyrics_ocr import _recover_printed_hyphens, attach_lyric_lines_to_staff_result
    from music_reader.lyrics import LyricToken

    sp = 12.0
    staff = Staff(index=0, lines=[20.0, 32.0, 44.0, 56.0, 68.0], x0=0, x1=360, spacing=sp, thickness=1.5)
    res = StaffResult(staff)
    # 5 notes: (n0, n1) slurred mid-word ("kaut-"), n2 ("ta"), (n3, n4) slurred monosyllable ("on")
    n0 = Item("note", 60.0, (54, 40, 66, 52), 0.9, 1, pos=4, slur_start=True)
    n1 = Item("note", 110.0, (104, 46, 116, 58), 0.9, 2, pos=3, slur_stop=True)
    n2 = Item("note", 160.0, (154, 40, 166, 52), 0.9, 3, pos=4)
    n3 = Item("note", 220.0, (214, 40, 226, 52), 0.9, 4, pos=4, slur_start=True)
    n4 = Item("note", 270.0, (264, 46, 276, 58), 0.9, 5, pos=3, slur_stop=True)
    res.items = [n0, n1, n2, n3, n4]

    # Build a binarized lyric row containing a crisp printed "-" between "kaut" (centered under n0..n1!)
    # and "ta" (under n2), and NO dash between "ta" and "on".
    bw = np.zeros((160, 360), dtype=np.uint8)
    # Printed hyphen "-" at x=122..130, y=104..106 (middle of lyric row y=96..114)
    bw[104:106, 122:130] = 255
    toks = [
        LyricToken("kaut", 74.0, 96.0, 108.0, 114.0),  # cx=91, closer to n1(110) than n0(60)!
        LyricToken("ta", 150.0, 96.0, 170.0, 114.0),
        LyricToken("on", 238.0, 96.0, 258.0, 114.0),   # cx=248, centered under n3(220)..n4(270)
    ]
    recovered = _recover_printed_hyphens([toks], bw, sp)
    assert [t.text for t in recovered[0]] == ["kaut-", "ta", "on"]

    assert attach_lyric_lines_to_staff_result(res, recovered) is True
    # "kaut-" must snap to n0 (slur_start), NOT n1 (slur_stop); n1 gets "*" (hyphenated continuation).
    # "on" must snap to n3 (slur_start); n4 gets "_" (melisma extender for non-hyphenated syllable).
    assert [it.lyrics[0] for it in [n0, n1, n2, n3, n4]] == ["kaut-", "*", "ta", "on", "_"]


def test_virsikirja_030_recognizes_all_four_slurs_and_slur_lyrics():
    p = Path(r"C:\Users\jsilv\musicus-data\sources\virsikirja\virsikirja-030\score.png")
    if not p.exists():
        pytest.skip("external virsikirja corpus not present")
    from music_reader.backends import RecognitionOptions, get_backend
    from music_reader.pdfinput import Document

    res = get_backend("classical").recognize(Document(p), RecognitionOptions(lyrics_mode="ocr"))
    abc = export(res.score, "abc")
    mxml = export(res.score, "musicxml")
    assert "(E C)" in abc
    assert "(G \"A\"E)" in abc or "(G E)" in abc
    assert "(A F)" in abc
    assert "(G E)" in abc
    assert mxml.count("<slur ") == 8  # 4 start + 4 stop
    assert mxml.count("<tied ") == 0  # dashed optional ties must not emit solid ties
    # Virsi 30 has no 8th notes (chord symbols like "Em" above A4 must never trigger flags)
    assert all(
        e.duration >= F(1, 4)
        for m in res.score.melody.measures
        for e in m.events
        if e.kind == "note"
    )
    # "kaut-" must align to A4 (slur_start) of measure 10, not F#4 (slur_stop)
    m10_notes = [e for e in res.score.melody.measures[9].events if e.kind == "note"]
    assert m10_notes[0].slur_start is True
    assert m10_notes[0].lyrics and m10_notes[0].lyrics[0] == "kaut-"
    assert m10_notes[1].slur_stop is True
    assert m10_notes[1].lyrics and m10_notes[1].lyrics[0] == "*"


def test_isolated_o_recovery_when_ocr_drops_o_on_hymn_11():
    import cv2
    from music_reader.cv.lyrics_ocr import _recover_isolated_o_tokens, _recover_printed_hyphens
    from music_reader.lyrics import LyricToken

    sp = 11.0
    bw = np.zeros((100, 320), dtype=np.uint8)
    # Draw a crisp serif-like lowercase 'o' (centered symmetric oval with 1 interior hole)
    # at x=120..131, y=44..56, plus a printed hyphen '-' at x=156..164, y=49..51
    cv2.ellipse(bw, (126, 50), (5, 6), 0, 0, 360, 255, 2)
    bw[49:51, 156:164] = 255

    # Simulate OCR dropping both 'o' and '-' between "tus," and "dot-"
    toks = [
        LyricToken("tus,", 40.0, 38.0, 86.0, 58.0),
        LyricToken("dot-", 190.0, 38.0, 232.0, 58.0),
    ]
    with_o = _recover_isolated_o_tokens([toks], bw, sp)
    assert [t.text for t in with_o[0]] == ["tus,", "o", "dot-"]
    with_h = _recover_printed_hyphens(with_o, bw, sp)
    assert [t.text for t in with_h[0]] == ["tus,", "o-", "dot-"]


def test_midi_repeat_expansion_and_toggle_payload():
    from music_reader.export.midi import export_midi_timemap, playback_measure_order
    from music_reader.mobile_bridge import MobileSession

    m0 = Measure(0, clef="treble", events=[Event("note", F(1, 2), Pitch.parse("G4"))])
    m1 = Measure(1, clef="treble", events=[Event("note", F(1, 2), Pitch.parse("A4"))], repeat_end=True)
    m2 = Measure(2, clef="treble", events=[Event("note", F(1, 2), Pitch.parse("B4"))])
    score = Score(meter=Meter(2, 4), key=KeySignature(0), voices=[Voice("1", "Melody", [m0, m1, m2])])

    assert playback_measure_order(score.melody.measures, expand_repeats=True) == [0, 1, 0, 1, 2]
    assert playback_measure_order(score.melody.measures, expand_repeats=False) == [0, 1, 2]

    tm_rep = export_midi_timemap(score, tempo_bpm=120.0, expand_repeats=True)
    tm_lin = export_midi_timemap(score, tempo_bpm=120.0, expand_repeats=False)
    assert [r["id"] for r in tm_rep] == ["v0-m0-e0", "v0-m1-e0", "v0-m0-e0", "v0-m1-e0", "v0-m2-e0"]
    assert [r["id"] for r in tm_lin] == ["v0-m0-e0", "v0-m1-e0", "v0-m2-e0"]

    sess = MobileSession()
    sess.score = score
    sess.title = "RepeatTest"
    payload = sess._build_sync_payload(score)
    assert payload["has_repeats"] is True
    assert len(payload["timemap"]) == 5
    assert len(payload["timemap_no_repeats"]) == 3
    assert payload["midi_b64"] != payload["midi_b64_no_repeats"]


