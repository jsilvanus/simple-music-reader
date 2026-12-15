"""Tests for mid-system/inter-system key changes, clef changes, and minor-key detection."""
from __future__ import annotations

from fractions import Fraction as F
from xml.etree import ElementTree as ET

import numpy as np
from reportlab.pdfgen import canvas

from music_reader.assemble import build_voice, infer_key_mode
from music_reader.backends.base import RecognitionOptions
from music_reader.backends.classical import ClassicalBackend
from music_reader.cv.staff import Staff
from music_reader.cv.symbols import BASE_BASS, BASE_TREBLE, Item, StaffResult
from music_reader.export.abc import export_abc
from music_reader.export.musicxml import export_musicxml
from music_reader.ir import Diagnostic, Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from music_reader.pdfinput import Document
from tests.synth import Note, StaffSpec, SystemSpec, _Drawer, _StaffLayout, render_pdf


def _dummy_staff() -> Staff:
    return Staff(0, [100.0, 116.0, 132.0, 148.0, 164.0], 50, 700, 16.0, 1.5, 0)


def _note_item(x: float, pos: int, dur: F = F(1, 4), acc: str | None = None) -> Item:
    return Item("note", x, (int(x - 6), 100, int(x + 6), 116), 1.0, 1, pos=pos, duration=dur, accidental=acc)


def _bar_item(x: float) -> Item:
    return Item("bar", x, (int(x - 2), 100, int(x + 2), 164), 1.0, 2)


def _parse_xml(xml_str: str) -> ET.Element:
    return ET.fromstring(xml_str.split("?>", 1)[1].split("]>", 1)[-1].split('dtd">', 1)[-1])


# ---------------------------------------------------------------------------
# 1. Key changes (mid-system & inter-system) + ABC/MusicXML export
# ---------------------------------------------------------------------------

def test_mid_system_key_change_assemble_and_export():
    st = _dummy_staff()
    # Bar 0: C major (F4 = pos 1 -> F4 natural)
    # Bar 1: mid-system key change to G major (+1 sharp) -> F4 pos 1 becomes F#4!
    items = [
        _note_item(100, pos=1),  # F4
        _note_item(140, pos=2),  # G4
        _bar_item(180),
        Item("key_change", 190.0, (188, 100, 200, 130), 0.95, 3, key_fifths=1),
        _note_item(220, pos=1),  # F#4 under new key!
        _note_item(260, pos=2),  # G4
    ]
    res = StaffResult(st, clef="treble", key_fifths=0, items=items)
    diags: list[Diagnostic] = []
    voice = build_voice([(res, 1, 0)], KeySignature(0), diags)

    assert len(voice.measures) == 2
    assert voice.measures[0].key_fifths is None
    assert [e.pitch.name for e in voice.measures[0].events] == ["F4", "G4"]
    assert voice.measures[1].key_fifths == 1
    assert [e.pitch.name for e in voice.measures[1].events] == ["F#4", "G4"]

    score = Score(meter=Meter(2, 4), key=KeySignature(0), voices=[voice])
    abc = export_abc(score)
    assert "K:C" in abc
    assert "[K:G] F G" in abc  # F#4 needs no accidental under [K:G]

    root = _parse_xml(export_musicxml(score))
    measures = root.findall("part/measure")
    assert measures[0].find("attributes/key/fifths").text == "0"
    assert measures[1].find("attributes/key/fifths").text == "1"


def test_inter_system_key_change_assemble():
    st = _dummy_staff()
    r1 = StaffResult(st, clef="treble", key_fifths=0, items=[_note_item(100, pos=4), _bar_item(150)])  # B4
    r2 = StaffResult(st, clef="treble", key_fifths=-1, items=[_note_item(100, pos=4), _bar_item(150)])  # Bb4
    diags: list[Diagnostic] = []
    voice = build_voice([(r1, 1, 0), (r2, 1, 1)], KeySignature(0), diags)

    assert [e.pitch.name for e in voice.measures[0].events] == ["B4"]
    assert voice.measures[1].key_fifths == -1
    assert [e.pitch.name for e in voice.measures[1].events] == ["Bb4"]


# ---------------------------------------------------------------------------
# 2. Clef changes (mid-system & inter-system) + MusicXML export
# ---------------------------------------------------------------------------

def test_mid_system_clef_change_assemble_and_musicxml():
    st = _dummy_staff()
    # Bar 0: treble clef, pos 0 = E4, pos 2 = G4
    # Bar 1: clef_change to bass, pos 0 = G2, pos 2 = B2
    items = [
        _note_item(100, pos=0),
        _note_item(140, pos=2),
        _bar_item(180),
        Item("clef_change", 190.0, (186, 100, 210, 145), 0.9, 4, clef="bass"),
        _note_item(230, pos=0),
        _note_item(270, pos=2),
    ]
    res = StaffResult(st, clef="treble", key_fifths=0, items=items)
    diags: list[Diagnostic] = []
    voice = build_voice([(res, 1, 0)], KeySignature(0), diags)

    assert [e.pitch.name for e in voice.measures[0].events] == ["E4", "G4"]
    assert voice.measures[1].clef == "bass"
    assert [e.pitch.name for e in voice.measures[1].events] == ["G2", "B2"]

    score = Score(meter=Meter(2, 4), key=KeySignature(0), voices=[voice])
    root = _parse_xml(export_musicxml(score))
    measures = root.findall("part/measure")
    assert measures[0].find("attributes/clef/sign").text == "G"
    assert measures[0].find("attributes/clef/line").text == "2"
    assert measures[1].find("attributes/clef/sign").text == "F"
    assert measures[1].find("attributes/clef/line").text == "4"


def test_inter_system_clef_change_assemble():
    st = _dummy_staff()
    r1 = StaffResult(st, clef="treble", key_fifths=0, items=[_note_item(100, pos=0), _bar_item(150)])  # E4
    r2 = StaffResult(st, clef="bass", key_fifths=0, items=[_note_item(100, pos=0), _bar_item(150)])    # G2
    diags: list[Diagnostic] = []
    voice = build_voice([(r1, 1, 0), (r2, 1, 1)], KeySignature(0), diags)

    assert [e.pitch.name for e in voice.measures[0].events] == ["E4"]
    assert voice.measures[1].clef == "bass"
    assert [e.pitch.name for e in voice.measures[1].events] == ["G2"]


# ---------------------------------------------------------------------------
# 3. Minor-key detection (unit + end-to-end synthetic PDF)
# ---------------------------------------------------------------------------

def _voice_from_pitches(pitches: list[str]) -> Voice:
    evs = [Event("note", F(1, 4), Pitch.parse(p)) for p in pitches]
    return Voice("1", measures=[Measure(0, evs)])


def test_infer_key_mode_minor_vs_major():
    # A minor: ends on A4, starts on A4 -> minor
    assert infer_key_mode(0, _voice_from_pitches(["A4", "B4", "C5", "A4"])) == "minor"
    # A minor with raised leading tone G#4
    assert infer_key_mode(0, _voice_from_pitches(["E4", "G#4", "A4", "B4", "A4"])) == "minor"
    # C major even with passing G#4 -> stays major
    assert infer_key_mode(0, _voice_from_pitches(["C4", "E4", "G#4", "A4", "G4", "C4"])) == "major"
    # E minor (1 sharp) with D#5 leading tone
    assert infer_key_mode(1, _voice_from_pitches(["E4", "G4", "B4", "D#5", "E5"])) == "minor"
    # D minor (1 flat) with C#5 leading tone
    assert infer_key_mode(-1, _voice_from_pitches(["D4", "F4", "A4", "C#5", "D5"])) == "minor"
    # G minor (2 flats) with F#4 leading tone
    assert infer_key_mode(-2, _voice_from_pitches(["G4", "Bb4", "D5", "F#4", "G4"])) == "minor"
    # C minor (3 flats) with B4 natural leading tone
    assert infer_key_mode(-3, _voice_from_pitches(["C4", "Eb4", "G4", "B4", "C5"])) == "minor"


def test_end_to_end_minor_key_detection_pdf(tmp_path):
    # E minor melody (1 sharp = F#5, with raised leading tone D#4 and final E4)
    bars = [
        [Note("E4"), Note("F#4"), Note("G4"), Note("A4")],
        [Note("B4"), Note("C5"), Note("D#4", acc="#"), Note("E4")],
    ]
    pdf = tmp_path / "eminor.pdf"
    render_pdf(pdf, [[SystemSpec([StaffSpec(bars, key_fifths=1, meter="4/4")])]])
    res = ClassicalBackend().recognize(Document(pdf), RecognitionOptions())
    assert res.score.key.fifths == 1
    assert res.score.key.mode == "minor"
    assert res.score.key.tonic == "E"
    assert "K:Em" in export_abc(res.score)
    root = _parse_xml(export_musicxml(res.score))
    assert root.find("part/measure/attributes/key/mode").text == "minor"


# ---------------------------------------------------------------------------
# 4. End-to-end CV detection of mid-system key change & clef change
# ---------------------------------------------------------------------------

def test_end_to_end_mid_system_key_and_clef_change_pdf(tmp_path):
    # Draw a custom synthetic PDF with:
    # Bar 1: treble clef, C major (F4, G4)
    # Double barline + 1 sharp (F#5 -> G major) + F4 (should read F#4), G4
    # Barline + bass clef (with 2 dots) + pos 0 (G2), pos 2 (B2)
    path = tmp_path / "mid_changes.pdf"
    sp = 10.0
    W, H = 760.0, 220.0
    c = canvas.Canvas(str(path), pagesize=(W, H))
    d = _Drawer(c, sp, H)
    spec = StaffSpec(measures=[], key_fifths=0, meter="2/4", clef="treble")
    sl = _StaffLayout(d, 70.0, 40.0, 720.0, spec)
    sl.staff_lines()
    x = sl.clef(55.0)
    x = sl.time_signature(x + 1.5 * sp)

    def draw_quarter(nx, pos, clef="treble"):
        y = sl.ypos(pos)
        d.ellipse(nx, y, 0.65 * sp, 0.46 * sp, angle=20)
        sw = 0.13 * sp
        if pos >= 4:
            d.line(nx - 0.65 * sp + sw / 2, y, nx - 0.65 * sp + sw / 2, y + 3.5 * sp, sw)
        else:
            d.line(nx + 0.65 * sp - sw / 2, y, nx + 0.65 * sp - sw / 2, y - 3.5 * sp, sw)

    # Bar 1: F4 (pos 1), G4 (pos 2)
    draw_quarter(120.0, 1)
    draw_quarter(170.0, 2)
    # Double barline
    d.line(215.0, sl.top, 215.0, sl.bottom, 0.14 * sp)
    d.line(221.0, sl.top, 221.0, sl.bottom, 0.14 * sp)
    # Inline key change: F#5 (pos 8)
    sl.sharp(240.0, sl.ypos(8))
    # Bar 2: F#4 (pos 1), G4 (pos 2)
    draw_quarter(285.0, 1)
    draw_quarter(335.0, 2)
    # Barline
    d.line(380.0, sl.top, 380.0, sl.bottom, 0.14 * sp)
    # Inline bass clef with two dots around line 4 (pos 6)
    cx = 405.0
    d.disc(cx, sl.ypos(6), 0.45 * sp)
    d.poly([(cx - 0.4 * sp, sl.ypos(6.4)), (cx + 0.5 * sp, sl.ypos(5)), (cx - 0.5 * sp, sl.ypos(1))], 0.3 * sp)
    d.disc(cx + 0.9 * sp, sl.ypos(7), 0.18 * sp)
    d.disc(cx + 0.9 * sp, sl.ypos(5), 0.18 * sp)
    # Bar 3 (bass clef): pos 0 = G2, pos 2 = B2
    draw_quarter(455.0, 0)
    draw_quarter(505.0, 2)
    d.line(550.0, sl.top, 550.0, sl.bottom, 0.14 * sp)
    c.showPage()
    c.save()

    res = ClassicalBackend().recognize(Document(path), RecognitionOptions())
    ms = res.score.voices[0].measures
    assert len(ms) == 3
    assert [e.pitch.name for e in ms[0].events] == ["F4", "G4"]
    assert ms[1].key_fifths == 1
    assert [e.pitch.name for e in ms[1].events] == ["F#4", "G4"]
    assert ms[2].clef == "bass"
    assert [e.pitch.name for e in ms[2].events] == ["G2", "B2"]
