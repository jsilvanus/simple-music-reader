"""Tests for repeats with voltas, fermatas, segno, and D.C./D.S./Fine across IR, CV, assembly, and export."""
from __future__ import annotations

from fractions import Fraction as F
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from music_reader.assemble import build_voice
from music_reader.cv import staff as cvstaff
from music_reader.cv import symbols as cvsym
from music_reader.export import export
from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice


def _note(name: str, dur: str = "1/4", **kw) -> Event:
    return Event("note", F(dur), Pitch.parse(name), **kw)


def _rest(dur: str = "1/4", **kw) -> Event:
    return Event("rest", F(dur), **kw)


def _steps(events) -> list[str]:
    return [e.pitch.step for e in events]


def _parse_xml(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text.split("?>", 1)[1].split("dtd\">", 1)[-1])


# ---- IR: expanded_events ----------------------------------------------------

def test_expanded_events_voltas_one_and_two():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")], repeat_start=True),
        Measure(1, [_note("D4")], volta=1, repeat_end=True),
        Measure(2, [_note("E4")], volta=2),
        Measure(3, [_note("F4")]),
    ])
    assert _steps(v.events()) == ["C", "D", "E", "F"]
    assert _steps(v.expanded_events()) == ["C", "D", "C", "E", "F"]


def test_expanded_events_multi_measure_voltas():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")]),
        Measure(1, [_note("D4")], repeat_start=True),
        Measure(2, [_note("E4")], volta=1),
        Measure(3, [_note("F4")], volta=1, repeat_end=True),
        Measure(4, [_note("G4")], volta=2),
        Measure(5, [_note("A4")], volta=2),
        Measure(6, [_note("B4")]),
    ])
    assert _steps(v.expanded_events()) == ["C", "D", "E", "F", "D", "G", "A", "B"]


def test_expanded_events_three_voltas():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")], repeat_start=True),
        Measure(1, [_note("D4")], volta=1, repeat_end=True),
        Measure(2, [_note("E4")], volta=2, repeat_end=True),
        Measure(3, [_note("F4")], volta=3),
        Measure(4, [_note("G4")]),
    ])
    assert _steps(v.expanded_events()) == ["C", "D", "C", "E", "C", "F", "G"]


def test_expanded_events_da_capo_al_fine():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")]),
        Measure(1, [_note("D4")], fine=True),
        Measure(2, [_note("E4")]),
        Measure(3, [_note("F4")], da_capo=True),
    ])
    assert _steps(v.expanded_events()) == ["C", "D", "E", "F", "C", "D"]


def test_expanded_events_dal_segno_al_fine():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")]),
        Measure(1, [_note("D4")], segno=True),
        Measure(2, [_note("E4")], fine=True),
        Measure(3, [_note("F4")]),
        Measure(4, [_note("G4")], dal_segno=True),
    ])
    assert _steps(v.expanded_events()) == ["C", "D", "E", "F", "G", "D", "E"]


def test_expanded_events_dc_without_fine_replays_to_end():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")]),
        Measure(1, [_note("D4")], da_capo=True),
    ])
    assert _steps(v.expanded_events()) == ["C", "D", "C", "D"]


# ---- Export: ABC & MusicXML -------------------------------------------------

def test_export_abc_voltas_fermatas_and_dc_ds():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4", fermata=True)], repeat_start=True),
        Measure(1, [_note("D4")], volta=1, repeat_end=True, segno=True),
        Measure(2, [_note("E4"), _rest("1/4", fermata=True)], volta=2),
        Measure(3, [_note("F4")], fine=True),
        Measure(4, [_note("G4")], da_capo=True, dal_segno=True),
    ])
    score = Score(meter=Meter(4, 4), key=KeySignature(0), voices=[v])
    abc = export(score, "abc", title="VoltaTest")
    assert "|: !fermata!C |" in abc
    assert "[1 !segno! D :|" in abc
    assert "[2 E !fermata!z |" in abc
    assert "F !fine! |" in abc
    assert "G !D.C.! !D.S.! |]" in abc


def test_export_abc_multi_measure_volta_opens_once():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4")]),
        Measure(1, [_note("D4")], volta=1),
        Measure(2, [_note("E4")], volta=1, repeat_end=True),
        Measure(3, [_note("F4")], volta=2),
    ])
    abc = export(Score(meter=Meter(4, 4), key=KeySignature(0), voices=[v]), "abc")
    assert abc.count("[1") == 1
    assert abc.count("[2") == 1


def test_export_musicxml_voltas_fermatas_and_dc_ds():
    v = Voice("1", "melody", [
        Measure(0, [_note("C4", fermata=True)], repeat_start=True),
        Measure(1, [_note("D4")], volta=1),
        Measure(2, [_note("E4")], volta=1, repeat_end=True),
        Measure(3, [_note("F4"), _rest("1/4", fermata=True)], volta=2, segno=True, fine=True),
        Measure(4, [_note("G4")], da_capo=True),
    ])
    score = Score(meter=Meter(4, 4), key=KeySignature(0), voices=[v])
    root = _parse_xml(export(score, "musicxml", title="XmlVolta"))
    measures = root.findall("part/measure")
    assert len(measures) == 5

    # Fermatas on note in m0 and rest in m3
    assert measures[0].find("note/notations/fermata") is not None
    assert measures[3].findall("note")[1].find("notations/fermata") is not None

    # Forward repeat on m0
    assert measures[0].find("barline[@location='left']/repeat").get("direction") == "forward"

    # Volta 1 spans m1..m2 with backward repeat on m2
    e1_start = measures[1].find("barline[@location='left']/ending")
    assert e1_start is not None and e1_start.get("number") == "1" and e1_start.get("type") == "start"
    assert measures[1].find("barline[@location='right']") is None
    assert measures[2].find("barline[@location='left']") is None
    e1_stop = measures[2].find("barline[@location='right']/ending")
    assert e1_stop is not None and e1_stop.get("number") == "1" and e1_stop.get("type") == "stop"
    assert measures[2].find("barline[@location='right']/repeat").get("direction") == "backward"

    # Volta 2 wraps m3
    e2_start = measures[3].find("barline[@location='left']/ending")
    e2_stop = measures[3].find("barline[@location='right']/ending")
    assert e2_start.get("number") == "2" and e2_start.get("type") == "start"
    assert e2_stop.get("number") == "2" and e2_stop.get("type") == "stop"

    # Segno, Fine, D.C. directions
    assert measures[3].find("direction/direction-type/segno") is not None
    assert measures[3].find("direction/sound[@segno='segno']") is not None
    assert measures[3].find("direction/sound[@fine='yes']") is not None
    assert measures[4].find("direction/sound[@dacapo='yes']") is not None


# ---- Assembly ---------------------------------------------------------------

def test_assemble_propagates_repeat_volta_fermata_segno_dc_ds():
    staff = cvstaff.Staff([100.0, 116.0, 132.0, 148.0, 164.0], 20, 700, 16.0, 1.5, 0, 0)
    items = [
        cvsym.Item("bar", 50, (48, 100, 52, 164), 1.0, 1, bar_kind="|:", segno=True),
        cvsym.Item("note", 80, (74, 140, 86, 156), 1.0, 2, pos=2, duration=F(1, 2), fermata=True),
        cvsym.Item("bar", 140, (138, 100, 142, 164), 1.0, 3, bar_kind="|", volta=1),
        cvsym.Item("note", 170, (164, 132, 176, 148), 1.0, 4, pos=4, duration=F(1, 2)),
        cvsym.Item("bar", 220, (218, 100, 222, 164), 1.0, 5, bar_kind=":|", volta=2),
        cvsym.Item("rest", 250, (242, 124, 258, 140), 1.0, 6, duration=F(1, 2), fermata=True, fine=True),
        cvsym.Item("bar", 300, (298, 100, 302, 164), 1.0, 7, bar_kind="|", da_capo=True),
    ]
    res = cvsym.StaffResult(staff, items=items)
    voice = build_voice([(res, 1, 0)], KeySignature(0), [])
    assert len(voice.measures) == 3

    m0, m1, m2 = voice.measures
    assert m0.repeat_start and m0.segno and m0.volta is None
    assert m0.events[0].fermata is True
    assert m1.volta == 1 and m1.repeat_end is True
    assert m2.volta == 2 and m2.fine is True and m2.da_capo is True
    assert m2.events[0].kind == "rest" and m2.events[0].fermata is True


# ---- CV symbol detection + end-to-end ---------------------------------------

def _draw_quarter(bw: np.ndarray, cx: float, cy: float, sp: float, stem_down: bool = False) -> None:
    cv2.ellipse(bw, (int(round(cx)), int(round(cy))), (int(round(0.62 * sp)), int(round(0.45 * sp))),
                -20, 0, 360, 255, -1)
    sw = max(2, int(round(0.14 * sp)))
    if stem_down:
        sx = int(round(cx - 0.58 * sp))
        cv2.line(bw, (sx, int(round(cy))), (sx, int(round(cy + 3.4 * sp))), 255, sw)
    else:
        sx = int(round(cx + 0.58 * sp))
        cv2.line(bw, (sx, int(round(cy))), (sx, int(round(cy - 3.4 * sp))), 255, sw)


def _draw_repeat_bar(bw: np.ndarray, x: float, top: float, bottom: float, sp: float, kind: str) -> None:
    t_thin = max(2, int(round(0.14 * sp)))
    t_thick = max(4, int(round(0.42 * sp)))
    y0, y1 = int(round(top)), int(round(bottom))
    if kind == "|:":
        cv2.line(bw, (int(round(x)), y0), (int(round(x)), y1), 255, t_thick)
        cv2.line(bw, (int(round(x + 0.6 * sp)), y0), (int(round(x + 0.6 * sp)), y1), 255, t_thin)
        dx = int(round(x + 1.2 * sp))
    elif kind == ":|":
        cv2.line(bw, (int(round(x - 0.6 * sp)), y0), (int(round(x - 0.6 * sp)), y1), 255, t_thin)
        cv2.line(bw, (int(round(x)), y0), (int(round(x)), y1), 255, t_thick)
        dx = int(round(x - 1.2 * sp))
    elif kind == ":|:":
        cv2.line(bw, (int(round(x - 0.5 * sp)), y0), (int(round(x - 0.5 * sp)), y1), 255, t_thin)
        cv2.line(bw, (int(round(x)), y0), (int(round(x)), y1), 255, t_thick)
        cv2.line(bw, (int(round(x + 0.5 * sp)), y0), (int(round(x + 0.5 * sp)), y1), 255, t_thin)
        for sx in (int(round(x - 1.1 * sp)), int(round(x + 1.1 * sp))):
            for sy in (int(round(top + 1.5 * sp)), int(round(top + 2.5 * sp))):
                cv2.circle(bw, (sx, sy), max(2, int(round(0.2 * sp))), 255, -1)
        return
    else:
        cv2.line(bw, (int(round(x)), y0), (int(round(x)), y1), 255, t_thin)
        return
    for sy in (int(round(top + 1.5 * sp)), int(round(top + 2.5 * sp))):
        cv2.circle(bw, (dx, sy), max(2, int(round(0.2 * sp))), 255, -1)


def _draw_fermata(bw: np.ndarray, cx: float, cy: float, sp: float, upright: bool = True) -> None:
    rx, ry = int(round(0.9 * sp)), int(round(0.65 * sp))
    t = max(2, int(round(0.16 * sp)))
    if upright:
        cv2.ellipse(bw, (int(round(cx)), int(round(cy))), (rx, ry), 0, 180, 360, 255, t)
        cv2.circle(bw, (int(round(cx)), int(round(cy - 0.12 * sp))), max(2, int(round(0.2 * sp))), 255, -1)
    else:
        cv2.ellipse(bw, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 180, 255, t)
        cv2.circle(bw, (int(round(cx)), int(round(cy + 0.12 * sp))), max(2, int(round(0.2 * sp))), 255, -1)


def _draw_volta(bw: np.ndarray, x0: float, x1: float, y_top: float, sp: float, digit: str) -> None:
    t = max(2, int(round(0.15 * sp)))
    ix0, ix1 = int(round(x0)), int(round(x1))
    iy0, iy1 = int(round(y_top)), int(round(y_top + 1.4 * sp))
    cv2.line(bw, (ix0, iy0), (ix0, iy1), 255, t)
    cv2.line(bw, (ix0, iy0), (ix1, iy0), 255, t)
    cv2.putText(bw, digit, (ix0 + int(round(0.45 * sp)), iy0 + int(round(1.25 * sp))),
                cv2.FONT_HERSHEY_SIMPLEX, sp / 24.0, 255, max(2, int(round(0.14 * sp))), cv2.LINE_AA)


def _draw_segno(bw: np.ndarray, cx: float, cy: float, sp: float) -> None:
    icx, icy = int(round(cx)), int(round(cy))
    cv2.putText(bw, "S", (icx - int(round(0.45 * sp)), icy + int(round(0.65 * sp))),
                cv2.FONT_HERSHEY_SIMPLEX, sp / 18.0, 255, max(2, int(round(0.15 * sp))), cv2.LINE_AA)
    cv2.line(bw, (icx - int(round(0.45 * sp)), icy + int(round(0.85 * sp))),
             (icx + int(round(0.45 * sp)), icy - int(round(0.85 * sp))), 255, max(2, int(round(0.13 * sp))))
    r = max(3, int(round(0.19 * sp)))
    cv2.circle(bw, (icx - int(round(0.9 * sp)), icy), r, 255, -1)
    cv2.circle(bw, (icx + int(round(0.9 * sp)), icy), r, 255, -1)


def test_cv_detects_repeats_voltas_fermatas_and_segno():
    sp = 16.0
    top = 120.0
    lines = [top + i * sp for i in range(5)]
    bottom = lines[-1]
    staff = cvstaff.Staff(lines, 40, 1020, sp, 1.5, 0, 0)
    bw = np.zeros((300, 1060), np.uint8)

    # Clef placeholder at header (tall stroke on left so header_end < 100)
    cv2.rectangle(bw, (60, int(top - sp)), (78, int(bottom + sp)), 255, -1)

    # Measure 0: repeat start |:, segno above, note G4 with upright fermata
    _draw_repeat_bar(bw, 130, top, bottom, sp, "|:")
    _draw_segno(bw, 130, top - 2.3 * sp, sp)
    _draw_quarter(bw, 200, staff.y_of(2), sp, stem_down=False)
    _draw_fermata(bw, 200, top - 1.5 * sp, sp, upright=True)

    # Measure 1 (volta 1): single bar at 260, note A4, repeat end :| at 420
    _draw_repeat_bar(bw, 260, top, bottom, sp, "|")
    _draw_volta(bw, 260, 415, top - 3.6 * sp, sp, "1")
    _draw_quarter(bw, 330, staff.y_of(3), sp, stem_down=False)
    _draw_repeat_bar(bw, 420, top, bottom, sp, ":|")

    # Measure 2 (volta 2): note B4 with inverted fermata below staff, repeat end :| at 580
    _draw_volta(bw, 425, 575, top - 3.6 * sp, sp, "2")
    _draw_quarter(bw, 500, staff.y_of(4), sp, stem_down=True)
    _draw_fermata(bw, 500, bottom + 1.5 * sp, sp, upright=False)
    _draw_repeat_bar(bw, 580, top, bottom, sp, ":|")

    # Measure 3 (volta 3): note C5, double-repeat :|: at 740 (opens repeat for m4)
    _draw_volta(bw, 585, 735, top - 3.6 * sp, sp, "3")
    _draw_quarter(bw, 660, staff.y_of(5), sp, stem_down=True)
    _draw_repeat_bar(bw, 740, top, bottom, sp, ":|:")

    # Measure 4: note D5, repeat end :| at 880
    _draw_quarter(bw, 810, staff.y_of(6), sp, stem_down=True)
    _draw_repeat_bar(bw, 880, top, bottom, sp, ":|")

    comps = cvsym.extract_components(bw, sp)
    res = cvsym.analyze_staff(staff, comps, [], 1, 0)

    bars = [it for it in res.items if it.kind == "bar"]
    notes = [it for it in res.items if it.kind == "note"]
    assert [b.bar_kind for b in bars] == ["|:", "|", ":|", ":|", ":|:", ":|"]
    assert [n.fermata for n in notes] == [True, False, True, False, False]
    assert bars[0].segno is True
    assert [b.volta for b in bars[:4]] == [None, 1, 2, 3]
    assert {m["kind"] for m in res.marks} >= {"bar", "fermata", "volta", "segno"}

    # Assemble -> expanded_events -> ABC / MusicXML
    voice = build_voice([(res, 1, 0)], KeySignature(0), [])
    assert [m.volta for m in voice.measures] == [None, 1, 2, 3, None]
    assert voice.measures[0].repeat_start and voice.measures[0].segno
    assert voice.measures[1].repeat_end
    assert voice.measures[2].repeat_end
    assert voice.measures[3].repeat_end
    assert voice.measures[4].repeat_start and voice.measures[4].repeat_end

    assert [e.pitch.name for e in voice.expanded_events()] == ["G4", "A4", "G4", "B4", "G4", "C5", "D5", "D5"]

    score = Score(meter=Meter(4, 4), key=KeySignature(0), voices=[voice])
    abc = export(score, "abc")
    assert "|: !segno! !fermata!G | [1 A :| [2 !fermata!B :| [3 c :|" in abc
    assert "|: d :|" in abc
    xml = _parse_xml(export(score, "musicxml"))
    assert len(xml.findall("part/measure//fermata")) == 2
    assert len(xml.findall("part/measure/barline/ending[@type='start']")) == 3


def test_cv_multi_measure_volta_bracket():
    sp = 16.0
    top = 120.0
    lines = [top + i * sp for i in range(5)]
    bottom = lines[-1]
    staff = cvstaff.Staff(lines, 40, 860, sp, 1.5, 0, 0)
    bw = np.zeros((260, 900), np.uint8)
    cv2.rectangle(bw, (60, int(top - sp)), (78, int(bottom + sp)), 255, -1)

    _draw_quarter(bw, 140, staff.y_of(2), sp)
    _draw_repeat_bar(bw, 200, top, bottom, sp, "|")
    _draw_volta(bw, 200, 495, top - 3.6 * sp, sp, "1")
    _draw_quarter(bw, 270, staff.y_of(3), sp)
    _draw_repeat_bar(bw, 350, top, bottom, sp, "|")
    _draw_quarter(bw, 420, staff.y_of(4), sp)
    _draw_repeat_bar(bw, 500, top, bottom, sp, ":|")
    _draw_volta(bw, 505, 650, top - 3.6 * sp, sp, "2")
    _draw_quarter(bw, 580, staff.y_of(5), sp)
    _draw_repeat_bar(bw, 660, top, bottom, sp, "|")

    comps = cvsym.extract_components(bw, sp)
    res = cvsym.analyze_staff(staff, comps, [], 1, 0)
    voice = build_voice([(res, 1, 0)], KeySignature(0), [])
    assert [m.volta for m in voice.measures] == [None, 1, 1, 2]
    assert [e.pitch.name for e in voice.expanded_events()] == ["G4", "A4", "B4", "G4", "C5"]
