"""MusicXML 4.0 (score-partwise) exporter: lets another program (or MuseScore, anno-api's renderer)
re-engrave the melody in any layout. Works purely from the Music IR."""
from __future__ import annotations

from fractions import Fraction
from xml.etree import ElementTree as ET

from ..chords import parse_chord_symbol, score_uses_finnish_h
from ..ir import Score

_TYPES = {Fraction(1): "whole", Fraction(1, 2): "half", Fraction(1, 4): "quarter", Fraction(1, 8): "eighth",
          Fraction(1, 16): "16th", Fraction(1, 32): "32nd"}
DIVISIONS = 16  # per quarter note (resolves 64th notes and dotted 32nds)


def _base_and_dots(d: Fraction):
    for dots in range(0, 3):
        base = d / (2 - Fraction(1, 2**dots))
        if base in _TYPES:
            return _TYPES[base], dots
    return None, 0


def _write_clef(at: ET.Element, active_clef: str) -> None:
    clef = ET.SubElement(at, "clef")
    if active_clef == "bass":
        ET.SubElement(clef, "sign").text = "F"
        ET.SubElement(clef, "line").text = "4"
    elif active_clef == "treble_8":
        ET.SubElement(clef, "sign").text = "G"
        ET.SubElement(clef, "line").text = "2"
        ET.SubElement(clef, "clef-octave-change").text = "-1"
    elif len(active_clef) == 2 and active_clef[0] in ("c", "f") and active_clef[1] in "1234":
        ET.SubElement(clef, "sign").text = active_clef[0].upper()
        ET.SubElement(clef, "line").text = active_clef[1]
    else:
        ET.SubElement(clef, "sign").text = "G"
        ET.SubElement(clef, "line").text = "2"


def _midi_channel(voice_idx: int) -> int:
    """1-based MIDI channel (1..16), skipping GM percussion channel 10."""
    ch = (voice_idx % 15) + 1
    return ch + 1 if ch >= 10 else ch


def _write_harmony(me: ET.Element, chord_text: str, *, finnish_h: bool = False) -> None:
    parsed = parse_chord_symbol(chord_text, finnish_h=finnish_h)
    if parsed is None:
        return
    h = ET.SubElement(me, "harmony", placement="above")
    rt = ET.SubElement(h, "root")
    # Preserve Finnish "H" display text cleanly via root-step text attribute when supported,
    # while keeping valid MusicXML 4.0 root-step ("B").
    if parsed.uses_finnish_h and parsed.display.startswith("H"):
        ET.SubElement(rt, "root-step", text="H").text = parsed.root_step
    else:
        ET.SubElement(rt, "root-step").text = parsed.root_step
    if parsed.root_alter:
        ET.SubElement(rt, "root-alter").text = str(parsed.root_alter)
    kind_attrib = {"text": parsed.kind_text} if parsed.kind_text else {"text": ""}
    ET.SubElement(h, "kind", **kind_attrib).text = parsed.kind
    if parsed.bass_step is not None:
        bs = ET.SubElement(h, "bass")
        if parsed.uses_finnish_h and "/H" in parsed.display:
            ET.SubElement(bs, "bass-step", text="H").text = parsed.bass_step
        else:
            ET.SubElement(bs, "bass-step").text = parsed.bass_step
        if parsed.bass_alter:
            ET.SubElement(bs, "bass-alter").text = str(parsed.bass_alter)


def _write_part(root: ET.Element, part_id: str, voice_idx: int, voice, score: Score, *, finnish_h: bool = False) -> None:
    part = ET.SubElement(root, "part", id=part_id)
    meter = score.meter
    measures = voice.measures if voice else []
    in_word: dict[int, bool] = {}
    active_fifths = score.key.fifths
    active_clef = "treble"
    for idx, m in enumerate(measures):
        prev_volta = measures[idx - 1].volta if idx > 0 else None
        next_volta = measures[idx + 1].volta if idx + 1 < len(measures) else None
        volta_start = m.volta is not None and m.volta != prev_volta
        volta_stop = m.volta is not None and m.volta != next_volta
        me = ET.SubElement(part, "measure", number=str(m.index + 1))
        if m.index == 0:
            at = ET.SubElement(me, "attributes")
            ET.SubElement(at, "divisions").text = str(DIVISIONS)
            key = ET.SubElement(at, "key")
            init_fifths = m.key_fifths if m.key_fifths is not None else score.key.fifths
            active_fifths = init_fifths
            ET.SubElement(key, "fifths").text = str(init_fifths)
            ET.SubElement(key, "mode").text = score.key.mode
            if meter:
                t = ET.SubElement(at, "time")
                ET.SubElement(t, "beats").text = str(meter.numerator)
                ET.SubElement(t, "beat-type").text = str(meter.denominator)
            active_clef = m.clef or "treble"
            _write_clef(at, active_clef)
        else:
            key_changed = m.key_fifths is not None and m.key_fifths != active_fifths
            clef_changed = m.clef is not None and m.clef != active_clef
            if key_changed or clef_changed:
                at = ET.SubElement(me, "attributes")
                if key_changed:
                    active_fifths = m.key_fifths
                    key = ET.SubElement(at, "key")
                    ET.SubElement(key, "fifths").text = str(active_fifths)
                    ET.SubElement(key, "mode").text = "major"
                if clef_changed:
                    active_clef = m.clef
                    _write_clef(at, active_clef)
        if m.repeat_start or volta_start:
            bl = ET.SubElement(me, "barline", location="left")
            if volta_start:
                ET.SubElement(bl, "ending", number=str(m.volta), type="start")
            if m.repeat_start:
                ET.SubElement(bl, "repeat", direction="forward")
        if m.segno:
            dr = ET.SubElement(me, "direction", placement="above")
            dt = ET.SubElement(dr, "direction-type")
            ET.SubElement(dt, "segno")
            ET.SubElement(dr, "sound", segno="segno")
        run = 0  # events of the open tuplet still to come
        for e_idx, e in enumerate(m.events):
            if e.chord:
                _write_harmony(me, e.chord, finnish_h=finnish_h)
            base_id = f"v{voice_idx}-m{idx}-e{e_idx}"
            for g_idx, g in enumerate(e.graces):  # a grace note has no duration; MusicXML wants it in front of the note it leans on
                gn = ET.SubElement(me, "note", id=f"{base_id}-g{g_idx}")
                ET.SubElement(gn, "grace", slash="yes")
                gp = ET.SubElement(gn, "pitch")
                ET.SubElement(gp, "step").text = g.step
                if g.alter:
                    ET.SubElement(gp, "alter").text = str(g.alter)
                ET.SubElement(gp, "octave").text = str(g.octave)
                ET.SubElement(gn, "type").text = "eighth"
            n = ET.SubElement(me, "note", id=base_id)
            if e.kind == "rest":
                ET.SubElement(n, "rest")
            else:
                p = ET.SubElement(n, "pitch")
                ET.SubElement(p, "step").text = e.pitch.step
                if e.pitch.alter:
                    ET.SubElement(p, "alter").text = str(e.pitch.alter)
                ET.SubElement(p, "octave").text = str(e.pitch.octave)
            ticks = e.duration * 4 * DIVISIONS
            ET.SubElement(n, "duration").text = str(int(ticks)) if ticks.denominator == 1 else str(round(float(ticks)))
            if e.tie_stop:
                ET.SubElement(n, "tie", type="stop")
            if e.tie_start:
                ET.SubElement(n, "tie", type="start")
            written = e.duration * e.tuplet[0] / e.tuplet[1] if e.tuplet else e.duration
            tname, dots = _base_and_dots(written)
            if tname:
                ET.SubElement(n, "type").text = tname
                for _ in range(dots):
                    ET.SubElement(n, "dot")
            tuplet_type = None
            if e.tuplet:
                tm = ET.SubElement(n, "time-modification")
                ET.SubElement(tm, "actual-notes").text = str(e.tuplet[0])
                ET.SubElement(tm, "normal-notes").text = str(e.tuplet[1])
                if run == 0:
                    run, tuplet_type = e.tuplet[0], "start"
                run -= 1
                if run == 0 and tuplet_type is None:
                    tuplet_type = "stop"
            if e.tie_start or e.tie_stop or e.slur_start or e.slur_stop or tuplet_type or e.fermata:
                nt = ET.SubElement(n, "notations")
                if tuplet_type:
                    ET.SubElement(nt, "tuplet", type=tuplet_type)
                if e.tie_stop:
                    ET.SubElement(nt, "tied", type="stop")
                if e.tie_start:
                    ET.SubElement(nt, "tied", type="start")
                if e.slur_stop:
                    ET.SubElement(nt, "slur", type="stop", number="1")
                if e.slur_start:
                    ET.SubElement(nt, "slur", type="start", number="1")
                if e.fermata:
                    ET.SubElement(nt, "fermata")
            if e.kind == "note":
                for v_idx, raw_syl in enumerate(e.lyrics, start=1):
                    if not raw_syl or raw_syl == "*":
                        continue
                    if raw_syl == "_":
                        ly_el = ET.SubElement(n, "lyric", number=str(v_idx))
                        ET.SubElement(ly_el, "extend")
                        continue
                    has_trailing_hyphen = raw_syl.endswith("-") and len(raw_syl) > 1
                    clean = raw_syl.strip("-")
                    if not clean:
                        continue
                    if in_word.get(v_idx, False):
                        syllabic = "middle" if has_trailing_hyphen else "end"
                    else:
                        syllabic = "begin" if has_trailing_hyphen else "single"
                    in_word[v_idx] = has_trailing_hyphen
                    ly_el = ET.SubElement(n, "lyric", number=str(v_idx))
                    ET.SubElement(ly_el, "syllabic").text = syllabic
                    ET.SubElement(ly_el, "text").text = clean
        for label, attr in ((m.fine, ("Fine", {"fine": "yes"})),
                            (m.da_capo, ("D.C.", {"dacapo": "yes"})),
                            (m.dal_segno, ("D.S.", {"dalsegno": "segno"}))):
            if label:
                dr = ET.SubElement(me, "direction", placement="above")
                dt = ET.SubElement(dr, "direction-type")
                ET.SubElement(dt, "words").text = attr[0]
                ET.SubElement(dr, "sound", **attr[1])
        if m.repeat_end or volta_stop:
            bl = ET.SubElement(me, "barline", location="right")
            if volta_stop:
                ET.SubElement(bl, "ending", number=str(m.volta), type="stop")
            if m.repeat_end:
                ET.SubElement(bl, "repeat", direction="backward")


def export_musicxml(score: Score, title: str | None = None, midi_program: int = 53) -> str:
    root = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = title or score.metadata.get("title") or "Untitled"
    plist = ET.SubElement(root, "part-list")
    voices = score.voices if len(score.voices) > 1 else [score.melody]
    for v_idx, voice in enumerate(voices):
        pid = f"P{v_idx + 1}"
        iid = f"{pid}-I1"
        sp = ET.SubElement(plist, "score-part", id=pid)
        pname = (
            voice.label
            if (len(score.voices) > 1 and voice and voice.label)
            else ("Melody" if len(voices) == 1 else f"Voice {v_idx + 1}")
        )
        # Omit the left-margin "Melody" label on single-voice scores so system 1 aligns flush
        # with systems 2+; keep compact part labels for multi-voice SATB scores.
        if len(voices) == 1:
            ET.SubElement(sp, "part-name", {"print-object": "no"}).text = pname
        else:
            ET.SubElement(sp, "part-name").text = pname
            ET.SubElement(sp, "part-abbreviation").text = pname[0] if pname else f"V{v_idx + 1}"
        si = ET.SubElement(sp, "score-instrument", id=iid)
        ET.SubElement(si, "instrument-name").text = pname
        mi = ET.SubElement(sp, "midi-instrument", id=iid)
        ET.SubElement(mi, "midi-channel").text = str(_midi_channel(v_idx))
        ET.SubElement(mi, "midi-program").text = str(midi_program)
    finnish_h = score_uses_finnish_h(
        [e.chord for v in voices if v is not None for e in v.events() if e.chord]
    )
    for v_idx, voice in enumerate(voices):
        _write_part(root, f"P{v_idx + 1}", v_idx, voice, score, finnish_h=finnish_h)
    ET.indent(root)
    body = ET.tostring(root, encoding="unicode")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n' + body + "\n")
