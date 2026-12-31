"""Tests for Finnish & English chord parsing, voicings, MusicXML/ABC/MIDI export, and hymn 30 regression."""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from music_reader.chords import (
    chord_midi_pitches,
    is_chord_symbol,
    parse_chord_symbol,
    score_uses_finnish_h,
)
from music_reader.edit import event_map, set_chord
from music_reader.export import export
from music_reader.export.midi import export_midi_bytes
from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from music_reader.mobile_bridge import MobileSession, deserialize_score, serialize_score
from tools.bench_satb import parse_midi_events


def test_parse_finnish_and_english_chords():
    # English chords
    em = parse_chord_symbol("Em")
    assert em is not None and em.root_step == "E" and em.root_alter == 0 and em.kind == "minor"
    bb = parse_chord_symbol("Bbmaj7")
    assert bb is not None and bb.root_step == "B" and bb.root_alter == -1 and bb.kind == "major-seventh"
    slash = parse_chord_symbol("D/F♯")
    assert slash is not None and slash.display == "D/F#" and slash.bass_step == "F" and slash.bass_alter == 1

    # Finnish H = B natural; bare B = Bb when score uses H
    h7 = parse_chord_symbol("H7")
    assert h7 is not None and h7.root_step == "B" and h7.root_alter == 0 and h7.uses_finnish_h is True
    assert score_uses_finnish_h(["D", "H7", "Em"]) is True

    b_fi = parse_chord_symbol("B", finnish_h=True)
    b_en = parse_chord_symbol("B", finnish_h=False)
    assert b_fi is not None and b_fi.root_step == "B" and b_fi.root_alter == -1
    assert b_en is not None and b_en.root_step == "B" and b_en.root_alter == 0

    fis = parse_chord_symbol("Fism")
    assert fis is not None and fis.root_step == "F" and fis.root_alter == 1 and fis.kind == "minor"

    # Non-chords rejected
    assert not is_chord_symbol("Maa")
    assert not is_chord_symbol("Fine")
    assert not is_chord_symbol("D.C.")

    # Voicings produce clean multi-note MIDI pitches
    d_notes = chord_midi_pitches("D")
    assert len(d_notes) >= 3 and 50 in d_notes  # D3/D2 bass/root present


def test_chord_export_musicxml_abc_midi_and_mobile_bridge(tmp_path: Path):
    m0 = Measure(
        0,
        clef="treble",
        events=[
            Event("note", F(1, 2), Pitch.parse("D4"), chord="D"),
            Event("note", F(1, 2), Pitch.parse("B4"), chord="H7"),
        ],
    )
    m1 = Measure(
        1,
        clef="treble",
        events=[
            Event("note", F(1, 2), Pitch.parse("G4"), chord="Em"),
            Event("note", F(1, 2), Pitch.parse("F#4"), chord="D/F#"),
        ],
    )
    score = Score(meter=Meter(4, 4), key=KeySignature(2), voices=[Voice("1", "Melody", [m0, m1])])

    abc = export(score, "abc", title="ChordsTest")
    assert '"D"D2 "H7"B2 | "Em"G2 "D/F#"F2' in abc

    xml = export(score, "musicxml", title="ChordsTest")
    root = ET.fromstring(xml.split('dtd">\n', 1)[1])
    harms = root.findall("part/measure/harmony")
    assert len(harms) == 4
    assert harms[1].find("root/root-step").text == "B"
    assert harms[1].find("root/root-step").get("text") == "H"
    assert harms[3].find("bass/bass-step").text == "F"
    assert harms[3].find("bass/bass-alter").text == "1"

    # MIDI includes dedicated Chords track when include_chords=True, and omits when False
    mid_with = tmp_path / "with_chords.mid"
    mid_without = tmp_path / "without_chords.mid"
    mid_with.write_bytes(export_midi_bytes(score, tempo_bpm=120.0, include_chords=True))
    mid_without.write_bytes(export_midi_bytes(score, tempo_bpm=120.0, include_chords=False))
    assert len(parse_midi_events(mid_with)) == 2   # Melody + Chords track
    assert len(parse_midi_events(mid_without)) == 1

    # Edit API + MobileSession serialization round-trip
    assert event_map(score)["v0-m0-e1"]["chord"] == "H7"
    set_chord(score, "v0-m0-e1", "Hm")
    restored = deserialize_score(serialize_score(score))
    assert restored.melody.measures[0].events[1].chord == "Hm"

    sess = MobileSession()
    sess.score = score
    payload = sess._build_sync_payload(score)
    assert payload["has_chords"] is True
    assert payload["chord_channel"] == 1
    assert len(payload["chord_timemap"]) >= 12


def test_virsikirja_030_em_stem_isolation_and_chords():
    p = Path(r"C:\Users\jsilv\musicus-data\sources\virsikirja\virsikirja-030\score.png")
    if not p.exists():
        pytest.skip("external virsikirja corpus not present")
    from music_reader.backends import RecognitionOptions, get_backend
    from music_reader.pdfinput import Document

    res = get_backend("classical").recognize(Document(p), RecognitionOptions(lyrics_mode="auto"))
    # Measure 10 ("Em" above A4 on "kaut-ta") must NOT be halved to a 16th note!
    incomp = [d for d in res.score.diagnostics if d.code in ("MEASURE_INCOMPLETE", "MEASURE_OVERFULL")]
    assert len(incomp) == 0
    chords = [e.chord for e in res.score.melody.events() if e.chord]
    assert "Em" in chords
    assert "H7" in chords
    assert "Hm" in chords
    assert "D/F#" in chords
    assert len(chords) >= 18
