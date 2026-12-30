"""Tests for deterministic MusicXML note IDs, per-voice MIDI channels, IR editing, and MIDI export."""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from music_reader.cli import main as cli_main
from music_reader.edit import (
    delete_event,
    event_map,
    get_event,
    insert_note,
    nudge_pitch,
    parse_event_id,
    set_accidental,
    set_duration,
    set_lyric,
    set_pitch,
    toggle_dot,
)
from music_reader.export import export
from music_reader.export.midi import export_midi_bytes, export_midi_timemap
from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Source, Voice
from tools.bench_satb import parse_midi_events


def _satb_score() -> Score:
    s = Voice(
        "S",
        "Soprano",
        [
            Measure(
                0,
                clef="treble",
                events=[
                    Event("note", F(1, 4), Pitch.parse("G4"), source=Source(1, (10, 20, 30, 40)), lyrics=["Glo-"]),
                    Event("note", F(1, 4), Pitch.parse("A4"), tie_start=True, source=Source(1, (50, 20, 70, 40)), lyrics=["ri-"]),
                    Event("note", F(1, 2), Pitch.parse("A4"), tie_stop=True, source=Source(1, (90, 20, 110, 40)), lyrics=["_"]),
                ],
            ),
        ],
    )
    a = Voice(
        "A",
        "Alto",
        [
            Measure(
                0,
                clef="treble",
                events=[
                    Event("note", F(1, 2), Pitch.parse("D4")),
                    Event("note", F(1, 2), Pitch.parse("F#4")),
                ],
            ),
        ],
    )
    t = Voice(
        "T",
        "Tenor",
        [
            Measure(
                0,
                clef="treble_8",
                events=[
                    Event("note", F(1, 2), Pitch.parse("B3")),
                    Event("note", F(1, 2), Pitch.parse("D4")),
                ],
            ),
        ],
    )
    b = Voice(
        "B",
        "Bass",
        [
            Measure(
                0,
                clef="bass",
                events=[
                    Event("note", F(1, 2), Pitch.parse("G2")),
                    Event("note", F(1, 2), Pitch.parse("D3")),
                ],
            ),
        ],
    )
    return Score(meter=Meter(4, 4), key=KeySignature(1), voices=[s, a, t, b])


def test_musicxml_note_ids_and_per_voice_midi_channels():
    score = _satb_score()
    xml = export(score, "musicxml", title="Chorale")
    root = ET.fromstring(xml.split('dtd">\n', 1)[1])

    # 4 SATB score-parts with distinct 1-based MIDI channels 1..4
    channels = [el.text for el in root.findall("part-list/score-part/midi-instrument/midi-channel")]
    assert channels == ["1", "2", "3", "4"]
    programs = [el.text for el in root.findall("part-list/score-part/midi-instrument/midi-program")]
    assert programs == ["53", "53", "53", "53"]

    # Deterministic note IDs matching v{vi}-m{mi}-e{ei}
    parts = root.findall("part")
    assert [n.get("id") for n in parts[0].findall("measure/note")] == ["v0-m0-e0", "v0-m0-e1", "v0-m0-e2"]
    assert [n.get("id") for n in parts[3].findall("measure/note")] == ["v3-m0-e0", "v3-m0-e1"]


def test_ir_hand_tweaks_propagate_to_all_exporters():
    score = _satb_score()
    emap = event_map(score)
    assert emap["v0-m0-e0"]["pitch"] == "G4"
    assert emap["v0-m0-e0"]["source"]["bbox"] == [10, 20, 30, 40]
    assert parse_event_id("v3-m0-e1") == (3, 0, 1)

    # Diatonic step down from G4 in G major (1 sharp) -> F#4!
    nudge_pitch(score, "v0-m0-e0", diatonic_steps=-1)
    assert get_event(score, "v0-m0-e0").pitch == Pitch.parse("F#4")

    # Accidental tweak -> F natural
    set_accidental(score, "v0-m0-e0", 0)
    assert get_event(score, "v0-m0-e0").pitch == Pitch.parse("F4")

    # Duration & dot toggle + lyric edit
    set_duration(score, "v0-m0-e0", F(1, 4))
    toggle_dot(score, "v0-m0-e0")
    assert get_event(score, "v0-m0-e0").duration == F(3, 8)
    assert get_event(score, "v0-m0-e0").dots == 1
    assert get_event(score, "v0-m0-e1").onset == F(3, 8)

    set_lyric(score, "v0-m0-e0", "Lau-")
    set_pitch(score, "v3-m0-e0", "A2")

    # Insert & delete
    new_id, _ = insert_note(score, voice_idx=3, measure_idx=0, index=1, pitch="B2", duration="1/4")
    assert new_id == "v3-m0-e1"
    assert len(score.voices[3].measures[0].events) == 3
    delete_event(score, "v3-m0-e1")
    assert len(score.voices[3].measures[0].events) == 2

    # All 3 text exporters reflect the tweaks cleanly
    abc = export(score, "abc")
    mxml = export(score, "musicxml")
    gabc = export(score, "gabc")
    assert "=F" in abc and "Lau-" in abc
    assert "<text>Lau</text>" in mxml
    assert "Lau(" in gabc


def test_midi_export_channels_ties_voice_selection_and_timemap(tmp_path: Path):
    score = _satb_score()

    # Full 4-voice SATB MIDI
    data = export_midi_bytes(score, tempo_bpm=120.0)
    assert data[:4] == b"MThd"
    mid_path = tmp_path / "satb.mid"
    mid_path.write_bytes(data)
    tracks = parse_midi_events(mid_path)
    assert len(tracks) == 4
    # Soprano has G4 (67) + tied A4 (69) merged into ONE note-on!
    assert [p for _, p in tracks[0]] == [67, 69]
    # Bass has G2 (43) + D3 (50)
    assert [p for _, p in tracks[3]] == [43, 50]

    # Voice solo/subset selection: only Soprano (0) and Bass (3)
    sub_path = tmp_path / "sb.mid"
    sub_path.write_bytes(export_midi_bytes(score, tempo_bpm=120.0, voices=[0, 3]))
    sub_tracks = parse_midi_events(sub_path)
    assert len(sub_tracks) == 2
    assert [p for _, p in sub_tracks[0]] == [67, 69]
    assert [p for _, p in sub_tracks[1]] == [43, 50]

    # Exact millisecond timemap at 120 BPM (1 quarter = 500 ms)
    tmap = {row["id"]: row for row in export_midi_timemap(score, tempo_bpm=120.0)}
    assert tmap["v0-m0-e0"]["start_ms"] == 0.0
    assert tmap["v0-m0-e0"]["end_ms"] == 500.0
    assert tmap["v0-m0-e1"]["start_ms"] == 500.0
    assert tmap["v0-m0-e2"]["start_ms"] == 1000.0
    assert tmap["v0-m0-e2"]["end_ms"] == 2000.0
    assert tmap["v3-m0-e1"]["channel"] == 3
    assert tmap["v3-m0-e1"]["start_ms"] == 1000.0

    # CLI -o out.mid binary output
    from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf

    pdf = tmp_path / "tune.pdf"
    out_mid = tmp_path / "tune.mid"
    render_pdf(pdf, [[SystemSpec([StaffSpec(parse_measures("C4q D4q E4q F4q"))])]])
    rc = cli_main([str(pdf), "-o", str(out_mid), "--lyrics-mode", "off"])
    assert rc == 0
    assert out_mid.read_bytes()[:4] == b"MThd"
    assert [p for _, p in parse_midi_events(out_mid)[0]] == [60, 62, 64, 65]
