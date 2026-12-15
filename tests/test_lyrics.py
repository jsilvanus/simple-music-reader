"""Tests for lyrics tokenization, vector extraction, forced alignment, and ABC/MusicXML export."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from music_reader.backends import RecognitionOptions, get_backend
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
