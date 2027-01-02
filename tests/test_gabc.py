"""Unit and round-trip tests for the Gregorian GABC exporter."""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pytest

from music_reader.assemble import CLEF_BASE
from music_reader.cli import main as cli_main
from music_reader.export import EXPORTERS, EXTENSIONS, export
from music_reader.export.gabc import export_gabc
from music_reader.ir import Event, KeySignature, Measure, Pitch, Score, Voice

_GABC_POS = {ch: i - 3 for i, ch in enumerate("abcdefghijklm")}


def _parse_gabc_midis(gabc_text: str) -> list[int]:
    """Minimal GABC pitch parser to verify exact MIDI round-trip."""
    body = gabc_text.split("%%", 1)[1] if "%%" in gabc_text else gabc_text
    body = re.sub(r"%[^\n]*", "", body)
    clef = "c4"
    key_b_flat = False
    active_acc: dict[int, int] = {}
    midis: list[int] = []
    for m in re.finditer(r"\(([^)]*)\)", body):
        tok = m.group(1)
        i = 0
        n = len(tok)
        while i < n:
            ch = tok[i]
            mc = re.match(r"([cf])(b?)([1-4])", tok[i:])
            if mc:
                clef = f"{mc.group(1)}{mc.group(3)}"
                key_b_flat = bool(mc.group(2))
                active_acc.clear()
                i += mc.end()
                continue
            if ch in (",", ";", ":"):
                if ch in (";", ":"):
                    active_acc.clear()
                i += 1
                continue
            if ch.lower() in _GABC_POS:
                pos = _GABC_POS[ch.lower()]
                nxt = tok[i + 1] if i + 1 < n else ""
                if nxt in ("x", "y", "#"):
                    active_acc[CLEF_BASE[clef] + pos] = {"x": -1, "y": 0, "#": 1}[nxt]
                    i += 2
                    continue
                d = CLEF_BASE[clef] + pos
                if d in active_acc:
                    alt = active_acc[d]
                elif key_b_flat and (d % 7 == 6):
                    alt = -1
                else:
                    alt = 0
                midis.append(Pitch.from_diatonic(d, alt).midi)
                i += 1
                while i < n and tok[i] in ".~<>vVsSwWoOq'_rR0123456789":
                    i += 1
                continue
            i += 1
    return midis


def _note(pitch_str: str, *, dots: int = 0, lyrics: list[str] | None = None) -> Event:
    return Event(
        kind="note",
        duration=Fraction(1, 4),
        pitch=Pitch.parse(pitch_str),
        dots=dots,
        lyrics=lyrics or [],
    )


def test_gabc_registered_and_basic_chant():
    assert "gabc" in EXPORTERS
    assert EXTENSIONS["gabc"] == "gabc"

    # Under c4: G3=g, A3=h, B3=i, C4=j
    m0 = Measure(0, clef="c4", divisio="major", events=[_note("G3"), _note("A3"), _note("B3")])
    m1 = Measure(1, divisio="finalis", events=[_note("C4", dots=1), _note("A3")])
    score = Score(voices=[Voice("1", "melody", [m0, m1])], notation="chant")

    gabc = export(score, "gabc", title="Kyrie")
    assert gabc.startswith("name: Kyrie;\n%%\n")
    assert "(c4)" in gabc
    assert "(g)" in gabc and "(h)" in gabc and "(i)" in gabc
    assert "(j.)" in gabc
    assert "(:)" in gabc and "(::)" in gabc

    expected = [e.pitch.midi for e in score.melody.events()]
    assert _parse_gabc_midis(gabc) == expected


def test_gabc_lyrics_syllables_and_melismas():
    events = [
        _note("G3", lyrics=["Al-"]),
        _note("A3", lyrics=["*"]),
        _note("A3", lyrics=["le-"]),
        _note("B3", lyrics=["lú-"]),
        _note("C4", lyrics=["_"]),
        _note("A3", lyrics=["ia."]),
        _note("G3", lyrics=["Lau-"]),
        _note("F3", lyrics=["dem"]),
    ]
    m0 = Measure(0, clef="c4", divisio="finalis", events=events)
    score = Score(voices=[Voice("1", "melody", [m0])], notation="chant")

    gabc = export_gabc(score, title="Alleluia")
    body = gabc.split("%%\n", 1)[1].strip()
    assert "(c4) Al(gh)le(h)lú(ij)ia.(h) Lau(g)dem(f) (::)" == body
    assert _parse_gabc_midis(gabc) == [e.pitch.midi for e in events]


def test_gabc_key_flat_accidentals_and_clef_change():
    # Key B-flat (cb4): B3b needs no accidental, B3 natural emits iy, resets after major divisio
    m0 = Measure(
        0,
        clef="c4",
        divisio="major",
        events=[_note("A3"), _note("Bb3"), _note("B3"), _note("Bb3")],
    )
    # Mid-chant clef switch to f3: F3=h, G3=i, A3=j, Bb3=k (still flat from fb3)
    m1 = Measure(
        1,
        clef="f3",
        divisio="finalis",
        events=[_note("F3"), _note("G3"), _note("Bb3"), _note("A3")],
    )
    score = Score(
        key=KeySignature(-1),
        voices=[Voice("1", "melody", [m0, m1])],
        notation="chant",
    )

    gabc = export_gabc(score, title="Flat & Clef Test")
    assert "(cb4)" in gabc
    assert "iyi" in gabc  # B-natural after key B-flat
    assert "ixi" in gabc  # B-flat restored before divisio
    assert "(fb3)" in gabc
    expected = [e.pitch.midi for e in score.melody.events()]
    assert _parse_gabc_midis(gabc) == expected


def test_gabc_modern_score_auto_clef_and_cli(tmp_path: Path):
    # Modern 5-line melody (treble clef, high range) should cleanly map into GABC a..m
    m0 = Measure(0, clef="treble", events=[_note("G4"), _note("A4"), _note("B4"), _note("C5")])
    score = Score(voices=[Voice("1", "melody", [m0])], notation="modern")
    gabc = export_gabc(score, title="Hymn")
    assert "%%\n" in gabc
    assert "(::)" in gabc
    midis = _parse_gabc_midis(gabc)
    # Exact pitch classes / intervals preserved (possibly octave-shifted by -12 for 4-line range)
    assert [m % 12 for m in midis] == [e.pitch.midi % 12 for e in m0.events]

    # Verify CLI accepts -f gabc and infers format from .gabc extension
    from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf

    pdf = tmp_path / "mel.pdf"
    out = tmp_path / "mel.gabc"
    render_pdf(pdf, [[SystemSpec([StaffSpec(parse_measures("G4q A4q B4q C5q"))])]])
    rc = cli_main([str(pdf), "-o", str(out), "--lyrics-mode", "off"])
    assert rc == 0
    txt = out.read_text(encoding="utf-8")
    assert "name: mel;" in txt and "%%" in txt


def test_gabc_modern_sharp_key_transposes_cleanly_without_sharps():
    # D major melody with slurred (E4->C#4) and (A4->F#4) like Virsi 30:
    # transposes cleanly to C major (D->C, E->D, F#->E, C#->B) with zero '#' sharp glyphs,
    # while preserving exact melodic intervals and any true chromatic out-of-key accidental.
    m0 = Measure(
        0,
        clef="treble",
        events=[
            _note("D4", lyrics=["Maa"]),
            _note("E4", lyrics=["kau-"]),
            _note("C#4", lyrics=["*"]),
            _note("D4", lyrics=["nis,"]),
            _note("A4", lyrics=["kaut-"]),
            _note("F#4", lyrics=["*"]),
            _note("G4", lyrics=["ta"]),
        ],
    )
    score = Score(key=KeySignature(2), voices=[Voice("1", "melody", [m0])], notation="modern")
    gabc = export_gabc(score, title="Virsi 30")
    assert "#" not in gabc
    midis = _parse_gabc_midis(gabc)
    orig = [e.pitch.midi for e in m0.events]
    # Exact melodic intervals preserved
    assert [b - a for a, b in zip(midis, midis[1:])] == [b - a for a, b in zip(orig, orig[1:])]

    # Out-of-key chromatic flat-7 (C natural in D major) becomes B-flat (x) in C major
    m_chr = Measure(0, clef="treble", events=[_note("D4"), _note("C4"), _note("B3")])
    sc_chr = Score(key=KeySignature(2), voices=[Voice("1", "melody", [m_chr])], notation="modern")
    gabc_chr = export_gabc(sc_chr, title="Chromatic")
    assert "x" in gabc_chr.split("%%\n", 1)[1]
    midis_chr = _parse_gabc_midis(gabc_chr)
    orig_chr = [e.pitch.midi for e in m_chr.events]
    assert [b - a for a, b in zip(midis_chr, midis_chr[1:])] == [b - a for a, b in zip(orig_chr, orig_chr[1:])]


def test_gabc_roundtrip_gregobase_sample():
    gb_dir = Path(r"C:\Users\jsilv\musicus-data\sources\gregobase-liber")
    sample = gb_dir / "gb_0001.pdf"
    if not sample.exists():
        pytest.skip("external gregobase-liber corpus not present")
    from music_reader.backends import RecognitionOptions, get_backend
    from music_reader.pdfinput import Document

    res = get_backend("classical").recognize(Document(sample), RecognitionOptions(notation="auto"))
    gabc = export_gabc(res.score, title="Laudem Domini")
    omr_midis = [e.pitch.midi for e in res.score.melody.events() if e.kind == "note" and e.pitch]
    assert _parse_gabc_midis(gabc) == omr_midis
    assert "Al(" in gabc or "Laudem" in gabc
