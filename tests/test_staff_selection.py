"""Tests for automatic melody-staff selection (ROADMAP #5)."""
import pytest

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.backends.classical import _score_staff, _select_melody_staff
from music_reader.cv.staff import Staff
from music_reader.cv.symbols import Item, StaffResult
from music_reader.pdfinput import Document

from tests.helpers import events, spec
from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf

pytestmark = pytest.mark.integration


def read(path, **opt):
    return get_backend("classical").recognize(Document(path), RecognitionOptions(**opt))


def test_staff2_melody_with_lyrics_beats_staff1_accompaniment(tmp_path):
    """Staff 2 (treble + lyrics) is chosen over Staff 1 (treble, no lyrics, lower range)."""
    path = tmp_path / "staff2_lyrics.pdf"
    acc = "C4h E4h | G3w"
    mel = "E4q G4q B4q D5q | C5w"
    render_pdf(
        path,
        [[SystemSpec([
            StaffSpec(parse_measures(acc), lyrics=False),
            StaffSpec(parse_measures(mel), lyrics=True),
        ])]],
    )
    res = read(path, meter="4/4")
    codes = [d.code for d in res.score.diagnostics]
    assert "AMBIGUOUS_MELODY_STAFF" not in codes
    assert res.score.selection["strategy"] == "scored"
    assert res.score.selection["staff"] == 2
    assert not res.score.selection["ambiguous"]
    assert events(res.score) == spec(mel)


def test_staff2_melody_with_lyrics_beats_higher_staff1_without_lyrics(tmp_path):
    """Even when Staff 1 has comparable/high treble notes, lyrics under Staff 2 win."""
    path = tmp_path / "staff2_lyrics_vs_high_acc.pdf"
    acc = "G4q B4q D5q F5q | E5w"
    mel = "E4q G4q A4q B4q | C5w"
    render_pdf(
        path,
        [[SystemSpec([
            StaffSpec(parse_measures(acc), lyrics=False),
            StaffSpec(parse_measures(mel), lyrics=True),
        ])]],
    )
    res = read(path, meter="4/4")
    assert "AMBIGUOUS_MELODY_STAFF" not in [d.code for d in res.score.diagnostics]
    assert res.score.selection["strategy"] == "scored"
    assert res.score.selection["staff"] == 2
    assert events(res.score) == spec(mel)


def test_staff2_higher_vocal_range_wins_without_lyrics(tmp_path):
    """Without lyrics, Staff 2 in vocal range (E4..D5) beats Staff 1 in low range (G3..C4)."""
    path = tmp_path / "staff2_range.pdf"
    acc = "G3h A3h | C4w"
    mel = "E4q G4q B4q D5q | C5w"
    render_pdf(
        path,
        [[SystemSpec([
            StaffSpec(parse_measures(acc), lyrics=False),
            StaffSpec(parse_measures(mel), lyrics=False),
        ])]],
    )
    res = read(path, meter="4/4")
    assert "AMBIGUOUS_MELODY_STAFF" not in [d.code for d in res.score.diagnostics]
    assert res.score.selection["strategy"] == "scored"
    assert res.score.selection["staff"] == 2
    assert events(res.score) == spec(mel)


def test_three_staves_treble_treble_bass_picks_staff2_melody(tmp_path):
    """In a 3-staff system (treble + treble+lyrics + bass), Staff 2 is chosen."""
    path = tmp_path / "three_staves.pdf"
    acc_top = "C4h E4h | G3w"
    mel = "E4q G4q B4q D5q | C5w"
    bass = "C3h G2h | C3w"
    render_pdf(
        path,
        [[SystemSpec([
            StaffSpec(parse_measures(acc_top), lyrics=False),
            StaffSpec(parse_measures(mel), lyrics=True),
            StaffSpec(parse_measures(bass), clef="bass", lyrics=False),
        ])]],
    )
    res = read(path, meter="4/4")
    assert "AMBIGUOUS_MELODY_STAFF" not in [d.code for d in res.score.diagnostics]
    assert res.score.selection["strategy"] == "scored"
    assert res.score.selection["staff"] == 2
    assert events(res.score) == spec(mel)


def _dummy_staff_result(clef: str, positions: list[int], stems: list[str]) -> StaffResult:
    staff = Staff(index=0, lines=[100.0, 116.0, 132.0, 148.0, 164.0], x0=50.0, x1=500.0, spacing=16.0, thickness=1.6)
    items = [
        Item(kind="note", x=100.0 + i * 30.0, bbox=(0, 0, 10, 10), conf=1.0, comp=i, pos=p, stem=s)
        for i, (p, s) in enumerate(zip(positions, stems))
    ]
    return StaffResult(staff=staff, clef=clef, items=items)


def test_unit_score_staff_prefers_upward_stems_and_treble():
    mel = _dummy_staff_result("treble", [2, 4, 5, 7], ["up", "up", "down", "down"])
    down_only = _dummy_staff_result("treble", [2, 4, 5, 7], ["down", "down", "down", "down"])
    bass = _dummy_staff_result("bass", [2, 4, 5, 7], ["up", "up", "down", "down"])

    assert _score_staff(mel, 0.0) > _score_staff(down_only, 0.0)
    assert _score_staff(mel, 0.0) > _score_staff(bass, 0.0)

    idx, kind = _select_melody_staff([down_only, mel], [0.0, 0.0])
    assert idx == 1 and kind == "scored"
