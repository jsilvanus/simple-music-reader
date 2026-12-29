"""Two voices on one staff (soprano stems up, alto stems down): the voice option picks which one is the melody."""
import pytest

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.cli import main
from music_reader.pdfinput import Document

from tests.helpers import events, spec
from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf

pytestmark = pytest.mark.integration

# soprano / alto, thirds and wider, same rhythm
TWO = "G4/E4q A4/F4q B4/G4h | C5/A4q D5/B4q E5/C5h | D5/G4q C5/E4q B4/G4h"
SOPRANO = "G4q A4q B4h C5q D5q E5h D5q C5q B4h"
ALTO = "E4q F4q G4h A4q B4q C5h G4q E4q G4h"


@pytest.fixture(scope="module")
def two_voices(tmp_path_factory):
    path = tmp_path_factory.mktemp("voices") / "two.pdf"
    render_pdf(path, [[SystemSpec([StaffSpec(parse_measures(TWO))])]], sp=5.0, lyrics=False)
    return path


def read(path, **opt):
    return get_backend("classical").recognize(Document(path), RecognitionOptions(meter="4/4", **opt))


def test_top_voice_is_the_default_melody(two_voices):
    res = read(two_voices)
    assert events(res.score) == spec(SOPRANO)
    assert [d.code for d in res.score.diagnostics].count("CHORD_OR_POLYPHONY") == 1  # one note, not one per column


def test_bottom_voice_can_be_chosen(two_voices):
    assert events(read(two_voices, voice="bottom").score) == spec(ALTO)


def test_cli_voice_option(two_voices, tmp_path):
    out = tmp_path / "alto.abc"
    assert main([str(two_voices), "--meter", "4/4", "--voice", "bottom", "-o", str(out)]) == 0
    assert out.read_text().count("E") >= 1 and "CHORD_OR_POLYPHONY" in out.read_text()


def test_single_voice_is_untouched(tmp_path):
    path = tmp_path / "one.pdf"
    render_pdf(path, [[SystemSpec([StaffSpec(parse_measures(SOPRANO))])]], sp=5.0)
    res = read(path)
    assert "CHORD_OR_POLYPHONY" not in [d.code for d in res.score.diagnostics]


def test_satb_grand_staff_extracts_four_voices_and_exports_abc_and_musicxml(tmp_path):
    from xml.etree import ElementTree as ET
    from music_reader.export.abc import export_abc
    from music_reader.export.musicxml import export_musicxml

    sa = "G4/E4q A4/F4q B4/G4h | C5/A4q D5/B4q E5/C5h"
    tb = "B3/E3q B3/E3q B3/E3h | D4/G2q D4/G2q D4/G2h"
    path = tmp_path / "satb.pdf"
    render_pdf(
        path,
        [[SystemSpec([
            StaffSpec(parse_measures(sa), clef="treble", key_fifths=1, meter="4/4"),
            StaffSpec(parse_measures(tb), clef="bass", key_fifths=1, meter="4/4"),
        ])]],
        sp=5.0,
        lyrics=False,
    )
    res = get_backend("classical").recognize(Document(path), RecognitionOptions(voice="satb"))
    score = res.score
    assert [v.label for v in score.voices] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert not any(d.code == "CHORD_OR_POLYPHONY" for d in score.diagnostics)
    assert score.key.fifths == 1
    assert [e.pitch.name for e in score.voices[0].events()] == ["G4", "A4", "B4", "C5", "D5", "E5"]
    assert [e.pitch.name for e in score.voices[1].events()] == ["E4", "F#4", "G4", "A4", "B4", "C5"]
    assert [e.pitch.name for e in score.voices[2].events()] == ["B3", "B3", "B3", "D4", "D4", "D4"]
    assert [e.pitch.name for e in score.voices[3].events()] == ["E3", "E3", "E3", "G2", "G2", "G2"]

    abc = export_abc(score, title="SATB Test")
    assert 'V:S name="Soprano" clef=treble' in abc
    assert 'V:A name="Alto" clef=treble' in abc
    assert 'V:T name="Tenor" clef=bass' in abc
    assert 'V:B name="Bass" clef=bass' in abc

    xml = export_musicxml(score, title="SATB Test")
    root = ET.fromstring(xml.split('dtd">', 1)[1])
    assert [el.text for el in root.findall("part-list/score-part/part-name")] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert len(root.findall("part")) == 4
    clefs = [p.find("measure/attributes/clef/sign").text for p in root.findall("part")]
    assert clefs == ["G", "G", "F", "F"]


def test_satb_opposing_stems_separate_independent_rhythms():
    import numpy as np
    from fractions import Fraction as F
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff
    import music_reader.cv.symbols as cvsym

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=400.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))

    def _note_comp(cid, x, y_head, stem_dir):
        if stem_dir == "up":
            m = np.zeros((38, 12), dtype=bool)
            m[:, 9:11] = True
            m[28:38, 0:11] = True
            c = Comp(cid, x, y_head - 33, x + 12, y_head + 5, int(m.sum()), m)
        else:
            m = np.zeros((38, 12), dtype=bool)
            m[:, 0:2] = True
            m[0:10, 0:11] = True
            c = Comp(cid, x, y_head - 5, x + 12, y_head + 33, int(m.sum()), m)
        h = Head(x + 5.5, float(y_head), float(x), float(y_head - 5), float(x + 11), float(y_head + 5), 1.0, False)
        return c, h

    # Two stacked opposing-stem columns (B4/E4, A4/F4) + a lone alto stem-down D4 while soprano holds
    c1, h1 = _note_comp(1, 80, 40, "up")    # B4
    c2, h2 = _note_comp(2, 80, 60, "down")  # E4
    c3, h3 = _note_comp(3, 140, 45, "up")   # A4
    c4, h4 = _note_comp(4, 140, 55, "down") # F4
    c5, h5 = _note_comp(5, 180, 65, "down") # lone alto D4 (stem down)
    hmap = {1: [h1], 2: [h2], 3: [h3], 4: [h4], 5: [h5]}

    orig = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: hmap.get(c.id, [])
        r_top = analyze_staff(staff, [clef, c1, c2, c3, c4, c5], [], 1, 0, [], None, "top")
        r_bot = analyze_staff(staff, [clef, c1, c2, c3, c4, c5], [], 1, 0, [], None, "bottom")
        assert [it.pos for it in r_top.items if it.kind == "note"] == [4, 3]
        assert [it.pos for it in r_bot.items if it.kind == "note"] == [0, 1, -1]
    finally:
        cvsym.find_heads = orig


def test_bass_clef_dots_confirmed_and_key_sharp_preserved():
    import numpy as np
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    # Bass clef body (h=2.4*sp) + two dots in spaces 3 & 4 + F# key sharp
    bass_clef = Comp(0, 10, 20, 30, 44, 240, np.ones((24, 20), bool))
    dot_top = Comp(1, 33, 23, 37, 27, 16, np.ones((4, 4), bool))
    dot_bot = Comp(2, 33, 33, 37, 37, 16, np.ones((4, 4), bool))
    sharp_m = np.zeros((30, 9), dtype=bool)
    sharp_m[:, 1:3] = True
    sharp_m[:, 6:8] = True
    sharp_m[8:12, :] = True
    sharp_m[18:22, :] = True
    key_sharp = Comp(3, 44, 15, 53, 45, int(sharp_m.sum()), sharp_m)

    r = analyze_staff(staff, [bass_clef, dot_top, dot_bot, key_sharp], [], 1, 0, [], None, "top")
    assert r.clef == "bass"
    assert r.clef_confirmed is True
    assert r.key_fifths == 1
