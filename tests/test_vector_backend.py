"""Unit and integration tests for the vector-first PDF backend and SMuFL mapping."""
from fractions import Fraction as F

import pytest

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.backends.smufl import lookup_glyph, lookup_glyph_name
from music_reader.export import export
from music_reader.pdfinput import Document

from tests.helpers import events, measures, parse_abc, spec
from tests.synth import StaffSpec, SystemSpec, parse_measures, rasterize_pdf, render_pdf


def read_vec(path, **opt):
    return get_backend("vector").recognize(Document(path), RecognitionOptions(**opt))


def codes(score):
    return [d.code for d in score.diagnostics]


# ---------------------------------------------------------------------------
# SMuFL & legacy music-font glyph mapping unit tests
# ---------------------------------------------------------------------------
def test_smufl_pua_codepoint_mapping():
    assert lookup_glyph("\uE050", "Bravura").smufl == "gClef"
    assert lookup_glyph("\uE062", "Leland").smufl == "fClef"
    assert lookup_glyph("\uE0A4", "Bravura").kind == "notehead"
    assert lookup_glyph("\uE0A4", "Bravura").duration == F(1, 4)
    assert lookup_glyph("\uE0A2", "Bravura").hollow is True
    assert lookup_glyph("\uE262").value == "#"
    assert lookup_glyph("\uE260").value == "b"
    assert lookup_glyph("\uE261").value == "n"
    assert lookup_glyph("\uE4E5").duration == F(1, 4)
    assert lookup_glyph("\uE08A").value == "C"
    assert lookup_glyph("\uE08B").value == "C|"


def test_emmentaler_and_legacy_font_mapping():
    assert lookup_glyph_name("clefs.G").value == "treble"
    assert lookup_glyph_name("accidentals.sharp").value == "#"
    assert lookup_glyph_name("noteheads.s1").hollow is True
    assert lookup_glyph_name("rests.3").duration == F(1, 8)
    assert lookup_glyph("&", "OpusStd").smufl == "gClef"
    assert lookup_glyph("A", "capella").smufl == "gClef"
    assert lookup_glyph("\uf0e5", "capella").smufl == "noteheadBlack"
    assert lookup_glyph("\uf0e4", "OpenSymbol").smufl == "noteheadHalf"
    assert lookup_glyph("\uf051", "OpenSymbol").value == "b"
    assert lookup_glyph("?", "Maestro").smufl == "fClef"
    assert lookup_glyph("q", "Opus").duration == F(1, 4)
    assert lookup_glyph("A", "Helvetica") is None


# ---------------------------------------------------------------------------
# VectorBackend end-to-end integration tests
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_vector_basic_slice_and_abc(make_pdf):
    res = read_vec(make_pdf("vslice", "E4q G4q B4q D5q | C5h A4q rq | E4q F4e G4e A4h"))
    assert events(res.score) == spec("E4q G4q B4q D5q C5h A4q rq E4q F4e G4e A4h")
    assert res.score.meter.numerator == 4 and res.score.meter.denominator == 4
    assert not res.score.meter.inferred
    abc = export(res.score, "abc")
    assert [(p, d) for p, d, _ in parse_abc(abc)] == events(res.score)
    assert not res.score.has_errors()


@pytest.mark.integration
def test_vector_durations_dots_sixteenths_rests(make_pdf):
    text = "C5w | B4h A4h | G4q. F4e E4h | D4q. E4e F4s G4s A4e B4q"
    res = read_vec(make_pdf("vdurs", text))
    assert events(res.score) == spec(text)

    res_r = read_vec(make_pdf("vrests", "rw | rh E4h | E4q rq rh | E4q re re rh", meter="4/4"))
    got = events(res_r.score)
    assert got[0] == ("rest", F(1)) and got[1] == ("rest", F(1, 2))
    assert ("rest", F(1, 4)) in got and ("rest", F(1, 8)) in got


@pytest.mark.integration
def test_vector_keys_and_accidentals(make_pdf):
    res = read_vec(make_pdf("vkeyG", "G4q A4q B4q F5q | F5h G5h", key_fifths=1))
    assert res.score.key.fifths == 1
    assert [p for p, _ in events(res.score)] == ["G4", "A4", "B4", "F#5", "F#5", "G5"]

    res_f = read_vec(make_pdf("vkeyBb", "B4q E5q A4q D5q | B4w", key_fifths=-2))
    assert res_f.score.key.fifths == -2
    assert [p for p, _ in events(res_f.score)] == ["Bb4", "Eb5", "A4", "D5", "Bb4"]

    res_acc = read_vec(make_pdf("vacc", "E4q #F4q F4q G4q | F4h bB4h | nB4h A4h", key_fifths=0))
    assert [p for p, _ in events(res_acc.score)] == ["E4", "F#4", "F#4", "G4", "F4", "Bb4", "B4", "A4"]


@pytest.mark.integration
def test_vector_ledger_lines_and_ties(make_pdf):
    res = read_vec(make_pdf("vledger", "C4q D4q A5q B5q | C6h A3q B3q"))
    assert [p for p, _ in events(res.score)] == ["C4", "D4", "A5", "B5", "C6", "A3", "B3"]

    res_t = read_vec(make_pdf("vties", "E4h~ E4h | G4q A4q~ A4q B4h"))
    ev = list(res_t.score.melody.events())
    assert [e.tie_start for e in ev] == [True, False, False, True, False, False]
    assert [e.tie_stop for e in ev] == [False, True, False, False, True, False]


@pytest.mark.integration
def test_vector_time_signatures_and_inference(make_pdf):
    res_34 = read_vec(make_pdf("v34", "E4q G4q B4q | C5h A4q | E4q F4q G4q", meter="3/4"))
    assert str(res_34.score.meter) == "3/4" and not res_34.score.meter.inferred

    res_inf = read_vec(make_pdf("vinf", "E4q G4q B4q | C5h A4q | E4q F4q G4q", meter=None))
    assert str(res_inf.score.meter) == "3/4" and res_inf.score.meter.inferred
    assert "METER_INFERRED" in codes(res_inf.score)

    res_c = read_vec(make_pdf("vc", "E4q F4q G4q A4q", meter="C"))
    assert str(res_c.score.meter) == "4/4" and not res_c.score.meter.inferred

    res_cut = read_vec(make_pdf("vcut", "E4h G4h", meter="C|"))
    assert str(res_cut.score.meter) == "2/2" and not res_cut.score.meter.inferred


@pytest.mark.integration
def test_vector_grace_triplets_and_voices(make_pdf):
    res_g = read_vec(make_pdf("vgrace", "{D5}E4q G4q B4h"))
    ev = list(res_g.score.melody.events())
    assert [p.name for p in ev[0].graces] == ["D5"]
    assert events(res_g.score) == [("E4", F(1, 4)), ("G4", F(1, 4)), ("B4", F(1, 2))]

    res_tr = read_vec(make_pdf("vtri", "(3 E4q F4q G4q A4h"))
    assert events(res_tr.score) == [
        ("E4", F(1, 6)), ("F4", F(1, 6)), ("G4", F(1, 6)), ("A4", F(1, 2)),
    ]

    p_2v = make_pdf("v2voice", "G4/E4q A4/F4q B4/G4h")
    top = read_vec(p_2v, voice="top")
    bot = read_vec(p_2v, voice="bottom")
    assert [p for p, _ in events(top.score)] == ["G4", "A4", "B4"]
    assert [p for p, _ in events(bot.score)] == ["E4", "F4", "G4"]
    assert "CHORD_OR_POLYPHONY" in codes(top.score)


@pytest.mark.integration
def test_vector_multistaff_and_scale(pdfdir, make_pdf):
    p = pdfdir / "vmulti.pdf"
    render_pdf(p, [[
        SystemSpec([
            StaffSpec(parse_measures("E4q G4q B4q D5q"), clef="treble"),
            StaffSpec(parse_measures("C3h G2h"), clef="bass"),
        ]),
    ]])
    res = read_vec(p)
    assert res.score.selection["strategy"] == "treble-clef"
    assert [p for p, _ in events(res.score)] == ["E4", "G4", "B4", "D5"]

    res_b = read_vec(p, staff=2)
    assert [p for p, _ in events(res_b.score)] == ["C3", "G2"]

    for sp in (4.0, 6.0, 8.0):
        res_s = read_vec(make_pdf(f"vscale{sp}", "E4q G4q B4q D5q | C5h A4q rq", sp=sp))
        assert events(res_s.score) == spec("E4q G4q B4q D5q C5h A4q rq")


@pytest.mark.integration
def test_vector_falls_back_to_classical_on_raster(make_pdf, pdfdir):
    src = make_pdf("vscan-src", "E4q G4q B4q D5q | C5h A4q rq")
    dst = pdfdir / "vscan.pdf"
    rasterize_pdf(src, dst, dpi=220, rotate_deg=0.8, noise=6.0)
    doc = Document(dst)
    assert doc.analyze(0).kind == "raster"
    res = get_backend("vector").recognize(doc, RecognitionOptions())
    assert events(res.score) == spec("E4q G4q B4q D5q C5h A4q rq")
