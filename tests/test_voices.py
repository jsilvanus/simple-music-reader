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


def test_satb_shared_stem_wide_chord_and_slur_over_beam():
    import numpy as np
    from music_reader.cv.symbols import Comp, Head, _count_flags, _find_stem

    sp = 16.0
    # 1. Wide 6th chord (y=10..24 and y=50..64) sharing a single downward stem (y=15..100, NO stem above top head)
    m = np.zeros((105, 20), dtype=bool)
    m[10:25, 2:18] = True
    m[50:65, 2:18] = True
    m[15:104, 2:5] = True  # single downward stem extending 2.5*sp below bottom head
    c = Comp(1, 100, 100, 120, 205, int(m.sum()), m)
    h_top = Head(110.0, 117.5, 102.0, 110.0, 118.0, 125.0, 1.0, False)
    h_bot = Head(110.0, 157.5, 102.0, 150.0, 118.0, 165.0, 1.0, False)
    peers = [h_top, h_bot]
    assert _find_stem(c, h_top, sp, col_heads=peers)[0] == "down"
    assert _find_stem(c, h_bot, sp, col_heads=peers)[0] == "down"

    # 2. Two touching stacked hollow whole notes (no stem extending past either head) -> stem is None
    mw = np.zeros((34, 22), dtype=bool)
    mw[0:15, 0:22] = True
    mw[18:33, 0:22] = True
    mw[14:19, 2:20] = True
    cw = Comp(2, 100, 100, 122, 134, int(mw.sum()), mw)
    wt = Head(111.0, 107.5, 100.0, 100.0, 122.0, 115.0, 0.6, True)
    wb = Head(111.0, 125.5, 100.0, 118.0, 122.0, 133.0, 0.6, True)
    assert _find_stem(cw, wt, sp, col_heads=[wt, wb])[0] is None
    assert _find_stem(cw, wb, sp, col_heads=[wt, wb])[0] is None

    # 3. Thin slur crossing top of a single-beamed stem (present on BOTH sides at k=0..3) -> 1 flag, not 2
    ms = np.zeros((70, 60), dtype=bool)
    ms[0:60, 29:32] = True       # up-stem at x=30
    ms[0:4, 10:50] = True        # thin slur (0.25*sp) on BOTH left and right at tip
    ms[10:19, 5:31] = True       # single 8th beam (0.56*sp) on LEFT side only
    hs = Head(124.0, 160.0, 116.0, 153.0, 132.0, 167.0, 1.0, False)
    cs = Comp(3, 100, 100, 160, 170, int(ms.sum()), ms)
    assert _count_flags(cs, hs, "up", (130, 100), sp, col_heads=[hs]) == 1


def test_satb_stemless_wide_whole_note_and_grand_staff_meter_sync():
    import numpy as np
    from fractions import Fraction as F
    from types import SimpleNamespace as NS
    from music_reader.backends.classical import _build_satb_voices
    from music_reader.cv.symbols import Comp, Head, Item, StaffResult, analyze_staff
    import music_reader.cv.symbols as cvsym
    from music_reader.ir import KeySignature

    sp = 16.0
    staff = NS(
        index=0, lines=[100.0, 116.0, 132.0, 148.0, 164.0], spacing=sp,
        top=100.0, bottom=164.0, x0=0.0, x1=400.0, uid=0, thickness=2.0, height=64.0,
        position=lambda y: (164.0 - y) / 8.0, y_of=lambda p: 164.0 - p * 8.0,
    )
    clef = Comp(0, 10, 80, 48, 184, 1500, np.ones((104, 38), bool))
    # Wide oval whole note (1.625*sp x 0.94*sp) whose inner oval closed on a line (ink=0.85, hollow=False)
    w_m = np.ones((15, 26), dtype=bool)
    w_c = Comp(1, 120, 157, 146, 172, int(w_m.sum()), w_m)
    w_h = Head(133.0, 164.0, 120.0, 157.0, 146.0, 172.0, 0.85, False)
    orig = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: [w_h] if c.id == 1 else []
        r = analyze_staff(staff, [clef, w_c], [], 1, 0, [], None, "top")
        notes = [it for it in r.items if it.kind == "note"]
        assert len(notes) == 1 and notes[0].duration == F(1) and notes[0].hollow
        assert not any(d.code == "STEMLESS_FILLED_HEAD" for d in r.diagnostics)
    finally:
        cvsym.find_heads = orig

    # Grand-staff time-signature sync: top staff has no meter change on sys 1, so bass staff's bogus 6/16 is cleared
    st0 = NS(index=0)
    st1 = NS(index=1)
    g0_top = StaffResult(st0, clef="treble", time_signature="2/2", items=[Item("note", 10.0, (0, 0, 1, 1), 0.9, 1, pos=2, duration=F(1))])
    g0_bot = StaffResult(st1, clef="bass", time_signature="2/2", items=[Item("note", 10.0, (0, 0, 1, 1), 0.9, 2, pos=2, duration=F(1))])
    g1_top = StaffResult(st0, clef="treble", time_signature=None, items=[Item("note", 10.0, (0, 0, 1, 1), 0.9, 3, pos=4, duration=F(1))])
    g1_bot = StaffResult(st1, clef="bass", time_signature="6/16", items=[Item("note", 10.0, (0, 0, 1, 1), 0.9, 4, pos=4, duration=F(1))])
    voices = _build_satb_voices([([g0_top, g0_bot], 1, 0), ([g1_top, g1_bot], 1, 1)], KeySignature(0, "major"), [])
    assert all(m.meter is None for v in voices for m in v.measures)


def test_treble_8_clef_musicxml_and_mixed_meter_inference():
    from fractions import Fraction as F
    import numpy as np
    from music_reader.assemble import build_voice, infer_meter
    from music_reader.cv import staff as cvstaff
    from music_reader.cv import symbols as cvsym
    from music_reader.export.musicxml import export_musicxml
    from music_reader.ir import Event, KeySignature, Measure, Pitch, Score, Voice

    sp = 16.0
    lines = [100.0 + i * sp for i in range(5)]
    staff = cvstaff.Staff(lines, 40, 500, sp, 1.5, n_lines=5)
    # 1. Separate '8' directly beneath treble clef -> treble_8 (sounds 1 octave lower)
    clef_m = np.ones((int(7.2 * sp), int(2.4 * sp)), dtype=bool)
    clef_c = cvsym.Comp(1, 50, 74, 50 + clef_m.shape[1], 74 + clef_m.shape[0], int(clef_m.sum()), clef_m)
    m8 = np.ones((16, 12), dtype=bool)
    m8[2:7, 3:9] = False
    m8[9:14, 3:9] = False
    c8 = cvsym.Comp(2, 62, clef_c.y1 + 1, 74, clef_c.y1 + 17, int(m8.sum()), m8)
    r = cvsym.analyze_staff(staff, [clef_c, c8], [], 1, 0, [], None, "top")
    assert r.clef == "treble_8"
    assert r.clef_confirmed is True

    # Build voice and verify pitch is 1 octave lower (pos=2 -> G3, not G4) + MusicXML octave-change=-1
    r.items.append(cvsym.Item("note", 140.0, (132, 140, 148, 156), 0.95, 3, pos=2, duration=F(1, 4)))
    v = build_voice([(r, 1, 0)], KeySignature(0, "major"), [])
    notes = [e for e in v.events() if e.kind == "note"]
    assert [str(n.pitch) for n in notes] == ["G3"]
    xml = export_musicxml(Score(voices=[v]))
    assert "<clef-octave-change>-1</clef-octave-change>" in xml

    # 2. Mixed/free-meter piece (3-way tie at < 45% consensus) must infer None, not force 3/4
    bars = [
        Measure(i, [Event("note", d, Pitch("C", 4, 0), F(0), i)])
        for i, d in enumerate([F(1), F(3, 4), F(1, 2), F(3, 4), F(1), F(1), F(1, 2), F(7, 8), F(1, 2)])
    ]
    assert infer_meter(bars) is None


def test_tilted_lilypond_half_note_hole_and_grand_staff_barline_peeling():
    import cv2
    import numpy as np
    from music_reader.cv import symbols as cvsym

    sp = 16.0
    # 1. Tilted LilyPond space-sitting half note hole (h = 13 = 0.81*sp, w = 18 = 1.12*sp, fill ~ 0.48)
    bw = np.full((60, 60), 255, dtype=np.uint8)
    cv2.ellipse(bw, (30, 30), (9, 4), -32, 0, 360, 0, -1)
    holes = cvsym.find_holes(bw, sp)
    assert len(holes) == 1 and holes[0].hollow is True

    # 2. Grand-staff barline (h = 15*sp) touched by a horizontal tie -> peeled into barline + tie pieces
    res = np.zeros((280, 140), dtype=np.uint8)
    res[20:260, 70:73] = 255  # 240px = 15*sp continuous grand-staff barline
    res[190:194, 40:100] = 255  # tie crossing the barline
    comps = cvsym.extract_components(res, sp)
    bar_c = [c for c in comps if c.h >= 230 and c.w <= 6]
    tie_c = [c for c in comps if c.h <= 10 and c.w >= 20]
    assert len(bar_c) == 1
    assert len(tie_c) == 2


def test_satb_polyphonic_accidental_dot_and_dual_stem_unison():
    import numpy as np
    from fractions import Fraction as F
    from music_reader.cv import staff as cvstaff
    from music_reader.cv import symbols as cvsym

    sp = 16.0
    # 1. Polyphonic chord column: Soprano A4 (y=124) & Alto F4 (y=140) at same x;
    # sharp centered at y=140 must attach to Alto F4, NOT steal Soprano A4.
    s_note = cvsym.Item("note", 200.0, (192, 117, 208, 131), 0.95, 1, pos=5, duration=F(1, 4))
    a_note = cvsym.Item("note", 200.0, (192, 133, 208, 147), 0.95, 2, pos=3, duration=F(1, 4))
    sharp_c = cvsym.Comp(3, 174, 120, 186, 160, 120, np.ones((40, 12), bool))  # cy=140 -> Alto F4
    assert cvsym._nearest_note([s_note, a_note], sharp_c, sp, kind="#") is a_note

    # Flat whose bbox top rises above Soprano but whose belly (~68% down) aligns with Alto F4 (y=140)
    flat_c = cvsym.Comp(4, 174, 113, 186, 153, 100, np.ones((40, 12), bool))  # y0+0.68*h = 140.2 -> Alto
    assert cvsym._nearest_note([s_note, a_note], flat_c, sp, kind="b") is a_note

    # Augmentation dot beside Alto (cy=139) attaches to Alto, not Soprano
    dot_c = cvsym.Comp(5, 214, 136, 220, 142, 24, np.ones((6, 6), bool))
    assert cvsym._note_for_dot([s_note, a_note], dot_c, sp) is a_note

    # 2. Shared-unison notehead with BOTH an upward beamed 8th stem AND a downward quarter stem:
    # voice="top" must read 1/8 (following up-stem beam) while voice="bottom" reads 1/4 (down-stem).
    lines = [100.0 + i * sp for i in range(5)]
    staff = cvstaff.Staff(lines, 40, 500, sp, 1.5, n_lines=5)
    m = np.zeros((110, 50), dtype=bool)
    m[48:62, 14:30] = True   # notehead at local y=55 (page y=132 -> line 3)
    m[4:56, 28:31] = True    # up-stem (52px > 1.5*sp)
    m[4:12, 28:50] = True    # 8th beam extending right from up-stem tip
    m[54:106, 14:17] = True  # down-stem (52px > 1.5*sp, NO flag/beam)
    comp = cvsym.Comp(10, 186, 77, 236, 187, int(m.sum()), m)
    head = cvsym.Head(208.0, 132.0, 200.0, 125.0, 216.0, 139.0, 1.0, False)
    res_t = cvsym.StaffResult(staff)
    res_b = cvsym.StaffResult(staff)
    src = lambda _c=None: None  # noqa: E731
    it_top = cvsym._make_note(staff, comp, head, cvsym.BASE_TREBLE, [], res_t, src, voice="top")
    it_bot = cvsym._make_note(staff, comp, head, cvsym.BASE_TREBLE, [], res_b, src, voice="bottom")
    assert it_top is not None and it_top.both_stems and it_top.duration == F(1, 8)
    assert it_bot is not None and it_bot.both_stems and it_bot.duration == F(1, 4)


def test_satb_grand_barline_slur_above_line_split_hole_and_ledger_clamp():
    import numpy as np
    from music_reader.cv import staff as cvstaff
    from music_reader.cv import symbols as cvsym

    sp = 16.0
    # 1. Grand-staff barline (14*sp) merged with a slur arcing 2*sp ABOVE the barline top:
    # extract_components must still peel the vertical barline cleanly and preserve the slur.
    res = np.zeros((320, 160), dtype=bool)
    res[60:284, 80:83] = True   # 224px = 14*sp barline
    res[25:63, 40:120] = False
    for dx in range(-35, 36):
        ry = int(round(30 + 0.025 * dx * dx))
        res[ry : ry + 3, 81 + dx] = True  # slur arching 30px above barline top and touching it
    comps = cvsym.extract_components(res.astype(np.uint8) * 255, sp)
    bar_c = [c for c in comps if c.h >= 200 and c.w <= 6]
    assert len(bar_c) == 1
    assert bar_c[0].y0 >= 55  # trimmed to barline run, not the slur apex

    # 2. Asymmetric staff-line-split half-note hole (top half slightly larger >= 0.20*sp^2,
    # bottom half smaller) must merge across the 2px staff line into ONE centered hole;
    # a tall narrow white pocket (h > 1.22*w) must be rejected.
    bw = np.full((80, 120), 255, dtype=np.uint8)
    bw[24:31, 20:32] = 0  # 12x7 = 84px (~0.33*sp^2) top half above line
    bw[33:37, 20:30] = 0  # 10x4 = 40px (~0.16*sp^2) bottom half below 2px staff line
    bw[20:35, 80:89] = 0  # 9x15 tall narrow pocket (h/w = 1.67 > 1.22) -> must reject
    holes = cvsym.find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cy - 30.5) <= 2.0

    # 3. 5-line multi-staff ledger clamping: upper staff must NOT steal/erase lower staff's top ledger line.
    s_top = cvstaff.Staff([100.0 + i * sp for i in range(5)], 20, 300, sp, 1.5, n_lines=5)
    s_bot = cvstaff.Staff([224.0 + i * sp for i in range(5)], 20, 300, sp, 1.5, n_lines=5)
    s_top.uid, s_bot.uid = 0, 1
    img = np.zeros((320, 340), dtype=np.uint8)
    # Ledger line at 1*sp above s_bot.top (y=208): within 5*sp below s_top.bottom (164+80=244),
    # but strictly below midpoint (164+224)/2 = 194 -> must belong to s_bot (uid=1).
    img[207:209, 120:148] = 255
    _res, ledgers = cvstaff.remove_ledger_lines(img, [s_top, s_bot])
    assert any(l.staff == 1 and abs(l.y - 208.0) <= 2.0 for l in ledgers)
    assert not any(l.staff == 0 and abs(l.y - 208.0) <= 2.0 for l in ledgers)


def test_satb_header_ambitus_skipped_and_cut_time_265sp():
    import numpy as np
    from music_reader.cv import staff as cvstaff
    from music_reader.cv import symbols as cvsym

    sp = 16.0
    lines = [100.0 + i * sp for i in range(5)]
    staff = cvstaff.Staff(lines, 40, 500, sp, 1.5, n_lines=5)

    # 1. Cut-time C| at 2.65*sp height (e.g. LilyPond Emmentaler) must be recognized as cut time
    mc = np.zeros((43, 28), dtype=bool)
    mc[6:37, 0:4] = True     # left spine of C
    mc[0:43, 13:16] = True   # central vertical slash (43px = 2.69*sp)
    mc[6:14, 20:28] = True   # top-right ball of C
    c_cut = cvsym.Comp(1, 120, 110, 148, 153, int(mc.sum()), mc)
    assert cvsym._is_cut_time(c_cut, sp) is True

    # 2. Sustaining stemless whole note in upper voice excluded from lower voice when lower moves below it
    clef = cvsym.Comp(0, 45, 76, 85, 190, 2000, np.ones((114, 40), bool))
    def _stem_comp(cid, x, y_h, direction):
        m = np.zeros((56, 18), dtype=bool)
        if direction == "up":
            m[:, 14:17] = True
            m[42:56, 0:16] = True
            c = cvsym.Comp(cid, x, y_h - 49, x + 18, y_h + 7, int(m.sum()), m)
        else:
            m[:, 0:3] = True
            m[0:14, 0:16] = True
            c = cvsym.Comp(cid, x, y_h - 7, x + 18, y_h + 49, int(m.sum()), m)
        h = cvsym.Head(x + 8.0, float(y_h), float(x), float(y_h - 7), float(x + 16), float(y_h + 7), 1.0, False)
        return c, h

    c1, h1 = _stem_comp(1, 120, 116, "up")
    c2, h2 = _stem_comp(2, 120, 148, "down")
    c3, h3 = _stem_comp(3, 180, 116, "up")
    c4, h4 = _stem_comp(4, 180, 148, "down")
    bar = cvsym.Comp(5, 220, 100, 223, 165, 195, np.ones((65, 3), bool))
    # Bar 2: whole note D5 (y=108, pos=7) + lower voice moving on B4 (y=132, pos=4) & A4 (y=140, pos=3)
    w_m = np.ones((15, 26), dtype=bool)
    cw = cvsym.Comp(6, 250, 101, 276, 116, int(w_m.sum()), w_m)
    hw = cvsym.Head(263.0, 108.0, 250.0, 101.0, 276.0, 116.0, 0.85, False)
    c7, h7 = _stem_comp(7, 290, 132, "down")
    c8, h8 = _stem_comp(8, 340, 140, "down")
    hmap = {1: [h1], 2: [h2], 3: [h3], 4: [h4], 6: [hw], 7: [h7], 8: [h8]}
    orig = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: hmap.get(c.id, [])
        r_top = cvsym.analyze_staff(staff, [clef, c1, c2, c3, c4, bar, cw, c7, c8], [], 1, 0, [], None, "top")
        r_bot = cvsym.analyze_staff(staff, [clef, c1, c2, c3, c4, bar, cw, c7, c8], [], 1, 0, [], None, "bottom")
        assert [it.pos for it in r_top.items if it.kind == "note"] == [6, 6, 7]
        assert [it.pos for it in r_bot.items if it.kind == "note"] == [2, 2, 4, 3]
    finally:
        cvsym.find_heads = orig
