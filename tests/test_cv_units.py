"""Deterministic unit tests of the CV stages on generated pages (no ML, no network)."""
import numpy as np
import pytest

from music_reader.cv import staff as cvstaff
from music_reader.pdfinput import Document

SCORE = "E4q G4q B4q D5q | C5h A4q rq | E4q F4e G4e A4h"


def page(make_pdf, name="cv", text=SCORE, sp=5.0, dpi=200, **kw):
    doc = Document(make_pdf(name, text, sp=sp, **kw))
    gray, _ = doc.render(0, dpi)
    return gray, cvstaff.binarize(gray)


@pytest.mark.parametrize("sp,dpi", [(4.0, 250), (5.0, 200), (6.5, 150), (8.0, 120)])
def test_staff_detection_is_scale_invariant(make_pdf, sp, dpi):
    _, bw = page(make_pdf, f"scale-{sp}", sp=sp, dpi=dpi)
    staves, _ = cvstaff.detect_staves(bw)
    assert len(staves) == 1
    s = staves[0]
    assert s.spacing == pytest.approx(sp * dpi / 72, rel=0.03)
    assert np.allclose(np.diff(s.lines), s.spacing, atol=1.0)


def test_two_systems_and_grouping(make_pdf, pdfdir):
    from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf
    m = parse_measures(SCORE)
    path = pdfdir / "two.pdf"
    render_pdf(path, [[SystemSpec([StaffSpec(m), StaffSpec(m)]), SystemSpec([StaffSpec(m)])]])
    _, bw = (lambda g: (g, cvstaff.binarize(g)))(Document(path).render(0, 200)[0])
    staves, _ = cvstaff.detect_staves(bw)
    systems = cvstaff.group_systems(staves, bw)
    assert [len(g) for g in systems] == [2, 1]
    assert [s.index for s in systems[0]] == [0, 1] and staves[2].system == 1


def test_staff_position_maps_lines_and_spaces(make_pdf):
    _, bw = page(make_pdf, "pos")
    s = cvstaff.detect_staves(bw)[0][0]
    assert s.position(s.bottom) == pytest.approx(0)
    assert s.position(s.top) == pytest.approx(8, abs=0.05)
    assert s.position((s.lines[0] + s.lines[1]) / 2) == pytest.approx(7, abs=0.05)
    assert s.y_of(2) == pytest.approx(s.lines[3], abs=0.5)


def test_line_removal_keeps_symbols_and_clears_lines(make_pdf):
    _, bw = page(make_pdf)
    staves, lm = cvstaff.detect_staves(bw)
    res = cvstaff.remove_staff_lines(bw, staves, lm)
    s = staves[0]
    inside = res[int(s.top) + 2 : int(s.bottom) - 2, s.x0 : s.x1]
    assert res.sum() < bw.sum() * 0.8  # staff lines are gone
    mid = int(s.lines[2])
    # no long horizontal line left on the middle line
    row = res[mid, s.x0 : s.x1] > 0
    longest = max((len(r) for r in "".join("1" if v else "0" for v in row).split("0")), default=0)
    assert longest < 3 * s.spacing
    assert inside.sum() > 0  # note heads survive


def test_deskew_estimate(make_pdf):
    gray, bw = page(make_pdf)
    assert abs(cvstaff.estimate_skew(bw)) < 0.15
    rotated = cvstaff.rotate(gray, 1.2, border=255)
    est = cvstaff.estimate_skew(cvstaff.binarize(rotated))
    assert est == pytest.approx(-1.2, abs=0.2)


def test_blank_page_has_no_staves():
    bw = np.zeros((800, 600), np.uint8)
    assert cvstaff.detect_staves(bw)[0] == []


def test_ledger_lines_detected(make_pdf):
    gray, bw = page(make_pdf, "ledger", "C4q A3q C6q A5q | G5w", sp=5.0)
    staves, lm = cvstaff.detect_staves(bw)
    res = cvstaff.remove_staff_lines(bw, staves, lm)
    _, ledgers = cvstaff.remove_ledger_lines(res, staves)
    positions = sorted({round(staves[0].position(l.y)) for l in ledgers})
    assert positions == [-4, -2, 10, 12]


def test_system_crop_is_limited_to_staff_and_lyrics():
    from types import SimpleNamespace as NS
    from music_reader.backends.classical import _system_boxes

    def staff(top):  # spacing 10 px
        return NS(spacing=10.0, top=top, bottom=top + 40, x0=100, x1=900)

    # two systems 600 px apart: the midpoint box would swallow the prose between them
    boxes = _system_boxes([[staff(100)], [staff(700)]], (1000, 1000))
    assert boxes[0][1] == 100 - 35          # 3.5 spacings above the first staff
    assert boxes[0][3] == 140 + 65          # bottom of staff + 6.5 spacings
    assert boxes[1][1] == 700 - 35          # 3.5 spacings above, not halfway to the system above



def test_system_crop_keeps_a_second_volta_lyric_line():
    import numpy as np
    from types import SimpleNamespace as NS
    from music_reader.backends.classical import _system_boxes

    bw = np.zeros((420, 600), dtype=np.uint8)
    for top in (100, 300):
        for k in range(5):
            bw[top + 10 * k, 100:500] = 255
        bw[top - 14 : top + 41, 110] = 255  # clef-like stroke
    bw[158:164, 150:390] = 255              # first lyric line
    bw[184:192, 190:430] = 255              # alternate/volta lyric line

    def staff(top):
        return NS(spacing=10.0, top=top, bottom=top + 40, x0=100, x1=500)

    first, second = _system_boxes([[staff(100)], [staff(300)]], bw.shape, bw)
    assert first[3] >= 192
    assert second[1] > 192
    assert second[1] <= 300 - 14 + 1


def test_short_staff_is_found_next_to_a_full_width_rule():
    import numpy as np
    from music_reader.cv.staff import detect_staves

    bw = np.zeros((400, 1000), dtype=np.uint8)
    bw[40:42, 100:900] = 255                      # heading rule, much wider than the staff
    for k in range(5):
        bw[200 + 12 * k : 202 + 12 * k, 100:350] = 255  # short staff, spacing 12 px
    staves, _ = detect_staves(bw)
    assert len(staves) == 1 and abs(staves[0].spacing - 12) < 0.5


def test_system_crops_follow_the_ink_in_tight_layouts():
    import numpy as np
    from types import SimpleNamespace as NS
    from music_reader.backends.classical import _system_boxes

    bw = np.zeros((300, 600), dtype=np.uint8)
    for top in (100, 200):
        for k in range(5):
            bw[top + 10 * k, 100:500] = 255          # staff lines, spacing 10
        bw[top - 14 : top + 41, 110] = 255           # clef-like stroke standing on the staff
    bw[158:171, 150:400] = 255                       # lyrics of system 1 ...
    bw[171:179, 200:204] = 255                       # ... with a descender (the "j")
    bw[60:70, 150:400] = 255                         # prose well above system 1, must stay out

    def staff(top):
        return NS(spacing=10.0, top=top, bottom=top + 40, x0=100, x1=500)

    first, second = _system_boxes([[staff(100)], [staff(200)]], bw.shape, bw)
    assert first[3] >= 179                           # the descender is inside the first crop
    assert second[1] > 178                           # ... and not repeated at the top of the second
    assert second[1] <= 200 - 14 + 1                 # the second crop still starts above its clef
    assert first[1] > 70                             # the prose above stays out

def test_classify_accidental_proportions_and_split_merging():
    from music_reader.cv.symbols import Comp, classify_accidental, _try_merge_accidental
    sp = 10.0
    h = 32  # 3.2 sp tall sharp
    w = 8
    mask = np.zeros((h, w), dtype=bool)
    mask[:, 1:3] = True
    mask[:, 5:7] = True
    mask[8:12, :] = True
    mask[20:24, :] = True
    c = Comp(1, 10, 10, 10 + w, 10 + h, int(mask.sum()), mask)
    assert classify_accidental(c, sp) == "#"

    # Non-flat with top-right ink (e.g. digit 4 or 3) should not be classified as flat
    mask_digit = np.zeros((26, 12), dtype=bool)
    mask_digit[:, 1:3] = True
    mask_digit[2:8, 4:10] = True
    mask_digit[14:24, 2:10] = True
    c_digit = Comp(2, 10, 10, 22, 36, int(mask_digit.sum()), mask_digit)
    assert classify_accidental(c_digit, sp) is None

    # Split sharp components merge into #
    left_mask = np.zeros((32, 3), dtype=bool)
    left_mask[:, 1:3] = True
    c_left = Comp(3, 10, 10, 13, 42, int(left_mask.sum()), left_mask)

    right_mask = np.zeros((32, 4), dtype=bool)
    right_mask[:, 1:3] = True
    c_right = Comp(4, 15, 10, 19, 42, int(right_mask.sum()), right_mask)

    res = _try_merge_accidental(c_left, c_right, sp)
    assert res is not None
    assert res[0] == "#"

    # Split flat (stem + bowl fragment)
    stem_mask = np.zeros((27, 3), dtype=bool)
    stem_mask[:, 0:2] = True
    c_stem = Comp(5, 10, 10, 13, 37, int(stem_mask.sum()), stem_mask)

    bowl_mask = np.zeros((12, 7), dtype=bool)
    bowl_mask[:, :] = True
    c_bowl = Comp(6, 14, 25, 21, 37, int(bowl_mask.sum()), bowl_mask)

    res_flat = _try_merge_accidental(c_stem, c_bowl, sp)
    assert res_flat is not None
    assert res_flat[0] == "b"


def test_head_like_orientation_accepts_tilted_heads():
    import cv2
    from music_reader.cv.symbols import _head_like_orientation
    # Create an ellipse tilted at 45 degrees
    region = np.zeros((40, 40), dtype=np.uint8)
    cv2.ellipse(region, (20, 20), (10, 6), 45, 0, 360, 255, -1)
    assert _head_like_orientation(region)



def test_find_holes_accepts_tilted_hollow_head():
    import cv2
    from music_reader.cv.symbols import find_holes
    sp = 10.0
    bw = np.zeros((100, 100), dtype=np.uint8)
    # Ring of a hollow notehead tilted at 35 degrees
    cv2.ellipse(bw, (50, 50), (6, 4), 35, 0, 360, 255, 2)
    holes = find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cx - 50) <= 1.0
    assert abs(holes[0].cy - 50) <= 1.0


def test_flag_hole_rejected_on_stem_with_solid_head():
    from music_reader.cv.staff import Staff
    from music_reader.cv.symbols import analyze_staff, Comp, Head
    sp = 10.0
    staff = Staff([40.0, 50.0, 60.0, 70.0, 80.0], 0, 200, sp, 1.0)
    clef_comp = Comp(1, 10, 40, 25, 80, 600, np.ones((40, 15), dtype=bool))
    # An eighth note stem with a solid head at bottom and a flag loop hole at top
    stem_mask = np.zeros((30, 14), dtype=bool)
    stem_mask[:, 10:13] = True
    stem_mask[20:30, 0:12] = True
    stem_comp = Comp(10, 100, 45, 114, 75, int(stem_mask.sum()), stem_mask)
    solid_head = Head(105.0, 70.0, 100.0, 65.0, 110.0, 75.0, 1.0, False)
    flag_hole = Head(111.0, 48.0, 108.0, 45.0, 114.0, 51.0, 0.6, True)

    import music_reader.cv.symbols as cvsym
    orig_find_heads = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, sp: [solid_head] if c.id == stem_comp.id else []
        r = analyze_staff(staff, [clef_comp, stem_comp], [], 1, 0, [flag_hole], None, 'top')
        notes = [it for it in r.items if it.kind == 'note']
        assert len(notes) == 1
        assert not notes[0].hollow
    finally:
        cvsym.find_heads = orig_find_heads


def test_split_hole_across_staff_line_is_paired():
    from music_reader.cv.symbols import find_holes
    sp = 10.0
    bw = np.zeros((100, 100), dtype=np.uint8)
    # A black staff line at y=48..50
    bw[48:50, :] = 255
    # A ring of a hollow notehead on line 48..50:
    # Outer ellipse filled with 255, inner ellipse with 0 (white hole)
    # The staff line crosses the inner white hole, cutting it into two halves
    import cv2
    cv2.ellipse(bw, (50, 49), (7, 5), 35, 0, 360, 255, 2)
    # Line still crosses inside:
    bw[48:50, 45:55] = 255
    holes = find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cx - 50) <= 2.0
    assert abs(holes[0].cy - 49) <= 2.5


def test_on_beam_rejects_junction_blob_touching_beam():
    from music_reader.cv.symbols import _on_beam, Head
    beams = np.zeros((100, 100), dtype=np.uint8)
    # A horizontal beam at y=20..26, x=30..80
    beams[20:26, 30:80] = 255
    # A junction blob from stem at x=50, y=25..34 (cy=29.5)
    blob_head = Head(50.0, 29.5, 46.0, 25.0, 54.0, 34.0, 1.0, False)
    assert _on_beam(beams, blob_head)


def test_find_holes_accepts_tilted_discrete_ellipse():
    from music_reader.cv.symbols import find_holes
    import cv2
    sp = 11.0
    bw = np.zeros((50, 50), dtype=np.uint8)
    # Hollow ink ring (255) around a white center hole (0)
    cv2.ellipse(bw, (25, 25), (7, 5), 30, 0, 360, 255, 2)
    holes = find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cx - 25) <= 1.5


def test_key_accs_not_interrupted_by_broken_sharp():
    from music_reader.cv.symbols import analyze_staff, Comp
    from types import SimpleNamespace as NS
    sp = 10.0
    staff = NS(index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=10.0, top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0)
    # Clef
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    # Sharp 1 (F#)
    sharp1 = Comp(1, 45, 15, 55, 45, 150, np.ones((30, 10), bool))
    # Sharp 2 split into two pieces (e.g. C#)
    sharp2_left = Comp(2, 60, 25, 62, 55, 60, np.ones((30, 2), bool))
    sharp2_right = Comp(3, 63, 25, 68, 55, 100, np.ones((30, 5), bool))
    # Note
    note = Comp(4, 90, 35, 92, 65, 80, np.ones((30, 2), bool))

    # Test analyze_staff detects key_fifths=2 instead of stopping at 1
    import music_reader.cv.symbols as cvsym
    orig_classify = cvsym.classify_accidental
    try:
        def mock_classify(c, sp):
            if c.id == 1:
                return '#'
            if c.w >= 7 and c.h >= 25:
                return '#'
            return None
        cvsym.classify_accidental = mock_classify
        r = analyze_staff(staff, [clef, sharp1, sharp2_left, sharp2_right, note], [], 1, 0, [], None, 'top')
        assert r.key_fifths == 2
    finally:
        cvsym.classify_accidental = orig_classify


def test_make_note_rejects_low_confidence_noise():
    from music_reader.cv.symbols import _make_note, Head, StaffResult, Source
    from types import SimpleNamespace as NS
    sp = 10.0
    staff = NS(index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=10.0, top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0, position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0)
    # Head at cy=17.75: pos_f = (60 - 17.75)/5 = 8.45 -> pos=8, |pos_f - pos| = 0.45 -> conf = max(0, 1 - 2*0.45) = 0.10 < 0.20
    h_noise = Head(100.0, 17.75, 95.0, 14.0, 105.0, 21.5, 0.5)
    res = StaffResult(staff)
    src = lambda c=None: Source(1, c.bbox if c else None, 0, 0, c.id if c else None)
    it = _make_note(staff, None, h_noise, 28, [], res, src)
    assert it is None


def test_analyze_staff_ignores_holes_inside_double_barline():
    from music_reader.cv.symbols import analyze_staff, Comp, Head
    from types import SimpleNamespace as NS
    sp = 10.0
    staff = NS(index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=10.0, top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0, position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0)
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    # Double barline at end of staff: thin stroke at x=250, thick stroke at x=256
    bar_thin = Comp(1, 250, 20, 252, 60, 80, np.ones((40, 2), bool))
    bar_thick = Comp(2, 255, 20, 260, 60, 200, np.ones((40, 5), bool))
    # Hole between barline strokes at x=253.5
    gap_hole = Head(253.5, 40.0, 252.0, 35.0, 255.0, 45.0, 0.6, True)
    
    r = analyze_staff(staff, [clef, bar_thin, bar_thick], [], 1, 0, [gap_hole], None, "top")
    # Gap hole must NOT be accepted as a note
    assert not any(it.kind == "note" for it in r.items)


def test_find_holes_merges_thin_slit_split_half_hole():
    from music_reader.cv.symbols import find_holes
    import cv2
    sp = 12.0
    # Create an image with a hollow ellipse cut across by a horizontal staff line (gap = 2px)
    bw = np.zeros((60, 60), dtype=np.uint8)
    # Ring
    cv2.ellipse(bw, (30, 30), (7, 6), 0, 0, 360, 255, 2)
    # Cut by staff line through row 30: ink at row 29..31
    bw[29:32, 20:40] = 255
    # The bottom cavity is very small slit
    holes = find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cx - 30) <= 2.0


def test_is_barline_rejects_stem_with_head_cap():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_barline

    staff = NS(spacing=10.0, top=20.0, bottom=60.0, height=40.0)
    # Stem (2px wide) + broken hollow-head cap at bottom (6px wide): not a barline
    mask_stem = np.zeros((40, 6), dtype=bool)
    mask_stem[:, 4:6] = True
    mask_stem[34:40, 0:6] = True
    stem_cap = Comp(1, 100, 20, 106, 60, int(mask_stem.sum()), mask_stem)
    assert not _is_barline(stem_cap, staff)

    # Thick final barline (5px wide, solid): IS a barline
    mask_bar = np.ones((40, 5), dtype=bool)
    thick_bar = Comp(2, 200, 20, 205, 60, int(mask_bar.sum()), mask_bar)
    assert _is_barline(thick_bar, staff)


def test_erase_strip_preserves_beam_on_staff_line():
    bw = np.zeros((40, 80), dtype=np.uint8)
    bw[20, :] = 255  # 1px staff line at y=20
    bw[18:24, 20:50] = 255  # 6px-tall, 30px-wide beam lying on y=20
    res = cvstaff._erase_strip(bw.copy(), bw, 18, 22, 0, 80, thickness=1.5, min_beam_w=8)
    # Empty staff line erased, beam preserved
    assert res[20, 5] == 0
    assert res[18:24, 25:45].all()


def test_analyze_staff_does_not_eat_first_note_as_time_signature():
    import cv2
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=10.0,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    # Filled quarter note right after clef: spans 3.9 sp around middle line (lines[2]=40)
    note_img = np.zeros((39, 13), dtype=np.uint8)
    cv2.ellipse(note_img, (5, 33), (5, 4), -20, 0, 360, 255, -1)
    note_img[0:33, 9:11] = 255
    mask = note_img > 0
    first_note = Comp(1, 50, 21, 63, 60, int(mask.sum()), mask)
    r = analyze_staff(staff, [clef, first_note], [], 1, 0, [], None, "top")
    assert not r.time_sig_seen
    assert any(it.kind == "note" for it in r.items)


def test_triplet_groups_ignores_two_eighths_and_quarter_without_bracket():
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Item, StaffResult, _triplet_groups

    staff = NS(spacing=10.0, top=20.0, bottom=60.0)
    res = StaffResult(staff)
    n1 = Item("note", 100.0, (95, 40, 105, 50), 0.9, 1, pos=2, duration=Fraction(1, 8), flags=1)
    n2 = Item("note", 115.0, (110, 40, 120, 50), 0.9, 1, pos=2, duration=Fraction(1, 8), flags=1)
    n3 = Item("note", 130.0, (125, 40, 135, 50), 0.9, 2, pos=2, duration=Fraction(1, 4), flags=0)
    digit3 = Comp(9, 110, 10, 120, 22, 50, np.ones((12, 10), bool))
    groups = _triplet_groups([n1, n2, n3], [digit3], [], 10.0, lambda c: 1, res)
    assert groups == []


def test_mid_clef_ignores_component_with_filled_head():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, Item, StaffResult, _detect_mid_clefs

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
    )
    res = StaffResult(staff)
    bar = Item("bar", 90.0, (89, 20, 91, 60), 1.0, 1, bar_kind="single")
    # Top-heavy component right after barline that holds a filled notehead
    m = np.zeros((30, 15), dtype=bool)
    m[0:15, :] = True
    m[15:30, 12:15] = True
    note_comp = Comp(2, 100, 20, 115, 50, int(m.sum()), m)
    comp_heads = {2: [Head(106.0, 26.0, 100.0, 21.0, 112.0, 31.0, 0.95, False)]}
    items, used = _detect_mid_clefs([note_comp], [bar], set(), comp_heads, staff, res)
    assert items == []
    assert 2 not in used


def test_analyze_staff_attaches_detached_eighth_flag():
    import cv2
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    # Filled notehead at (105, 50) with stem up to y=15
    note_img = np.zeros((40, 13), dtype=np.uint8)
    cv2.ellipse(note_img, (5, 34), (5, 4), -20, 0, 360, 255, -1)
    note_img[0:34, 9:11] = 255
    note_comp = Comp(1, 100, 15, 113, 55, int((note_img > 0).sum()), note_img > 0)
    # Detached flag right beside stem tip (x=115..120, y=18..34)
    flag_mask = np.ones((16, 5), dtype=bool)
    flag_comp = Comp(2, 115, 18, 120, 34, int(flag_mask.sum()), flag_mask)

    r = analyze_staff(staff, [clef, note_comp, flag_comp], [], 1, 0, [], None, "top")
    notes = [it for it in r.items if it.kind == "note"]
    rests = [it for it in r.items if it.kind == "rest"]
    assert len(notes) == 1
    assert notes[0].duration == Fraction(1, 8)
    assert notes[0].flags == 1
    assert rests == []


def test_is_common_time_survives_middle_line_cut():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_common_time

    sp = 10.0
    staff = NS(spacing=sp, lines=[20.0, 30.0, 40.0, 50.0, 60.0])
    # C-shape (24x22) centered on lines[2]=40, with a 2px middle-line cut in its left spine
    m = np.zeros((24, 22), dtype=bool)
    m[0:3, 4:18] = True
    m[21:24, 4:18] = True
    m[2:22, 0:4] = True
    m[11:13, 0:4] = False  # middle staff line erased through spine
    m[2:6, 17:22] = True
    m[18:22, 17:22] = True
    c = Comp(1, 70, 28, 92, 52, int(m.sum()), m)
    assert _is_common_time(c, staff)


def test_detect_staves_recovers_beam_shifted_fifth_line():
    bw = np.zeros((220, 400), dtype=np.uint8)
    # Staff 0: clean 5-line staff (sp=10)
    for k in range(5):
        bw[30 + k * 10, 40:360] = 255
    # Staff 1: 5-line staff (sp=10) with a thick beam touching above its top line (y=120)
    for k in range(5):
        bw[120 + k * 10, 40:360] = 255
    bw[116:120, 100:260] = 255
    staves, _ = cvstaff.detect_staves(bw)
    assert [s.n_lines for s in staves] == [5, 5]


def test_mid_clef_ignores_flagged_note_for_treble_clef():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, StaffResult, _detect_mid_clefs

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
    )
    res = StaffResult(staff)
    # Tall flagged note (4.3*sp) with central stem and a filled head in comp_heads
    m = np.zeros((43, 24), dtype=bool)
    m[:, 10:12] = True
    m[32:42, 0:11] = True
    m[0:14, 12:22] = True
    note_comp = Comp(5, 100, 15, 124, 58, int(m.sum()), m)
    comp_heads = {5: [Head(105.0, 52.0, 100.0, 47.0, 111.0, 57.0, 0.95, False)]}
    items, used = _detect_mid_clefs([note_comp], [], set(), comp_heads, staff, res)
    assert items == []
    assert 5 not in used


def test_analyze_staff_does_not_eat_hollow_half_note_as_time_signature():
    import cv2
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    # Stem-only component of a hollow half note right after clef (spanning 3.8 sp)
    stem_mask = np.zeros((38, 4), dtype=bool)
    stem_mask[:, 2:4] = True
    stem_comp = Comp(1, 50, 20, 54, 58, int(stem_mask.sum()), stem_mask)
    hole = Head(47.0, 55.0, 42.0, 50.0, 52.0, 60.0, 0.6, True)
    r = analyze_staff(staff, [clef, stem_comp], [], 1, 0, [hole], None, "top")
    assert not r.time_sig_seen
    assert any(it.kind == "note" for it in r.items)


def test_is_common_time_recognizes_bold_c_with_narrow_right_opening():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_common_time

    sp = 11.0
    staff = NS(spacing=sp, lines=[10.0, 21.0, 32.0, 43.0, 54.0])
    # Bold C (24x19) centered on lines[2]=32, with upper-right bulb + 1px residual at far right
    m = np.zeros((24, 19), dtype=bool)
    m[0:3, 2:17] = True
    m[21:24, 2:17] = True
    m[2:22, 0:5] = True
    m[3:12, 12:18] = True   # upper-right bulb
    m[13:20, 17:19] = True  # thin residual along far-right edge; interior 13..19, 6..14 is open
    m[18:22, 14:18] = True
    c = Comp(1, 72, 20, 91, 44, int(m.sum()), m)
    assert _is_common_time(c, staff)


def test_is_barline_rejects_sparse_wide_stem():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_barline

    staff = NS(spacing=10.0, top=20.0, bottom=60.0, height=40.0)
    # 5px wide sparse stem+stub (fill=0.30, max_row=3 <= 0.35*sp): not a barline
    m = np.zeros((40, 5), dtype=bool)
    m[:, 3:4] = True
    m[30:40, 1:4] = True
    c = Comp(1, 100, 20, 105, 60, int(m.sum()), m)
    assert not _is_barline(c, staff)


def test_detect_repeat_bars_handles_merged_thick_barline():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _detect_repeat_bars

    sp = 10.0
    staff = NS(spacing=sp, lines=[20.0, 30.0, 40.0, 50.0, 60.0], top=20.0, bottom=60.0, height=40.0)
    merged_bar = Comp(1, 200, 20, 206, 60, 240, np.ones((40, 6), bool))
    d1 = Comp(2, 190, 34, 193, 37, 9, np.ones((3, 3), bool))
    d2 = Comp(3, 190, 44, 193, 47, 9, np.ones((3, 3), bool))
    items, used = _detect_repeat_bars([merged_bar], [d1, d2], 50.0, staff)
    assert len(items) == 1
    assert items[0].bar_kind == ":|"
    assert used == {2, 3}


def test_detect_voltas_allows_barline_merged_right_drop():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Item, _detect_voltas

    sp = 10.0
    staff = NS(spacing=sp, lines=[40.0, 50.0, 60.0, 70.0, 80.0], top=40.0, bottom=80.0, height=40.0)
    m = np.zeros((62, 100), dtype=bool)
    m[0:2, :] = True        # top horizontal bar at y=18..20
    m[0:15, 0:2] = True     # left vertical hook
    m[0:62, 98:100] = True  # right vertical drop merged down to staff.bottom
    bracket = Comp(1, 100, 18, 200, 80, int(m.sum()), m)
    bar = Item("bar", 202.0, (200, 40, 205, 80), 1.0, 2, bar_kind=":|")
    voltas, used = _detect_voltas([bracket], [bar], staff)
    assert len(voltas) == 1
    assert voltas[0][4] == 1
    assert 1 in used


def test_find_heads_rejects_slanted_beam_segment():
    from music_reader.cv.symbols import Comp, find_heads

    sp = 11.0
    # 14x9 slanted beam segment (5px thick vertically, spanning 9px due to slant): not a filled notehead
    m = np.zeros((9, 14), dtype=bool)
    for x in range(14):
        y0 = max(0, 4 - x // 3)
        m[y0 : min(9, y0 + 5), x] = True
    c = Comp(1, 100, 10, 114, 19, int(m.sum()), m)
    assert find_heads(c, sp) == []


def test_extract_volta_barlines_recovers_merged_repeat_bars():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _extract_volta_barlines, _detect_repeat_bars

    sp = 10.0
    staff = NS(spacing=sp, lines=[40.0, 50.0, 60.0, 70.0, 80.0], top=40.0, bottom=80.0, height=40.0)
    # 1. volta bracket (x=100..200) whose right drop (x=198..200) is the thin barline
    m1 = np.zeros((62, 100), dtype=bool)
    m1[0:2, :] = True
    m1[0:15, 0:2] = True
    m1[0:62, 98:100] = True
    b1 = Comp(1, 100, 18, 200, 80, int(m1.sum()), m1)
    # 2. volta bracket (x=203..310) whose left drop (x=203..207) is the thick barline
    m2 = np.zeros((62, 107), dtype=bool)
    m2[0:2, :] = True
    m2[0:62, 0:4] = True
    b2 = Comp(2, 203, 18, 310, 80, int(m2.sum()), m2)
    d1 = Comp(3, 190, 54, 193, 57, 9, np.ones((3, 3), bool))
    d2 = Comp(4, 190, 64, 193, 67, 9, np.ones((3, 3), bool))

    recovered = _extract_volta_barlines([b1, b2], staff)
    assert len(recovered) == 2
    items, used = _detect_repeat_bars(recovered, [d1, d2], 50.0, staff)
    assert len(items) == 1
    assert items[0].bar_kind == ":|"
    assert used == {3, 4}


def test_analyze_staff_rejects_barline_bounded_pocket_holes():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 15, 10, 35, 70, 400, np.ones((60, 20), bool))
    bar = Comp(1, 200, 20, 202, 60, 80, np.ones((40, 2), bool))
    # White pocket directly against left side of barline (inner x1 = 202.5 - 2.5 = 200 == bar.x0)
    pocket = Head(195.0, 35.0, 187.5, 28.0, 202.5, 42.0, 0.6, True)
    # Genuine standalone whole note well away from the barline
    whole = Head(120.0, 40.0, 112.5, 33.0, 127.5, 47.0, 0.6, True)
    r = analyze_staff(staff, [clef, bar], [], 1, 0, [pocket, whole], None, "top")
    notes = [it for it in r.items if it.kind == "note"]
    assert len(notes) == 1
    assert abs(notes[0].x - 120.0) <= 1.0


def test_key_signature_nxt_skips_offstaff_lyrics_and_preserves_first_accidental():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff
    import music_reader.cv.symbols as cvsym

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Two key sharps (F#, C#) + a sharp belonging to the first note, with an off-staff lyric letter
    # whose x0 lies between the accidental and the notehead.
    sharp_mask = np.zeros((30, 9), dtype=bool)
    sharp_mask[:, 1:3] = True
    sharp_mask[:, 6:8] = True
    sharp_mask[8:12, :] = True
    sharp_mask[18:22, :] = True
    k1 = Comp(1, 45, 5, 54, 35, int(sharp_mask.sum()), sharp_mask)
    k2 = Comp(2, 56, 20, 65, 50, int(sharp_mask.sum()), sharp_mask)
    acc = Comp(3, 88, 28, 97, 58, int(sharp_mask.sum()), sharp_mask)
    lyric = Comp(4, 90, 92, 100, 104, 80, np.ones((12, 10), bool))  # off-staff below
    note_mask = np.zeros((46, 12), dtype=bool)
    note_mask[:, 9:11] = True
    note_mask[36:46, 0:11] = True
    note = Comp(5, 100, 9, 112, 55, int(note_mask.sum()), note_mask)
    head = Head(105.0, 50.0, 100.0, 45.0, 111.0, 55.0, 1.0, False)

    orig_find_heads = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: [head] if c.id == note.id else []
        r = analyze_staff(staff, [clef, k1, k2, acc, lyric, note], [], 1, 0, [], None, "top")
        assert r.key_fifths == 2
        assert not r.time_sig_seen
        notes = [it for it in r.items if it.kind == "note"]
        assert len(notes) == 1
        assert notes[0].accidental == "#"
    finally:
        cvsym.find_heads = orig_find_heads


def test_find_holes_accepts_oval_whole_note_up_to_090_sp_and_rejects_rectangle():
    import cv2
    from music_reader.cv.symbols import find_holes

    sp = 11.0
    bw = np.zeros((80, 140), dtype=np.uint8)
    # Oval whole-note white hole ~8x9 px (h=0.82*sp, fill~0.75) inside a thick black ring
    cv2.ellipse(bw, (35, 40), (7, 7), 0, 0, 360, 255, -1)
    cv2.ellipse(bw, (35, 40), (4, 4), 0, 0, 360, 0, -1)
    # Rectangular 8x9 pocket (fill=1.0, h=0.82*sp) between two staff lines and vertical strokes
    bw[30:51, 90:110] = 255
    bw[36:45, 96:104] = 0

    holes = find_holes(bw, sp)
    assert len(holes) == 1
    assert abs(holes[0].cx - 35.0) <= 1.5


def test_is_dot_rejects_flat_slur_fragment_and_deduplicates_vertically_split_dots():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, _is_dot, analyze_staff
    import music_reader.cv.symbols as cvsym

    sp = 11.0
    slur_frag = Comp(1, 100, 50, 105, 52, 10, np.ones((2, 5), bool))  # 5x2 flat fragment (aspect 2.5)
    round_dot = Comp(2, 100, 50, 104, 54, 14, np.ones((4, 4), bool))
    assert not _is_dot(slur_frag, sp)
    assert _is_dot(round_dot, sp)

    staff = NS(
        index=0, lines=[20.0, 31.0, 42.0, 53.0, 64.0], spacing=sp,
        top=20.0, bottom=64.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=44.0,
        position=lambda y: (64.0 - y) / (sp / 2.0), y_of=lambda p: 64.0 - p * (sp / 2.0),
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    note_mask = np.zeros((40, 12), dtype=bool)
    note_mask[:, 9:11] = True
    note_mask[30:40, 0:11] = True
    note = Comp(10, 100, 18, 112, 58, int(note_mask.sum()), note_mask)
    head = Head(105.0, 53.0, 100.0, 48.0, 112.0, 58.0, 0.6, True)
    # Two vertically stacked halves of one staff-line-split dot at x=119..123
    d_top = Comp(11, 119, 48, 123, 51, 12, np.ones((3, 4), bool))
    d_bot = Comp(12, 119, 52, 123, 56, 16, np.ones((4, 4), bool))
    # Separate horizontal second dot for a genuine double-dotted test
    d_second = Comp(13, 127, 50, 131, 54, 16, np.ones((4, 4), bool))

    orig_find_heads = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: [head] if c.id == note.id else []
        r1 = analyze_staff(staff, [clef, note, d_top, d_bot], [], 1, 0, [], None, "top")
        n1 = [it for it in r1.items if it.kind == "note"][0]
        assert n1.dots == 1

        r2 = analyze_staff(staff, [clef, note, d_top, d_bot, d_second], [], 1, 0, [], None, "top")
        n2 = [it for it in r2.items if it.kind == "note"][0]
        assert n2.dots == 2
    finally:
        cvsym.find_heads = orig_find_heads


def test_triplet_groups_rejects_lyric_letter_and_split_beam_groups():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Item, StaffResult, _triplet_groups

    sp = 10.0
    staff = NS(spacing=sp, lines=[20.0, 30.0, 40.0, 50.0, 60.0], top=20.0, bottom=60.0)
    res = StaffResult(staff)
    # Case 1: 3 beamed eighths sharing comp=10, but digit '3' sits inside a lyric word (adjacent letter at x=108..116)
    n1 = Item("note", 100.0, (95, 45, 105, 55), 0.9, 10, pos=2, duration=None, flags=1)
    n2 = Item("note", 120.0, (115, 45, 125, 55), 0.9, 10, pos=2, duration=None, flags=1)
    n3 = Item("note", 140.0, (135, 45, 145, 55), 0.9, 10, pos=2, duration=None, flags=1)
    digit = Comp(20, 117, 92, 125, 106, 60, np.ones((14, 8), bool))
    neighbor_letter = Comp(21, 107, 92, 115, 106, 60, np.ones((14, 8), bool))
    groups = _triplet_groups([n1, n2, n3], [digit], [], sp, lambda c: 1, res, content=[digit, neighbor_letter])
    assert groups == []

    # Case 2: isolated digit '3', but the 3 eighth notes span two separate beam components (comp 10 and comp 11)
    n3_other = Item("note", 140.0, (135, 45, 145, 55), 0.9, 11, pos=2, duration=None, flags=1)
    groups2 = _triplet_groups([n1, n2, n3_other], [digit], [], sp, lambda c: 1, res, content=[digit])
    assert groups2 == []


def test_extract_merged_accidental_separates_sharp_from_slur():
    from music_reader.cv.symbols import Comp, _extract_merged_accidental

    sp = 11.0
    # 40x34 component: sharp at x=25..34, y=0..32 connected at bottom to thin curved slur at x=0..38, y=28..33
    m = np.zeros((34, 40), dtype=bool)
    m[0:32, 27:29] = True   # left sharp leg
    m[0:32, 31:33] = True   # right sharp leg
    m[8:12, 25:35] = True   # upper crossbar
    m[19:23, 25:35] = True  # lower crossbar
    m[31:33, 2:36] = True   # thin slur touching bottom of sharp legs
    c = Comp(132, 581, 218, 621, 252, int(m.sum()), m)
    res = _extract_merged_accidental(c, sp)
    assert res is not None
    kind, sub = res
    assert kind == "#"
    assert 0.5 * sp <= sub.w <= 1.8 * sp


def test_classify_rest_accepts_quarter_rest_with_058_vertical_run():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _classify_rest

    sp = 11.0
    staff = NS(spacing=sp, lines=[20.0, 31.0, 42.0, 53.0, 64.0], top=20.0, bottom=64.0)
    # 11x33 quarter rest whose zigzag middle has a 19px (0.576*h) vertical run in one column
    m = np.zeros((33, 11), dtype=bool)
    m[0:10, 2:5] = True
    m[8:27, 5:6] = True  # 19px run (57.6% of h)
    m[24:33, 6:9] = True
    c = Comp(1, 100, 26, 111, 59, int(m.sum()), m)
    r = _classify_rest(c, staff)
    assert r is not None and r[0] == "quarter rest"

    # A tall 6.5*sp two-voice half-note component (up-stem + down-stem) must NOT be classified as a rest
    m_tall = np.zeros((72, 12), dtype=bool)
    m_tall[0:32, 9:11] = True
    m_tall[30:42, 0:12] = True
    m_tall[40:72, 1:3] = True
    c_tall = Comp(2, 140, 8, 152, 80, int(m_tall.sum()), m_tall)
    assert _classify_rest(c_tall, staff) is None


def test_read_time_block_reads_dual_alternating_meter():
    from PIL import Image, ImageDraw, ImageFont
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _read_time_block

    sp = 16.0
    staff = NS(spacing=sp, lines=[20.0, 36.0, 52.0, 68.0, 84.0], top=20.0, bottom=84.0, thickness=1.5)
    # Render side-by-side 2/2 and 3/2 in a 64px-tall canvas centered on staff.lines[2]=52
    pil = Image.new("L", (56, 64), 0)
    draw = ImageDraw.Draw(pil)
    f = ImageFont.load_default(30)
    draw.text((4, -2), "2", fill=255, font=f)
    draw.text((4, 30), "2", fill=255, font=f)
    draw.text((32, -2), "3", fill=255, font=f)
    draw.text((32, 30), "2", fill=255, font=f)
    canvas = np.array(pil)
    left_mask = canvas[:, :26] > 127
    right_mask = canvas[:, 28:54] > 127
    c1 = Comp(1, 80, 20, 106, 84, int(left_mask.sum()), left_mask)
    c2 = Comp(2, 108, 20, 134, 84, int(right_mask.sum()), right_mask)
    read = _read_time_block([c1, c2], 0, 70.0, staff)
    assert read is not None
    assert read[0] == "2/2+3/2"


def test_is_tick_barline_detects_mensurstrich_above_top_line():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_tick_barline

    sp = 11.0
    staff = NS(spacing=sp, top=17.0, bottom=61.0, height=44.0)
    # 2x22 vertical stroke straddling staff.top=17 (y=7..29): valid tick barline
    tick = Comp(1, 166, 7, 168, 29, 44, np.ones((22, 2), bool))
    assert _is_tick_barline(tick, staff)
    # Too tall / stem-like reaching deep into staff (y=7..45): not a tick barline
    stem = Comp(2, 200, 7, 202, 45, 76, np.ones((38, 2), bool))
    assert not _is_tick_barline(stem, staff)


def test_is_common_time_accepts_bold_c_opening_below_056h():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_common_time

    sp = 11.2
    staff = NS(spacing=sp, lines=[22.7, 34.0, 45.0, 56.5, 67.5])
    # Bold C (24x19) whose upper right bulb reaches row 12 (0.50*h) and is open below (rows 13..20)
    m = np.zeros((24, 19), dtype=bool)
    m[0:21, 0:6] = True       # thick left spine
    m[0:3, 2:17] = True       # top arch
    m[19:21, 3:16] = True     # bottom arch
    m[3:13, 11:18] = True     # upper-right bulb ending at row 12
    m[13:19, 17:19] = True    # 2px serif tail along far right; interior cols 6..14 are empty
    c = Comp(1, 95, 34, 114, 58, int(m.sum()), m)
    assert _is_common_time(c, staff)


def test_read_time_block_merges_split_common_and_cut_time_across_offstaff_lyrics():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _read_time_block

    sp = 11.2
    staff = NS(spacing=sp, lines=[22.7, 34.0, 45.0, 56.5, 67.5], top=22.7, bottom=67.5, thickness=1.5)
    # Split bold C (left spine + right bulb) with an off-staff lyric interleaved by x0
    m = np.zeros((24, 19), dtype=bool)
    m[0:21, 0:6] = True
    m[0:3, 2:17] = True
    m[19:21, 3:16] = True
    m[3:13, 11:18] = True
    c_left = Comp(1, 84, 34, 94, 58, int(m[:, :10].sum()), m[:, :10])
    lyric = Comp(2, 88, 102, 96, 116, 80, np.ones((14, 8), bool))  # off-staff below
    c_right = Comp(3, 95, 34, 103, 58, int(m[:, 11:].sum()), m[:, 11:])
    read = _read_time_block([c_left, lyric, c_right], 0, 70.0, staff)
    assert read is not None
    assert read[0] == "4/4"
    assert read[5] == 3  # spans through index 2 (c_right)

    # Split cut time C| (left arc + vertical slash + right tip)
    cm = np.zeros((34, 18), dtype=bool)
    cm[6:28, 0:4] = True     # left spine
    cm[5:8, 2:15] = True     # top arch
    cm[26:29, 2:15] = True   # bottom arch
    cm[0:34, 8:10] = True    # central vertical slash
    cm[8:13, 13:17] = True   # top-right tip
    p1 = Comp(10, 99, 28, 106, 62, int(cm[:, :7].sum()), cm[:, :7])
    p2 = Comp(11, 106, 28, 109, 62, int(cm[:, 7:10].sum()), cm[:, 7:10])
    p3 = Comp(12, 110, 28, 117, 62, int(cm[:, 11:].sum()), cm[:, 11:])
    read_cut = _read_time_block([p1, p2, p3], 0, 85.0, staff)
    assert read_cut is not None
    assert read_cut[0] == "2/2"


def test_read_time_block_rejects_single_quarter_rest():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _read_time_block

    sp = 11.0
    staff = NS(spacing=sp, lines=[20.0, 31.0, 42.0, 53.0, 64.0], top=20.0, bottom=64.0, thickness=1.5)
    # Zigzag quarter rest (11x34, 3.1*sp tall) right after a barline
    m = np.zeros((34, 11), dtype=bool)
    m[0:10, 2:5] = True
    m[8:26, 5:6] = True
    m[24:34, 6:9] = True
    qrest = Comp(1, 100, 25, 111, 59, int(m.sum()), m)
    assert _read_time_block([qrest], 0, 90.0, staff) is None


def test_extract_embedded_sharps_removes_sharp_inside_beamed_component():
    from music_reader.cv.symbols import Comp, Head, _extract_embedded_sharps

    sp = 11.0
    # 66x68 beamed component containing two solid noteheads (x=0..12, x=52..65) and an embedded sharp at x=40..49
    m = np.zeros((68, 66), dtype=bool)
    m[0:5, 10:64] = True     # beam
    m[0:50, 10:12] = True    # left stem
    m[40:50, 0:12] = True    # left head
    m[0:56, 63:65] = True    # right stem
    m[45:56, 53:65] = True   # right head
    # Embedded sharp at x=40..49, y=34..66
    m[34:66, 41:43] = True
    m[34:66, 46:48] = True
    m[43:47, 40:50] = True
    m[54:58, 40:50] = True
    c = Comp(5, 140, 11, 206, 79, int(m.sum()), m)
    h_left = Head(146.0, 56.0, 140.0, 51.0, 152.0, 61.0, 1.0, False)
    h_sharp_top = Head(185.0, 58.0, 180.0, 54.0, 190.0, 63.0, 0.65, True)
    h_sharp_bot = Head(185.0, 68.0, 180.0, 63.0, 190.0, 74.0, 0.82, False)
    h_right = Head(199.0, 61.0, 193.0, 56.0, 205.0, 67.0, 1.0, False)
    out = _extract_embedded_sharps(c, [h_left, h_sharp_top, h_sharp_bot, h_right], sp)
    assert out is not None
    kept, accs = out
    assert len(kept) == 2
    assert len(accs) == 1 and accs[0][0] == "#"


def test_split_accidental_merges_across_interleaved_offstaff_lyric():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff
    import music_reader.cv.symbols as cvsym

    sp = 11.0
    staff = NS(
        index=0, lines=[20.0, 31.0, 42.0, 53.0, 64.0], spacing=sp,
        top=20.0, bottom=64.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=44.0,
        position=lambda y: (64.0 - y) / (sp / 2.0), y_of=lambda p: 64.0 - p * (sp / 2.0),
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Split sharp at x=150..154 and x=155..160 with an off-staff lyric at x=152..162 in between
    m_l = np.zeros((35, 4), dtype=bool)
    m_l[:, 1:3] = True
    m_l[9:13, :] = True
    m_l[21:25, :] = True
    m_r = np.zeros((35, 5), dtype=bool)
    m_r[:, 1:3] = True
    m_r[9:13, :] = True
    m_r[21:25, :] = True
    s_left = Comp(1, 150, 25, 154, 60, int(m_l.sum()), m_l)
    lyric = Comp(2, 152, 95, 162, 108, 90, np.ones((13, 10), bool))
    s_right = Comp(3, 155, 25, 160, 60, int(m_r.sum()), m_r)
    note_m = np.zeros((44, 12), dtype=bool)
    note_m[:, 9:11] = True
    note_m[34:44, 0:11] = True
    note = Comp(4, 164, 10, 176, 54, int(note_m.sum()), note_m)
    head = Head(169.0, 47.0, 164.0, 42.0, 175.0, 53.0, 1.0, False)

    orig_find_heads = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: [head] if c.id == note.id else []
        r = analyze_staff(staff, [clef, s_left, lyric, s_right, note], [], 1, 0, [], None, "top")
        notes = [it for it in r.items if it.kind == "note"]
        assert len(notes) == 1
        assert notes[0].accidental == "#"
    finally:
        cvsym.find_heads = orig_find_heads


def test_hole_owner_prefers_stemmed_component_in_two_voice_chord():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Upper-voice stem up (smaller area) touching E4 hole at cy=60
    up_m = np.zeros((37, 10), dtype=bool)
    up_m[:, 8:10] = True
    up_comp = Comp(1, 150, 26, 160, 63, int(up_m.sum()), up_m)
    # Lower-voice stem down (larger area, starting below E4 at y=70) overlapping E4 bbox slightly
    dn_m = np.zeros((42, 12), dtype=bool)
    dn_m[10:, 0:3] = True
    dn_comp = Comp(2, 148, 60, 160, 102, int(dn_m.sum()), dn_m)
    hole = Head(154.0, 60.0, 148.0, 55.0, 160.0, 65.0, 0.6, True)
    r = analyze_staff(staff, [clef, up_comp, dn_comp], [], 1, 0, [hole], None, "top")
    notes = [it for it in r.items if it.kind == "note"]
    assert len(notes) == 1
    assert notes[0].stem == "up"
    assert notes[0].duration == __import__("fractions").Fraction(1, 2)


def test_count_flags_finds_outer_flag_hook_at_070_sp():
    from music_reader.cv.symbols import Comp, Head, _count_flags

    sp = 11.0
    # Downward-stemmed eighth note whose flag inner curve was grazed by a staff line,
    # leaving a 5px vertical hook at dx=+0.70*sp (x=8) near y_tip=44
    m = np.zeros((45, 14), dtype=bool)
    m[0:12, 0:12] = True    # notehead at top
    m[0:45, 0:2] = True     # downward stem at x=0..1
    m[30:35, 7:10] = True   # outer flag hook at dx=0.65..0.80*sp
    c = Comp(1, 100, 100, 114, 145, int(m.sum()), m)
    h = Head(106.0, 106.0, 100.0, 100.0, 112.0, 112.0, 1.0, False)
    assert _count_flags(c, h, "down", (100, 144), sp) == 1


def test_mid_clef_rejects_quarter_rest_after_barline():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Item, StaffResult, _detect_mid_clefs

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=10.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
    )
    res = StaffResult(staff)
    bar = Item("bar", 90.0, (89, 20, 91, 60), 1.0, 1, bar_kind="|")
    # Narrow top-heavy quarter rest (10x32 px) immediately after a barline
    m = np.zeros((32, 10), dtype=bool)
    m[0:14, 2:8] = True
    m[14:24, 4:7] = True
    m[24:32, 5:8] = True
    qrest = Comp(2, 102, 24, 112, 56, int(m.sum()), m)
    items, used = _detect_mid_clefs([qrest], [bar], set(), {2: []}, staff, res)
    assert items == []
    assert 2 not in used


def test_chord_symbol_accidental_above_staff_is_not_orphan():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[40.0, 50.0, 60.0, 70.0, 80.0], spacing=sp,
        top=40.0, bottom=80.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (80.0 - y) / 5.0, y_of=lambda p: 80.0 - p * 5.0,
    )
    clef = Comp(0, 10, 28, 34, 92, 600, np.ones((64, 24), bool))
    # Chord symbol "Eb" sitting above the staff (y=8..32): capital 'E' + flat 'b'
    letter_e = Comp(1, 100, 12, 112, 30, 120, np.ones((18, 12), bool))
    flat_m = np.zeros((24, 9), dtype=bool)
    flat_m[:, 0:2] = True
    flat_m[14:24, 2:9] = True
    chord_flat = Comp(2, 114, 8, 123, 32, int(flat_m.sum()), flat_m)
    r = analyze_staff(staff, [clef, letter_e, chord_flat], [], 1, 0, [], None, "top")
    assert not any(d.code == "ORPHAN_ACCIDENTAL" for d in r.diagnostics)


def test_extract_tie_merged_barlines_splits_barline_and_keeps_tie():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _extract_tie_merged_barlines

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
    )
    # 36x44 component: vertical barline at col 18..20 crossed by a thin tie arc at rows 39..42
    m = np.zeros((44, 36), dtype=bool)
    m[0:41, 18:20] = True
    m[40:43, 0:36] = True
    c = Comp(5, 150, 20, 186, 64, int(m.sum()), m)
    bars, skip, frags = _extract_tie_merged_barlines([c], {5: []}, [], set(), staff)
    assert len(bars) == 1
    assert bars[0].x0 == 168 and bars[0].x1 == 170
    assert 5 in skip
    assert len(frags) >= 2


def test_severed_beam_reattaches_neighbour_eighth_note():
    import cv2
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Left beamed eighth note whose beam extends across to x=147 (2px short of right note's stem at x=149)
    m1 = np.zeros((40, 48), dtype=bool)
    img1 = np.zeros((40, 48), dtype=np.uint8)
    cv2.ellipse(img1, (5, 34), (5, 4), -20, 0, 360, 255, -1)
    img1[0:34, 9:11] = 255
    img1[0:4, 9:48] = 255  # beam reaching across to x=147
    m1 = img1 > 0
    c1 = Comp(1, 100, 20, 148, 60, int(m1.sum()), m1)
    # Right eighth note severed by 2px from the beam end
    img2 = np.zeros((40, 12), dtype=np.uint8)
    cv2.ellipse(img2, (5, 34), (5, 4), -20, 0, 360, 255, -1)
    img2[0:34, 9:11] = 255
    m2 = img2 > 0
    c2 = Comp(2, 140, 20, 152, 60, int(m2.sum()), m2)
    r = analyze_staff(staff, [clef, c1, c2], [], 1, 0, [], None, "top")
    notes = [it for it in r.items if it.kind == "note"]
    assert len(notes) == 2
    assert [n.duration for n in notes] == [Fraction(1, 8), Fraction(1, 8)]


def test_harmonic_second_merges_two_voice_column():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff
    import music_reader.cv.symbols as cvsym

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Upper voice F4 (pos=1, cy=55) stem up at x=100..111; lower voice E4 (pos=0, cy=60) stem down at x=112..123
    m_up = np.zeros((38, 11), dtype=bool)
    m_up[:, 9:11] = True
    m_up[28:38, 0:11] = True
    c_up = Comp(1, 100, 22, 111, 60, int(m_up.sum()), m_up)
    m_dn = np.zeros((38, 11), dtype=bool)
    m_dn[:, 0:2] = True
    m_dn[0:10, 0:11] = True
    c_dn = Comp(2, 112, 55, 123, 93, int(m_dn.sum()), m_dn)
    h_up = Head(105.0, 55.0, 100.0, 50.0, 111.0, 60.0, 1.0, False)
    h_dn = Head(117.0, 60.0, 112.0, 55.0, 123.0, 65.0, 1.0, False)
    orig = cvsym.find_heads
    try:
        cvsym.find_heads = lambda c, s: [h_up] if c.id == 1 else ([h_dn] if c.id == 2 else [])
        r = analyze_staff(staff, [clef, c_up, c_dn], [], 1, 0, [], None, "top")
        notes = [it for it in r.items if it.kind == "note"]
        assert len(notes) == 1
        assert notes[0].pos == 1
        assert any(d.code == "CHORD_OR_POLYPHONY" for d in r.diagnostics)
    finally:
        cvsym.find_heads = orig


def test_classify_digit_engraving_6_3_5_2_vs_8():
    from music_reader.cv import digits as cvdigits

    for expected in ("2", "3", "5", "6"):
        tmpl = cvdigits._engraving_digit(expected) > 127
        ys, xs = np.nonzero(tmpl)
        crop = tmpl[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        ranked = cvdigits.classify_digit(crop)
        assert ranked[0][0] == expected


def test_group_systems_detects_left_choral_bracket():
    bw = np.zeros((220, 400), dtype=np.uint8)
    for top in (40, 130):
        for k in range(5):
            bw[top + 10 * k, 60:360] = 255
    # Choral system bracket 15px (1.5*sp) to the left of staff.x0=60, spanning top of staff 0 to bottom of staff 1
    bw[40:171, 44:47] = 255
    staves, _ = cvstaff.detect_staves(bw)
    groups = cvstaff.group_systems(staves, bw)
    assert len(groups) == 1 and len(groups[0]) == 2


def test_mid_system_time_change_rejects_stemmed_note_after_barline():
    import cv2
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    bar = Comp(1, 100, 20, 102, 60, 80, np.ones((40, 2), bool))
    # Downward-stemmed note (high head + stem down) right after a barline: must NOT be read as e.g. 9/1 time change
    note_img = np.zeros((40, 12), dtype=np.uint8)
    cv2.ellipse(note_img, (6, 6), (5, 4), -20, 0, 360, 255, -1)
    note_img[6:40, 1:3] = 255
    note = Comp(2, 108, 20, 120, 60, int((note_img > 0).sum()), note_img > 0)
    r = analyze_staff(staff, [clef, bar, note], [], 1, 0, [], None, "top")
    assert not any(it.kind == "time_change" for it in r.items)
    assert any(it.kind == "note" for it in r.items)


def test_staff_position_piecewise_uneven_lines():
    # Alternating 14px / 18px gaps (as produced when upscaling low-res PNGs)
    lines = [100.0, 114.0, 132.0, 146.0, 164.0]
    s = cvstaff.Staff(lines=lines, x0=0, x1=400, spacing=16.0, thickness=2.0)
    for idx, y in enumerate(lines):
        expected_pos = 2 * (4 - idx)
        assert abs(s.position(y) - expected_pos) < 1e-6
        assert abs(s.y_of(expected_pos) - y) < 1e-6
    # Space midpoints between uneven lines map cleanly to odd half-spaces
    for idx in range(4):
        mid_y = (lines[idx] + lines[idx + 1]) / 2.0
        expected_pos = 2 * (4 - idx) - 1
        assert abs(s.position(mid_y) - expected_pos) < 1e-6
        assert abs(s.y_of(expected_pos) - mid_y) < 1e-6
    # Outside the staff extrapolates linearly by spacing / 2
    assert abs(s.position(84.0) - 10.0) < 1e-6
    assert abs(s.position(180.0) - (-2.0)) < 1e-6


def test_find_heads_splits_touching_harmonic_second():
    import cv2
    from music_reader.cv.symbols import Comp, find_heads

    sp = 16.0
    img = np.zeros((116, 36), dtype=np.uint8)
    # Central vertical opposing stems
    img[:, 16:19] = 255
    # Left head slightly higher (y=50), right head slightly lower (y=58): touching harmonic second
    cv2.ellipse(img, (10, 50), (9, 7), -15, 0, 360, 255, -1)
    cv2.ellipse(img, (25, 58), (9, 7), -15, 0, 360, 255, -1)
    m = img > 0
    c = Comp(1, 100, 100, 136, 216, int(m.sum()), m)
    hs = find_heads(c, sp)
    assert len(hs) == 2
    hs.sort(key=lambda h: h.cx)
    assert hs[0].cy < hs[1].cy - 3.0


def test_count_flags_ignores_distant_stray_ink_and_left_side_on_narrow_note():
    from music_reader.cv.symbols import Comp, Head, _count_flags

    sp = 16.0
    # 1. Wide beamed component: single 8th beam at tip (y=0..8) + stray lower-voice ink at y=26..32 (>0.70*sp gap)
    m = np.zeros((70, 60), dtype=bool)
    m[0:60, 14:17] = True       # up-stem at x=15
    m[0:8, 14:58] = True        # single 8th beam
    m[26:32, 18:55] = True      # stray ink separated by 18px = 1.125*sp white gap
    h = Head(108.0, 160.0, 100.0, 153.0, 117.0, 167.0, 1.0, False)
    c = Comp(1, 100, 100, 160, 170, int(m.sum()), m)
    assert _count_flags(c, h, "up", (115, 100), sp, col_heads=[h]) == 1

    # 2. Stacked two-voice quarter-note column: peer head at bottom of stem is NOT counted as a flag
    m2 = np.zeros((96, 19), dtype=bool)
    m2[:, 14:17] = True
    m2[80:95, 2:16] = True  # lower peer notehead at bottom of stem
    h2 = Head(109.0, 140.0, 100.0, 133.0, 118.0, 147.0, 1.0, False)
    h_low = Head(109.0, 187.5, 100.0, 180.0, 118.0, 195.0, 1.0, False)
    c2 = Comp(2, 100, 100, 119, 196, int(m2.sum()), m2)
    assert _count_flags(c2, h2, "down", (115, 195), sp, col_heads=[h2, h_low]) == 0


def test_classify_rest_rejects_top_line_bar_and_accepts_upscaled_quarter_rest():
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _classify_rest

    sp = 16.0
    staff = NS(lines=[100.0, 116.0, 132.0, 148.0, 164.0], top=100.0, bottom=164.0, spacing=sp)
    # Beam fragment sitting on top line (lines[0]=100) must NOT be misclassified as a whole rest
    bar_m = np.ones((7, 22), dtype=bool)
    top_bar = Comp(1, 50, 97, 72, 104, int(bar_m.sum()), bar_m)
    assert _classify_rest(top_bar, staff) is None

    # Genuine whole rest hanging directly beneath lines[1]=116
    wrest = Comp(2, 50, 116, 72, 123, int(bar_m.sum()), bar_m)
    assert _classify_rest(wrest, staff) == ("whole rest", Fraction(1))

    # Upscaled quarter rest (1.15*sp x 3.1*sp) with one 0.68*h vertical zigzag column (< 0.75*h)
    q_m = np.zeros((50, 18), dtype=bool)
    q_m[8:42, 9:11] = True  # 34/50 = 0.68*h run
    q_m[2:14, 4:9] = True
    q_m[36:48, 11:16] = True
    qrest = Comp(3, 90, 106, 108, 156, int(q_m.sum()), q_m)
    assert _classify_rest(qrest, staff) == ("quarter rest", Fraction(1, 4))


def test_same_component_thin_beam_recovered():
    import cv2
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 12.0
    staff = NS(
        index=0, lines=[20.0, 32.0, 44.0, 56.0, 68.0], spacing=sp,
        top=20.0, bottom=68.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=48.0,
        position=lambda y: (68.0 - y) / 6.0, y_of=lambda p: 68.0 - p * 6.0,
    )
    clef = Comp(0, 10, 8, 36, 80, 700, np.ones((72, 26), bool))
    # Two D4 notes joined at stem tips by a thin 1px beam (as left after staff-line removal on a line)
    img = np.zeros((44, 52), dtype=np.uint8)
    cv2.ellipse(img, (6, 38), (6, 5), -20, 0, 360, 255, -1)
    cv2.ellipse(img, (44, 38), (6, 5), -20, 0, 360, 255, -1)
    img[0:38, 11:13] = 255
    img[0:38, 49:51] = 255
    img[0:1, 11:51] = 255  # 1px beam surviving staff-line removal (< 0.15*sp)
    m = img > 0
    c = Comp(1, 100, 36, 152, 80, int(m.sum()), m)
    r = analyze_staff(staff, [clef, c], [], 1, 0, [], None, "top")
    notes = [it for it in r.items if it.kind == "note"]
    assert len(notes) == 2
    assert [n.duration for n in notes] == [Fraction(1, 8), Fraction(1, 8)]


def test_cautionary_time_signature_after_final_barline_not_rest():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=200.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    bar = Comp(1, 175, 20, 177, 60, 80, np.ones((40, 2), bool))
    # Cautionary two-part time signature after the final barline (no notes follow)
    d_top = Comp(2, 182, 21, 194, 39, 100, np.ones((18, 12), bool))
    d_bot = Comp(3, 182, 41, 194, 59, 100, np.ones((18, 12), bool))
    r = analyze_staff(staff, [clef, bar, d_top, d_bot], [], 1, 0, [], None, "top")
    assert not any(it.kind == "rest" for it in r.items)
    assert not any(it.kind == "time_change" for it in r.items)


def test_build_voice_applies_system_start_meter_change_after_mid_system_change():
    from fractions import Fraction
    from types import SimpleNamespace as NS
    from music_reader.assemble import build_voice
    from music_reader.cv.symbols import Item, StaffResult
    from music_reader.ir import KeySignature

    staff = NS(index=0)
    # System 0 starts 3/4, switches mid-system to 2/4
    r0 = StaffResult(staff, time_signature="3/4")
    r0.items = [
        Item("note", 10.0, (0, 0, 1, 1), 0.9, 1, pos=2, duration=Fraction(3, 4)),
        Item("bar", 20.0, (0, 0, 1, 1), 1.0, 2, bar_kind="|"),
        Item("time_change", 25.0, (0, 0, 1, 1), 0.9, 3, meter="2/4"),
        Item("note", 30.0, (0, 0, 1, 1), 0.9, 4, pos=2, duration=Fraction(1, 2)),
        Item("bar", 40.0, (0, 0, 1, 1), 1.0, 5, bar_kind="|"),
    ]
    # System 1 switches back to 3/4 in its staff header
    r1 = StaffResult(staff, time_signature="3/4")
    r1.items = [
        Item("note", 10.0, (0, 0, 1, 1), 0.9, 6, pos=4, duration=Fraction(3, 4)),
        Item("bar", 20.0, (0, 0, 1, 1), 1.0, 7, bar_kind="|"),
    ]
    diags = []
    v = build_voice([(r0, 1, 0), (r1, 1, 1)], KeySignature(0, "major"), diags)
    assert [str(m.meter) if m.meter else None for m in v.measures] == [None, "2/4", "3/4"]


def test_is_tick_barline_accepts_thin_skewed_stroke():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, _is_tick_barline

    sp = 11.0
    staff = NS(top=100.0, bottom=144.0, spacing=sp)
    # 1px-wide tick barline straddling top line with a 1px horizontal drift across 22 rows (w=3, fill=0.36)
    m = np.zeros((22, 3), dtype=bool)
    m[0:10, 0] = True
    m[9:15, 1] = True
    m[14:22, 2] = True
    c = Comp(1, 100, 90, 103, 112, int(m.sum()), m)
    assert _is_tick_barline(c, staff)


def test_broken_ring_header_hollow_half_note_not_swallowed_as_time_sig():
    from types import SimpleNamespace as NS
    from music_reader.cv.symbols import Comp, Head, analyze_staff

    sp = 10.0
    staff = NS(
        index=0, lines=[20.0, 30.0, 40.0, 50.0, 60.0], spacing=sp,
        top=20.0, bottom=60.0, x0=0.0, x1=300.0, uid=0, thickness=1.5, height=40.0,
        position=lambda y: (60.0 - y) / 5.0, y_of=lambda p: 60.0 - p * 5.0,
    )
    clef = Comp(0, 10, 8, 34, 72, 600, np.ones((64, 24), bool))
    # Two-piece broken-ring hollow F4 half note right after clef: left arc + right stem sharing one hole
    arc = Comp(1, 46, 51, 51, 58, 20, np.ones((7, 5), bool))
    stem_m = np.zeros((40, 6), dtype=bool)
    stem_m[:, 3:5] = True
    stem_m[31:39, 0:5] = True
    stem = Comp(2, 53, 20, 59, 60, int(stem_m.sum()), stem_m)
    hole = Head(51.5, 54.5, 46.0, 50.0, 56.0, 59.0, 0.6, True)
    r = analyze_staff(staff, [clef, arc, stem], [], 1, 0, [hole], None, "top")
    assert not r.time_sig_seen
    assert any(it.kind == "note" and it.hollow for it in r.items)


def test_classify_digit_bold_engraving_2_with_tiny_speck_beats_8():
    import cv2
    from music_reader.cv import digits as cvdigits

    # Bold engraving '2' with a pinched upper loop + tiny 2px noise speck in top rim + solid flat base
    m = cvdigits._engraving_digit("2") > 127
    ys, xs = np.nonzero(m)
    crop = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    small = cv2.resize(crop.astype(np.uint8) * 255, (15, 21), interpolation=cv2.INTER_AREA) > 127
    small[1, 3] = False  # tiny 1-2px anti-aliasing notch inside top arch
    ranked = cvdigits.classify_digit(small)
    assert ranked[0][0] == "2"
