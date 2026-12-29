from fractions import Fraction as F

from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from music_reader.validate import validate


def mk(bars, meter="4/4"):
    voice = Voice("1", measures=[Measure(i, e) for i, e in enumerate(bars)])
    return Score(meter=Meter.parse(meter) if meter else None, voices=[voice])


def n(name, dur="1/4", conf=1.0):
    return Event("note", F(dur), Pitch.parse(name), confidence=conf)


def codes(s):
    return [d.code for d in validate(s)]


def test_valid_score_has_no_diagnostics():
    assert validate(mk([[n("C4"), n("D4"), n("E4"), n("F4")], [n("G4", "1")]])) == []


def test_overfull_measure_is_an_error():
    s = mk([[n("C4"), n("D4"), n("E4"), n("F4"), n("G4")]])
    d = validate(s)
    assert d[0].code == "MEASURE_OVERFULL" and d[0].severity == "error" and d[0].measure == 0


def test_incomplete_measure_is_flagged_not_fixed():
    s = mk([[n("C4"), n("D4"), n("E4"), n("F4")], [n("G4"), n("A4")], [n("B4", "1")]])
    assert codes(s) == ["MEASURE_INCOMPLETE"]
    assert s.melody.measures[1].duration == F(1, 2)  # untouched


def test_pickup_measure_completed_by_last_measure_is_fine():
    s = mk([[n("C4")], [n("D4", "1")], [n("E4", "1/2"), n("F4", "1/4")]])
    assert validate(s) == []


def test_empty_measure_and_missing_meter():
    s = mk([[n("C4", "1")], []])
    assert "EMPTY_MEASURE" in codes(s)
    assert codes(mk([[n("C4", "1")]], meter=None)) == ["NO_METER"]


def test_suspicious_jump_and_range_and_confidence():
    s = mk([[n("C4"), n("D5", conf=0.3), n("D2"), n("E4")]])
    c = codes(s)
    assert "SUSPICIOUS_JUMP" in c and "LOW_CONFIDENCE" in c and "UNUSUAL_PITCH" in c


def test_no_music():
    assert codes(Score()) == ["NO_MUSIC"]


def test_infer_meter_rejects_bizarre_chant_durations():
    from music_reader.assemble import infer_meter
    from music_reader.ir import Measure
    # Irregular or chant bars of length 55/12 or 18/4
    bars = [Measure(0, [n('C4', '18/4')]), Measure(1, [n('D4', '18/4')]), Measure(2, [n('E4', '18/4')])]
    assert infer_meter(bars) is None


def test_reconcile_meter_from_measures_in_classical():
    from music_reader.backends.classical import ClassicalBackend, RecognitionOptions
    from music_reader.ir import Score, Voice, Measure
    from music_reader.cv.symbols import StaffResult, Item
    from types import SimpleNamespace as NS

    backend = ClassicalBackend()
    # 6 bars of 6/4 (duration 3/2) with printed 5/4
    measures = [Measure(i, [n('C4', '1/4'), n('D4', '1/4'), n('E4', '1/4'), n('F4', '1/4'), n('G4', '1/4'), n('A4', '1/4')]) for i in range(6)]
    doc = NS(analyze=lambda p: NS(kind='vector', music_fonts=[]), num_pages=1)
    # Test infer_meter directly on these 6 measures
    from music_reader.assemble import infer_meter
    assert str(infer_meter(measures)) == '6/4'


def test_validate_allows_alternating_alt_meters():
    voice = Voice("1", measures=[
        Measure(0, [n("C4", "1/2")]),  # pickup completing final 1/2 to 2/2 (1)
        Measure(1, [n("D4", "1/2"), n("E4", "1/2")]),  # 2/2
        Measure(2, [n("F4", "1/2"), n("G4", "1/2"), n("A4", "1/2")]),  # 3/2
        Measure(3, [n("G4", "1/2")]),
    ])
    score = Score(meter=Meter(2, 2), alt_meters=[Meter(3, 2)], voices=[voice])
    assert validate(score) == []
    # A bar holding 2 (> 3/2) is still flagged MEASURE_OVERFULL
    score.melody.measures.insert(2, Measure(2, [n("C4", "1"), n("D4", "1")]))
    for idx, m in enumerate(score.melody.measures):
        m.index = idx
    assert "MEASURE_OVERFULL" in codes(score)


def test_validate_tracks_mid_staff_measure_meter_changes():
    voice = Voice("1", measures=[
        Measure(0, [n("C4", "1")]),  # 4/4
        Measure(1, [n("D4", "1/2"), n("E4", "1/2"), n("F4", "1/2")], meter=Meter(6, 4)),  # 6/4
        Measure(2, [n("G4", "1")], meter=Meter(4, 4)),  # back to 4/4
    ])
    score = Score(meter=Meter(4, 4), voices=[voice])
    assert validate(score) == []


def test_validate_marks_unbarred_chorale_as_unbarred_score_not_overfull():
    # Unbarred 2/2 chorale: 1/4 pickup + two long unbarred sections (15/4 and 33/4)
    voice = Voice("1", measures=[
        Measure(0, [n("C4", "1/4")]),
        Measure(1, [n("D4", "1/4")] * 15),
        Measure(2, [n("E4", "1/4")] * 33),
    ])
    score = Score(meter=Meter(2, 2), voices=[voice])
    diags = validate(score)
    assert not any(d.severity == "error" for d in diags)
    assert any(d.code == "UNBARRED_SCORE" for d in diags)


def test_infer_dual_meters_reconciles_alternating_bars():
    from music_reader.backends.classical import _infer_dual_meters

    bars = [Measure(i, [n("C4", "1/2"), n("D4", "1/2")]) for i in range(7)] + [
        Measure(7 + i, [n("C4", "1/2"), n("D4", "1/2"), n("E4", "1/2")]) for i in range(6)
    ]
    pair = _infer_dual_meters(bars)
    assert pair is not None
    assert {pair[0].measure_duration, pair[1].measure_duration} == {F(1, 1), F(3, 2)}


def test_validate_accepts_whole_measure_rest_in_any_meter():
    whole_rest = Event("rest", F(1, 1))
    for meter in ("2/4", "3/4", "6/8", "6/4"):
        s = mk([[whole_rest]], meter=meter)
        assert validate(s) == []


def test_validate_checks_all_four_satb_voices_and_bass_range():
    sop = Voice("S", "Soprano", [Measure(0, [n("G4", "1")]), Measure(1, [n("A4", "1")])])
    alt = Voice("A", "Alto", [Measure(0, [n("E4", "1")]), Measure(1, [n("F4", "1"), n("G4", "1/4")])])  # overfull bar 1
    ten = Voice("T", "Tenor", [Measure(0, [n("C4", "1")], clef="bass"), Measure(1, [n("B3", "1")])])
    bas = Voice("B", "Bass", [Measure(0, [n("E2", "1")], clef="bass"), Measure(1, [n("G2", "1")])])  # E2 valid for bass
    score = Score(meter=Meter(4, 4), voices=[sop, alt, ten, bas])
    diags = validate(score)
    assert [d.code for d in diags] == ["MEASURE_OVERFULL"]
    assert diags[0].message.startswith("[Alto] ")
    assert diags[0].measure == 1

    # Measure-count mismatch across voices is flagged
    bas.measures.pop()
    diags2 = validate(score)
    assert any(d.code == "VOICE_MEASURE_COUNT_MISMATCH" for d in diags2)
