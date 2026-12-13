from fractions import Fraction

import pytest

from music_reader.ir import Event, KeySignature, Measure, Meter, Pitch


def test_pitch_names_and_midi():
    assert Pitch("C", 4).midi == 60
    assert Pitch("F", 4, 1).name == "F#4"
    assert Pitch("E", 4, -1).name == "Eb4"
    assert Pitch.parse("Bb3") == Pitch("B", 3, -1)
    assert Pitch.parse("F#5").midi == 78


def test_pitch_from_diatonic_roundtrip():
    for n in range(20, 50):
        assert Pitch.from_diatonic(n).diatonic == n


def test_treble_clef_bottom_line_is_e4():
    assert Pitch.from_diatonic(4 * 7 + 2).name == "E4"


def test_exact_durations():
    m = Measure(0, [Event("rest", Fraction(1, 3)), Event("rest", Fraction(1, 6))])
    assert m.duration == Fraction(1, 2)  # no float drift


def test_event_validation():
    with pytest.raises(ValueError):
        Event("note", Fraction(1, 4))  # note without pitch
    with pytest.raises(ValueError):
        Event("rest", Fraction(0))


@pytest.mark.parametrize("fifths,sharp_steps", [(0, ""), (1, "F"), (2, "FC"), (3, "FCG")])
def test_key_signature_sharps(fifths, sharp_steps):
    k = KeySignature(fifths)
    assert {s for s in "CDEFGAB" if k.alter_for(s) == 1} == set(sharp_steps)


def test_key_signature_flats_and_names():
    k = KeySignature(-2)
    assert k.tonic == "Bb" and k.alter_for("B") == -1 and k.alter_for("E") == -1 and k.alter_for("A") == 0
    assert KeySignature.parse("Em").fifths == 1
    assert KeySignature.parse("F#").fifths == 6


def test_meter():
    assert Meter.parse("6/8").measure_duration == Fraction(3, 4)


def test_voice_expanded_events_and_export():
    from music_reader.export import export
    from music_reader.ir import Event, KeySignature, Measure, Pitch, Score, Voice

    n = lambda s, o=4: Event("note", Fraction(1, 4), Pitch(s, o))
    m0 = Measure(0, [n("C")], repeat_start=False, repeat_end=False)
    m1 = Measure(1, [n("D")], repeat_start=True, repeat_end=True)
    m2 = Measure(2, [n("E")])
    v = Voice("1", "melody", [m0, m1, m2])
    assert [e.pitch.step for e in v.events()] == ["C", "D", "E"]
    assert [e.pitch.step for e in v.expanded_events()] == ["C", "D", "D", "E"]

    score = Score(voices=[v], key=KeySignature(0), meter=Meter(4, 4))
    abc = export(score, "abc")
    assert "|: D :|" in abc
    xml = export(score, "musicxml")
    assert '<repeat direction="forward"' in xml
    assert '<repeat direction="backward"' in xml
