"""Turn recognised staff items into the Music IR (Score): pitches, measures, key, meter, ties."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Optional

from .cv.symbols import BASE_BASS, BASE_TREBLE, Item, StaffResult
from .ir import Diagnostic, Event, KeySignature, Measure, Meter, Pitch, Score, Source, Voice

_ALTER = {"#": 1, "b": -1, "n": 0}


def infer_meter(measures: list[Measure]) -> Optional[Meter]:
    full = [m.duration for m in measures if m.events]
    if len(full) >= 3:
        full = full[1:-1]  # first and last bars may be pick-up / ending
    if not full:
        return None
    s, count = Counter(full).most_common(1)[0]
    if len(full) >= 2 and (count < 2 and count < 0.5 * len(full) or len(set(full)) == len(full)):
        return None  # no consensus (e.g. barless chant phrases of varying lengths)
    # Standard inferred meters are between 2/4 and 6/4 / 12/8 (0.5 to 1.5); longer bars are barless chants
    if not (Fraction(1, 2) <= s <= Fraction(3, 2)):
        return None
    if s.denominator in (1, 2, 4):
        return Meter(int(s * 4), 4, inferred=True)
    if s.denominator == 8:
        return Meter(s.numerator, 8, inferred=True)
    return None


def build_voice(selected: list[tuple[StaffResult, int, int]], key: KeySignature, diagnostics: list[Diagnostic]) -> Voice:
    """``selected``: (staff result, page number, system index) in reading order."""
    voice = Voice("1", "melody")
    measure = Measure(0)
    state: dict[tuple[str, int], int] = {}
    prev_tied: Optional[Event] = None

    def close():
        nonlocal measure, state
        if measure.events:
            voice.measures.append(measure)
            measure = Measure(len(voice.measures))
        state = {}

    for res, page, system in selected:
        base = BASE_BASS if res.clef == "bass" else BASE_TREBLE
        for it in res.items:
            src = Source(page, it.bbox, system, res.staff.index, it.comp)
            if it.kind == "bar":
                if it.bar_kind in (":|", ":|:"):
                    measure.repeat_end = True
                if it.da_capo:
                    measure.da_capo = True
                if it.dal_segno:
                    measure.dal_segno = True
                if it.fine:
                    measure.fine = True
                close()
                if it.bar_kind in ("|:", ":|:"):
                    measure.repeat_start = True
                if it.volta is not None:
                    measure.volta = it.volta
                if it.segno:
                    measure.segno = True
                continue
            if it.volta is not None and measure.volta is None:
                measure.volta = it.volta
            if it.segno:
                measure.segno = True
            if it.da_capo:
                measure.da_capo = True
            if it.dal_segno:
                measure.dal_segno = True
            if it.fine:
                measure.fine = True
            onset = measure.duration
            if it.kind == "rest":
                ev = Event("rest", it.duration, onset=onset, measure=measure.index, confidence=it.conf,
                           source=src, tuplet=it.tuplet, fermata=it.fermata)
            else:
                d = base + it.pos
                step = "CDEFGAB"[d % 7]
                octave = d // 7
                if it.accidental:
                    alter = _ALTER[it.accidental]
                else:
                    alter = state.get((step, octave), key.alter_for(step))
                state[(step, octave)] = alter
                ev = Event("note", it.duration, Pitch(step, octave, alter), onset, measure.index,
                           accidental=it.accidental, dots=it.dots, tie_start=it.tie_start,
                           confidence=it.conf, source=src, tuplet=it.tuplet, fermata=it.fermata,
                           lyrics=list(it.lyrics))
                for g in it.graces:  # sounding pitch under the key and the bar so far; a grace note changes neither
                    gd = base + g.pos
                    gstep = "CDEFGAB"[gd % 7]
                    ev.graces.append(Pitch(gstep, gd // 7, state.get((gstep, gd // 7), key.alter_for(gstep))))
                if prev_tied is not None:
                    if prev_tied.pitch == ev.pitch:
                        ev.tie_stop = True
                    else:
                        diagnostics.append(Diagnostic("TIE_MISMATCH", "warning", "tied notes have different pitches", src, measure.index))
                    prev_tied = None
                if ev.tie_start:
                    prev_tied = ev
            if it.kind == "rest":
                prev_tied = None
            measure.events.append(ev)
            if measure.source is None:
                measure.source = src
    close()
    return voice
