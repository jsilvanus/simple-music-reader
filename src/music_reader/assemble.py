"""Turn recognised staff items into the Music IR (Score): pitches, measures, key, meter, ties."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Optional

from .cv.symbols import BASE_BASS, BASE_TREBLE, Item, StaffResult
from .ir import (
    _MAJOR_TONICS,
    _MINOR_TONICS,
    STEPS,
    Diagnostic,
    Event,
    KeySignature,
    Measure,
    Meter,
    Pitch,
    Score,
    Source,
    Voice,
)

_ALTER = {"#": 1, "b": -1, "n": 0}

CLEF_BASE: dict[str, int] = {
    "treble": BASE_TREBLE,
    "treble_8": BASE_TREBLE - 7,
    "bass": BASE_BASS,
    "c1": 28,  # C4 on line 1 (pos 0)
    "c2": 26,  # C4 on line 2 (pos 2)
    "c3": 24,  # C4 on line 3 (pos 4)
    "c4": 22,  # C4 on line 4 (pos 6)
    "f1": 24,  # F3 on line 1 (pos 0)
    "f2": 22,  # F3 on line 2 (pos 2)
    "f3": 20,  # F3 on line 3 (pos 4)
    "f4": 18,  # F3 on line 4 (pos 6)
}


def infer_meter(measures: list[Measure]) -> Optional[Meter]:
    full = [m.duration for m in measures if m.events]
    if len(full) >= 3:
        full = full[1:-1]  # first and last bars may be pick-up / ending
    if not full:
        return None
    s, count = Counter(full).most_common(1)[0]
    if len(full) >= 2 and (count < 2 and count < 0.5 * len(full) or len(set(full)) == len(full)):
        return None  # no consensus (e.g. barless chant phrases of varying lengths)
    if len(full) >= 4 and count < 0.45 * len(full):
        return None  # mixed-meter / free-meter piece with no dominant bar length
    # Standard inferred meters are between 3/8 and 6/4 / 12/8 (3/8 to 3/2); longer bars are barless chants
    if not (Fraction(3, 8) <= s <= Fraction(3, 2)):
        return None
    if s.denominator in (1, 2, 4):
        return Meter(int(s * 4), 4, inferred=True)
    if s.denominator == 8:
        return Meter(s.numerator, 8, inferred=True)
    return None


def _parse_tonic(name: str) -> tuple[str, int]:
    step = name[0]
    alter = 1 if "#" in name else (-1 if "b" in name else 0)
    return step, alter


def infer_key_mode(fifths: int, voice: Voice) -> str:
    """Infer 'minor' when musical evidence strongly indicates the relative minor, else 'major'."""
    notes = [e for e in voice.events() if e.kind == "note" and e.pitch is not None]
    if len(notes) < 3:
        return "major"
    ks = KeySignature(fifths, "major")
    maj_tonic = _parse_tonic(_MAJOR_TONICS[fifths])
    min_tonic = _parse_tonic(_MINOR_TONICS[fifths])
    lt_step = STEPS[(STEPS.index(min_tonic[0]) - 1) % 7]
    lt_tone = (lt_step, ks.alter_for(lt_step) + 1)

    score = 0
    last = (notes[-1].pitch.step, notes[-1].pitch.alter)
    if last == min_tonic:
        score += 3
    elif last == maj_tonic:
        score -= 3

    first = (notes[0].pitch.step, notes[0].pitch.alter)
    if first == min_tonic:
        score += 1
    elif first == maj_tonic:
        score -= 1

    lt_count = sum(1 for e in notes if (e.pitch.step, e.pitch.alter) == lt_tone)
    if lt_count >= 2:
        score += 4
    elif lt_count == 1:
        score += 3

    return "minor" if score >= 3 else "major"


def build_voice(
    selected: list[tuple[StaffResult, int, int]],
    key: KeySignature,
    diagnostics: list[Diagnostic],
    allow_key_changes: bool = True,
    allow_meter_changes: bool = True,
) -> Voice:
    """``selected``: (staff result, page number, system index) in reading order."""
    voice = Voice("1", "melody")
    measure = Measure(0)
    state: dict[tuple[str, int], int] = {}
    prev_tied: Optional[Event] = None
    active_key = key
    active_clef: Optional[str] = None
    active_meter: Optional[str] = None

    def close():
        nonlocal measure, state
        if measure.events:
            voice.measures.append(measure)
            measure = Measure(len(voice.measures))
        state = {}

    for res, page, system in selected:
        if active_clef is None:
            active_clef = res.clef
            if active_clef != "treble":
                measure.clef = active_clef
        elif res.clef != active_clef:
            active_clef = res.clef
            measure.clef = active_clef
        if allow_key_changes and res.key_fifths is not None and res.key_fifths != active_key.fifths:
            active_key = KeySignature(res.key_fifths, active_key.mode)
            measure.key_fifths = res.key_fifths
        if allow_meter_changes and res.time_signature is not None:
            if active_meter is None:
                active_meter = res.time_signature
            elif res.time_signature != active_meter:
                active_meter = res.time_signature
                measure.meter = Meter.parse(res.time_signature)
        for it in res.items:
            src = Source(page, it.bbox, system, res.staff.index, it.comp)
            if it.kind == "key_change":
                if allow_key_changes and it.key_fifths is not None and it.key_fifths != active_key.fifths:
                    active_key = KeySignature(it.key_fifths, active_key.mode)
                    measure.key_fifths = it.key_fifths
                continue
            if it.kind == "clef_change":
                if it.clef is not None and it.clef != active_clef:
                    active_clef = it.clef
                    measure.clef = it.clef
                continue
            if it.kind == "time_change":
                if allow_meter_changes and it.meter is not None:
                    active_meter = it.meter
                    measure.meter = Meter.parse(it.meter)
                continue
            base = CLEF_BASE.get(active_clef, BASE_TREBLE)
            if it.kind == "bar":
                if it.bar_kind == "minima":
                    continue
                if it.bar_kind == "minor":
                    state = {}
                    continue
                if it.bar_kind in ("major", "finalis"):
                    measure.divisio = it.bar_kind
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
                    alter = state.get((step, octave), active_key.alter_for(step))
                state[(step, octave)] = alter
                ev = Event("note", it.duration, Pitch(step, octave, alter), onset, measure.index,
                           accidental=it.accidental, dots=it.dots, tie_start=it.tie_start,
                           slur_start=it.slur_start, slur_stop=it.slur_stop,
                           confidence=it.conf, source=src, tuplet=it.tuplet, fermata=it.fermata,
                           lyrics=list(it.lyrics), chord=it.chord)
                for g in it.graces:  # sounding pitch under the key and the bar so far; a grace note changes neither
                    gd = base + g.pos
                    gstep = "CDEFGAB"[gd % 7]
                    ev.graces.append(Pitch(gstep, gd // 7, state.get((gstep, gd // 7), active_key.alter_for(gstep))))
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
