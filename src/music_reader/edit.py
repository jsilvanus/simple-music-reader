"""Pure-Python Music IR editing and event-lookup helpers for interactive hand-tweaking.

Every note/rest in ``export_musicxml()`` receives a deterministic XML ``id`` of the form
``"v{voice_idx}-m{measure_idx}-e{event_idx}"`` (e.g. ``"v1-m4-e2"``). Verovio preserves
these exact IDs on SVG ``<g class="note" id="...">`` elements and in its playback timemap,
so a UI can tap any note to:

1. Highlight the original source bounding box via :func:`event_map`,
2. Seek playback to that note, or
3. Hand-tweak pitch, accidental, duration, dot, or lyric in the IR and immediately
   re-export MusicXML, ABC, GABC, and MIDI in sync.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from .ir import Event, KeySignature, Measure, Pitch, Score

_EVENT_ID_RE = re.compile(r"^v(\d+)-m(\d+)-e(\d+)$")
_ALTER_SYMBOL = {-1: "b", 0: "n", 1: "#"}


def format_event_id(voice_idx: int, measure_idx: int, event_idx: int) -> str:
    """Return the deterministic MusicXML/Verovio note ID for an IR event."""
    return f"v{voice_idx}-m{measure_idx}-e{event_idx}"


def parse_event_id(event_id: str) -> tuple[int, int, int]:
    """Parse ``'v{vi}-m{mi}-e{ei}'`` into ``(voice_idx, measure_idx, event_idx)``."""
    m = _EVENT_ID_RE.match(event_id.strip())
    if not m:
        raise ValueError(f"invalid event id {event_id!r}; expected 'v<int>-m<int>-e<int>'")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def recompute_onsets(measure: Measure) -> None:
    """Recompute sequential ``onset`` and ``measure`` fields for all events in ``measure``."""
    pos = Fraction(0)
    for ev in measure.events:
        ev.onset = pos
        ev.measure = measure.index
        pos += ev.duration


def _resolve(score: Score, event_id: str) -> tuple[int, Measure, int, Event]:
    vi, mi, ei = parse_event_id(event_id)
    if not (0 <= vi < len(score.voices)):
        raise IndexError(f"voice index {vi} out of range (score has {len(score.voices)} voices)")
    voice = score.voices[vi]
    if not (0 <= mi < len(voice.measures)):
        raise IndexError(f"measure index {mi} out of range (voice {vi} has {len(voice.measures)} measures)")
    measure = voice.measures[mi]
    if not (0 <= ei < len(measure.events)):
        raise IndexError(f"event index {ei} out of range (measure {mi} has {len(measure.events)} events)")
    return vi, measure, ei, measure.events[ei]


def get_event(score: Score, event_id: str) -> Event:
    """Return the ``Event`` addressed by ``event_id``."""
    return _resolve(score, event_id)[3]


def _active_key(score: Score, voice_idx: int, measure_idx: int) -> KeySignature:
    ks = score.key
    for m in score.voices[voice_idx].measures[: measure_idx + 1]:
        if m.key_fifths is not None:
            ks = KeySignature(m.key_fifths, ks.mode)
    return ks


def event_map(score: Score) -> dict[str, dict[str, Any]]:
    """Build a JSON-serializable map ``event_id -> metadata + source bbox`` for UI sync."""
    out: dict[str, dict[str, Any]] = {}
    for vi, voice in enumerate(score.voices):
        label = voice.label or f"Voice {vi + 1}"
        for mi, measure in enumerate(voice.measures):
            for ei, ev in enumerate(measure.events):
                eid = format_event_id(vi, mi, ei)
                src = None
                if ev.source is not None:
                    src = {
                        "page": ev.source.page,
                        "bbox": list(ev.source.bbox) if ev.source.bbox is not None else None,
                        "system": ev.source.system,
                        "staff": ev.source.staff,
                    }
                out[eid] = {
                    "id": eid,
                    "voice": vi,
                    "voice_label": label,
                    "measure": mi,
                    "event": ei,
                    "kind": ev.kind,
                    "pitch": ev.pitch.name if ev.pitch is not None else None,
                    "midi": ev.pitch.midi if ev.pitch is not None else None,
                    "duration": f"{ev.duration.numerator}/{ev.duration.denominator}",
                    "dots": ev.dots,
                    "accidental": ev.accidental,
                    "confidence": ev.confidence,
                    "lyrics": list(ev.lyrics),
                    "chord": ev.chord,
                    "source": src,
                }
    return out


def nudge_pitch(
    score: Score,
    event_id: str,
    *,
    diatonic_steps: int = 0,
    semitones: int = 0,
) -> Event:
    """Shift a note's pitch by ``diatonic_steps`` (using the active key signature) or ``semitones``."""
    vi, measure, _ei, ev = _resolve(score, event_id)
    if ev.kind != "note" or ev.pitch is None:
        raise ValueError(f"event {event_id!r} is a rest, not a note")

    if diatonic_steps:
        ks = _active_key(score, vi, measure.index)
        new_d = ev.pitch.diatonic + diatonic_steps
        base = Pitch.from_diatonic(new_d, 0)
        ev.pitch = Pitch(base.step, base.octave, ks.alter_for(base.step))
        ev.accidental = None
    if semitones:
        target_midi = max(0, min(127, ev.pitch.midi + semitones))
        # Keep the same diatonic step if only shifting by +/-1 within [-1, +1] alter
        new_alter = ev.pitch.alter + semitones
        if abs(semitones) == 1 and -1 <= new_alter <= 1:
            ev.pitch = Pitch(ev.pitch.step, ev.pitch.octave, new_alter)
            ev.accidental = _ALTER_SYMBOL[new_alter]
        else:
            # Spell chromatic pitch cleanly (prefer flats in flat keys, sharps otherwise)
            ks = _active_key(score, vi, measure.index)
            pc = target_midi % 12
            octave = target_midi // 12 - 1
            sharp_spell = [
                ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
                ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
            ]
            flat_spell = [
                ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
                ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
            ]
            step, alt = (flat_spell if ks.fifths < 0 else sharp_spell)[pc]
            ev.pitch = Pitch(step, octave, alt)
            ev.accidental = _ALTER_SYMBOL[alt] if alt != ks.alter_for(step) else None
    ev.confidence = 1.0
    return ev


def set_pitch(score: Score, event_id: str, pitch: str | Pitch) -> Event:
    """Set a note's pitch explicitly (also converts a rest to a note if needed)."""
    vi, measure, _ei, ev = _resolve(score, event_id)
    p = Pitch.parse(pitch) if isinstance(pitch, str) else pitch
    ks = _active_key(score, vi, measure.index)
    ev.kind = "note"
    ev.pitch = p
    ev.accidental = _ALTER_SYMBOL.get(p.alter) if p.alter != ks.alter_for(p.step) else None
    ev.confidence = 1.0
    return ev


def set_accidental(score: Score, event_id: str, alter: int) -> Event:
    """Set a note's alteration (``-1`` flat, ``0`` natural, ``+1`` sharp)."""
    if alter not in (-1, 0, 1):
        raise ValueError(f"alter must be -1, 0, or 1, got {alter}")
    _vi, _m, _ei, ev = _resolve(score, event_id)
    if ev.kind != "note" or ev.pitch is None:
        raise ValueError(f"event {event_id!r} is a rest, not a note")
    ev.pitch = Pitch(ev.pitch.step, ev.pitch.octave, alter)
    ev.accidental = _ALTER_SYMBOL[alter]
    ev.confidence = 1.0
    return ev


def set_duration(
    score: Score,
    event_id: str,
    duration: Fraction | str,
    *,
    dots: int | None = None,
) -> Event:
    """Change an event's duration (and optional dot count), updating measure onsets."""
    _vi, measure, _ei, ev = _resolve(score, event_id)
    dur = Fraction(duration) if isinstance(duration, str) else duration
    if dur <= 0:
        raise ValueError("duration must be positive")
    ev.duration = dur
    ev.tuplet = None
    if dots is not None:
        ev.dots = dots
    else:
        ev.dots = 1 if dur.numerator == 3 else 0
    ev.confidence = 1.0
    recompute_onsets(measure)
    return ev


def toggle_dot(score: Score, event_id: str) -> Event:
    """Toggle a single augmentation dot on an event (multiplying/dividing duration by 3/2)."""
    _vi, measure, _ei, ev = _resolve(score, event_id)
    if ev.dots >= 1:
        ev.duration = ev.duration * Fraction(2, 3)
        ev.dots = 0
    else:
        ev.duration = ev.duration * Fraction(3, 2)
        ev.dots = 1
    ev.confidence = 1.0
    recompute_onsets(measure)
    return ev


def set_lyric(score: Score, event_id: str, text: str, *, verse: int = 0) -> Event:
    """Set or replace the lyric syllable at ``verse`` (0-based) for a note."""
    _vi, _m, _ei, ev = _resolve(score, event_id)
    while len(ev.lyrics) <= verse:
        ev.lyrics.append("")
    ev.lyrics[verse] = text
    return ev


def set_chord(score: Score, event_id: str, chord: str | None) -> Event:
    """Set or clear the chord symbol attached to an event."""
    _vi, _m, _ei, ev = _resolve(score, event_id)
    cleaned = chord.strip() if chord else ""
    ev.chord = cleaned or None
    return ev


def delete_event(score: Score, event_id: str) -> Event:
    """Remove an event from its measure and recompute measure onsets."""
    _vi, measure, ei, ev = _resolve(score, event_id)
    removed = measure.events.pop(ei)
    recompute_onsets(measure)
    return removed


def insert_note(
    score: Score,
    *,
    voice_idx: int,
    measure_idx: int,
    index: int | None = None,
    pitch: str | Pitch | None = "C4",
    duration: Fraction | str = Fraction(1, 4),
    dots: int = 0,
) -> tuple[str, Event]:
    """Insert a note (or rest when ``pitch is None``) into a measure and return ``(new_id, event)``."""
    if not (0 <= voice_idx < len(score.voices)):
        raise IndexError(f"voice index {voice_idx} out of range")
    voice = score.voices[voice_idx]
    if not (0 <= measure_idx < len(voice.measures)):
        raise IndexError(f"measure index {measure_idx} out of range")
    measure = voice.measures[measure_idx]
    dur = Fraction(duration) if isinstance(duration, str) else duration
    if pitch is None:
        ev = Event("rest", dur, dots=dots, voice=voice.id, measure=measure.index)
    else:
        p = Pitch.parse(pitch) if isinstance(pitch, str) else pitch
        ev = Event("note", dur, pitch=p, dots=dots, voice=voice.id, measure=measure.index)
    pos = len(measure.events) if index is None else max(0, min(len(measure.events), index))
    measure.events.insert(pos, ev)
    recompute_onsets(measure)
    return format_event_id(voice_idx, measure_idx, pos), ev
