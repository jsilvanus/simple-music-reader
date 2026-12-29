"""Musical-structure validation. Flags problems; never silently repairs them."""
from __future__ import annotations

from fractions import Fraction

from .ir import Diagnostic, Score

LOW_CONFIDENCE = 0.6
MAX_JUMP_SEMITONES = 12
LOW_MIDI, HIGH_MIDI = 43, 88  # G2 .. E6 (treble / general melody)
LOW_MIDI_BASS, HIGH_MIDI_BASS = 36, 76  # C2 .. E5 (bass / tenor clef)


def _voice_range(voice) -> tuple[int, int]:
    first_clef = next((m.clef for m in voice.measures if m.clef is not None), None)
    if first_clef == "bass" or voice.label in ("Tenor", "Bass"):
        return LOW_MIDI_BASS, HIGH_MIDI_BASS
    return LOW_MIDI, HIGH_MIDI


def _validate_voice(score: Score, voice, multi: bool, emit_global_meter_diag: bool) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    prefix = f"[{voice.label}] " if multi else ""
    if not voice.measures:
        out.append(Diagnostic("NO_MUSIC", "error", f"{prefix}no measures were recognised"))
        return out
    if score.meter is None:
        if emit_global_meter_diag and score.notation != "chant":
            out.append(Diagnostic("NO_METER", "warning", "no time signature known; durations are not checked"))
    else:
        non_empty = [m for m in voice.measures if m.events]
        init_allowed = [score.meter.measure_duration] + [am.measure_duration for am in score.alt_meters]
        init_max = max(init_allowed)
        init_min = min(init_allowed)
        non_pickup = [m for m in non_empty if not (m.index == 0 and m.duration < init_min)]
        total_events = sum(len(m.events) for m in non_empty)
        unbarred = (
            len(non_empty) <= 5
            and total_events >= 12
            and bool(non_pickup)
            and all(m.meter is None for m in non_empty)
            and all(m.duration not in init_allowed for m in non_empty)
            and all(m.duration >= 3 * init_max for m in non_pickup)
        )
        if unbarred:
            out.append(Diagnostic("UNBARRED_SCORE", "info",
                                  f"{prefix}score has no regular measure barlines ({len(non_empty)} long section(s)); measure lengths are not checked against {score.meter}"))
        else:
            active_meter = score.meter
            use_alts = bool(score.alt_meters)
            last = len(voice.measures) - 1
            for m in voice.measures:
                if m.meter is not None:
                    active_meter = m.meter
                    use_alts = False
                md = active_meter.measure_duration
                allowed = [md] + ([am.measure_duration for am in score.alt_meters] if use_alts else [])
                max_md = max(allowed)
                d = m.duration
                if not m.events:
                    out.append(Diagnostic("EMPTY_MEASURE", "warning", f"{prefix}measure has no events", m.source, m.index))
                elif d in allowed or (len(m.events) == 1 and m.events[0].kind == "rest" and m.events[0].duration == Fraction(1)):
                    pass
                elif d > max_md:
                    out.append(Diagnostic("MEASURE_OVERFULL", "error", f"{prefix}measure holds {d} but meter {active_meter} allows {max_md}", m.source, m.index))
                else:
                    pickup_ok = m.index == 0 and last > 0 and any(voice.measures[last].duration + d == a for a in allowed)
                    final_ok = m.index == last and any(_pickup_partner(voice, a) for a in allowed)
                    if not (pickup_ok or final_ok):
                        out.append(Diagnostic("MEASURE_INCOMPLETE", "warning", f"{prefix}measure holds {d} but meter {active_meter} expects {md}", m.source, m.index))
    low_midi, high_midi = _voice_range(voice)
    prev = None
    for e in voice.events():
        if e.confidence < LOW_CONFIDENCE:
            out.append(Diagnostic("LOW_CONFIDENCE", "warning", f"{prefix}low confidence ({e.confidence:.2f}) for {e.kind}", e.source, e.measure))
        if e.kind != "note":
            continue
        if not low_midi <= e.pitch.midi <= high_midi:
            out.append(Diagnostic("UNUSUAL_PITCH", "warning", f"{prefix}{e.pitch} is outside the usual melody range", e.source, e.measure))
        if prev is not None and abs(e.pitch.midi - prev.midi) > MAX_JUMP_SEMITONES:
            out.append(Diagnostic("SUSPICIOUS_JUMP", "warning", f"{prefix}jump of {abs(e.pitch.midi - prev.midi)} semitones ({prev} to {e.pitch})", e.source, e.measure))
        prev = e.pitch
    return out


def validate(score: Score) -> list[Diagnostic]:
    if not score.voices or not any(v.measures for v in score.voices):
        return [Diagnostic("NO_MUSIC", "error", "no measures were recognised")]
    multi = len(score.voices) > 1
    out: list[Diagnostic] = []
    for idx, voice in enumerate(score.voices):
        out.extend(_validate_voice(score, voice, multi=multi, emit_global_meter_diag=(idx == 0)))
    if multi:
        counts = {v.label: len(v.measures) for v in score.voices}
        if len(set(counts.values())) > 1:
            detail = ", ".join(f"{k}={n}" for k, n in counts.items())
            out.append(Diagnostic("VOICE_MEASURE_COUNT_MISMATCH", "warning",
                                  f"voices have different measure counts ({detail})"))
    return out


def _pickup_partner(voice, md: Fraction) -> bool:
    first = voice.measures[0]
    return len(voice.measures) > 1 and first.duration < md and first.duration + voice.measures[-1].duration == md
