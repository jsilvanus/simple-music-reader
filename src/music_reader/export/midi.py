"""Pure-Python Standard MIDI File (Format 1) exporter and millisecond timemap generator.

Zero external dependencies: writes multi-track MIDI with one dedicated MIDI channel per
SATB voice (skipping GM percussion channel 10), merges tied notes smoothly, supports
voice solo/mute subsets, and emits a millisecond timemap keyed by deterministic MusicXML
note IDs (``v{vi}-m{mi}-e{ei}``) for live score highlighting and tap-to-seek playback.
"""
from __future__ import annotations

import struct
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from ..chords import chord_midi_pitches, score_uses_finnish_h
from ..ir import Event, Measure, Score, Voice

PPQN = 480  # ticks per quarter note


def _vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _midi_channel_zero_based(voice_idx: int) -> int:
    """0-based MIDI channel (0..15), skipping GM percussion channel 9 (1-based ch 10)."""
    ch = voice_idx % 15
    return ch + 1 if ch >= 9 else ch


def _meta_event(meta_type: int, payload: bytes) -> bytes:
    return bytes([0xFF, meta_type]) + _vlq(len(payload)) + payload


def _wrap_track(events: list[tuple[int, int, bytes]]) -> bytes:
    """Sort ``(tick, order, raw_bytes)`` and pack into an ``MTrk`` chunk."""
    events.sort(key=lambda x: (x[0], x[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _order, raw in events:
        body.extend(_vlq(tick - prev_tick))
        body.extend(raw)
        prev_tick = tick
    body.extend(_vlq(0))
    body.extend(_meta_event(0x2F, b""))  # End of Track
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def playback_measure_order(measures: Sequence[Measure], *, expand_repeats: bool = True) -> list[int]:
    """Return the sequence of 0-based measure indices in playback order.

    Handles ``repeat_start`` (``||:``), ``repeat_end`` (``:||``), and 1st/2nd endings
    (``volta``) cleanly with an upper-bound step guard against malformed repeat signs.
    """
    n = len(measures)
    if n == 0:
        return []
    if not expand_repeats:
        return list(range(n))

    order: list[int] = []
    repeat_anchor = 0
    repeated_ends: set[int] = set()
    # Map repeat_end index -> pass count (0 = first pass, 1 = second pass)
    active_pass = 0
    i = 0
    max_steps = n * 6 + 16
    steps = 0

    while 0 <= i < n and steps < max_steps:
        steps += 1
        m = measures[i]
        if m.repeat_start:
            repeat_anchor = i
            active_pass = 0
        # On the second pass through a repeated section, skip volta 1 endings
        if active_pass >= 1 and m.volta == 1:
            i += 1
            continue
        order.append(i)
        if m.repeat_end and i not in repeated_ends:
            repeated_ends.add(i)
            active_pass = 1
            i = repeat_anchor
            continue
        if m.volta is not None and m.volta >= 2:
            active_pass = 0
        i += 1
    return order


def _iter_voice_events_with_ids(
    voice: Voice,
    voice_idx: int,
    *,
    expand_repeats: bool = True,
) -> list[tuple[str, Event]]:
    out: list[tuple[str, Event]] = []
    for mi in playback_measure_order(voice.measures, expand_repeats=expand_repeats):
        measure = voice.measures[mi]
        for ei, ev in enumerate(measure.events):
            out.append((f"v{voice_idx}-m{mi}-e{ei}", ev))
    return out


def export_midi_timemap(
    score: Score,
    *,
    tempo_bpm: float = 100.0,
    voices: Sequence[int] | None = None,
    expand_repeats: bool = True,
) -> list[dict[str, Any]]:
    """Compute exact millisecond playback timestamps per deterministic note ID.

    Parameters
    ----------
    score:
        Recognized ``Score`` IR.
    tempo_bpm:
        Quarter-note tempo in beats per minute (default ``100.0``).
    voices:
        Optional subset of 0-based voice indices to include (``None`` = all voices).
    expand_repeats:
        When True (default), honor ``repeat_start``/``repeat_end``/``volta`` signs.
    """
    if tempo_bpm <= 0:
        raise ValueError("tempo_bpm must be positive")
    ms_per_whole = (4.0 * 60_000.0) / float(tempo_bpm)
    selected = set(voices) if voices is not None else None
    entries: list[dict[str, Any]] = []

    for vi, voice in enumerate(score.voices):
        if selected is not None and vi not in selected:
            continue
        ch = _midi_channel_zero_based(vi)
        cur = Fraction(0)
        for eid, ev in _iter_voice_events_with_ids(voice, vi, expand_repeats=expand_repeats):
            start_ms = float(cur) * ms_per_whole
            end_ms = float(cur + ev.duration) * ms_per_whole
            entries.append(
                {
                    "id": eid,
                    "voice": vi,
                    "channel": ch,
                    "kind": ev.kind,
                    "midi": ev.pitch.midi if ev.pitch is not None else None,
                    "start_ms": round(start_ms, 2),
                    "end_ms": round(end_ms, 2),
                    "tie_start": ev.tie_start,
                    "tie_stop": ev.tie_stop,
                }
            )
            cur += ev.duration
    entries.sort(key=lambda x: (x["start_ms"], x["voice"]))
    return entries


def export_midi_bytes(
    score: Score,
    *,
    tempo_bpm: float = 100.0,
    program: int = 52,
    velocity: int = 84,
    voices: Sequence[int] | None = None,
    include_chords: bool = True,
    chord_program: int = 0,
    chord_velocity: int = 54,
    expand_repeats: bool = True,
    title: str | None = None,
) -> bytes:
    """Export ``score`` to Standard MIDI File (Format 1) bytes with one channel per voice.

    Parameters
    ----------
    score:
        Recognized ``Score`` IR.
    tempo_bpm:
        Quarter-note tempo in BPM (default ``100.0``).
    program:
        0-based General MIDI program number (default ``52`` = Choir Aahs; ``0`` = Piano).
    velocity:
        Note-on velocity 1..127 (default ``84``).
    voices:
        Optional subset of 0-based voice indices to include (``None`` = all voices).
    title:
        Optional track name for the conductor track.
    """
    if tempo_bpm <= 0:
        raise ValueError("tempo_bpm must be positive")
    prog = max(0, min(127, int(program)))
    vel = max(1, min(127, int(velocity)))
    us_per_quarter = max(1, int(round(60_000_000.0 / float(tempo_bpm))))

    # Track 0: tempo, time signature, key signature, title
    conductor: list[tuple[int, int, bytes]] = []
    track_title = (title or score.metadata.get("title") or "Untitled").encode("utf-8", errors="ignore")
    conductor.append((0, 0, _meta_event(0x03, track_title)))
    conductor.append((0, 1, _meta_event(0x51, us_per_quarter.to_bytes(3, "big"))))
    if score.meter is not None:
        denom_pow = 0
        d = score.meter.denominator
        while d > 1 and d % 2 == 0:
            d //= 2
            denom_pow += 1
        ts_payload = bytes([score.meter.numerator & 0xFF, denom_pow & 0xFF, 24, 8])
        conductor.append((0, 2, _meta_event(0x58, ts_payload)))
    sf = score.key.fifths & 0xFF
    mi = 1 if score.key.mode == "minor" else 0
    conductor.append((0, 3, _meta_event(0x59, bytes([sf, mi]))))

    tracks: list[bytes] = [_wrap_track(conductor)]
    selected = set(voices) if voices is not None else None

    for vi, voice in enumerate(score.voices):
        if selected is not None and vi not in selected:
            continue
        ch = _midi_channel_zero_based(vi)
        vname = (voice.label or f"Voice {vi + 1}").encode("utf-8", errors="ignore")
        trk_evs: list[tuple[int, int, bytes]] = [
            (0, 0, _meta_event(0x03, vname)),
            (0, 1, bytes([0xC0 | ch, prog])),
        ]

        cur_whole = Fraction(0)
        # Hold open note across tie chains: (pitch_midi, start_tick)
        held_midi: int | None = None
        for _eid, ev in _iter_voice_events_with_ids(voice, vi, expand_repeats=expand_repeats):
            t0 = int(round(float(cur_whole * 4 * PPQN)))
            t1 = int(round(float((cur_whole + ev.duration) * 4 * PPQN)))
            cur_whole += ev.duration

            if ev.kind == "rest" or ev.pitch is None:
                if held_midi is not None:
                    trk_evs.append((t0, 2, bytes([0x80 | ch, held_midi, 0])))
                    held_midi = None
                continue

            pmidi = max(0, min(127, ev.pitch.midi))
            if ev.tie_stop and held_midi == pmidi:
                # Continuing a tied note; close only if not also tie_start
                if not ev.tie_start:
                    trk_evs.append((t1, 2, bytes([0x80 | ch, pmidi, 0])))
                    held_midi = None
                continue

            if held_midi is not None:
                trk_evs.append((t0, 2, bytes([0x80 | ch, held_midi, 0])))
                held_midi = None

            trk_evs.append((t0, 3, bytes([0x90 | ch, pmidi, vel])))
            if ev.tie_start:
                held_midi = pmidi
            else:
                # Slight 1-tick gap if consecutive identical pitch would collide at same tick
                trk_evs.append((max(t0 + 1, t1), 2, bytes([0x80 | ch, pmidi, 0])))

        if held_midi is not None:
            t_end = int(round(float(cur_whole * 4 * PPQN)))
            trk_evs.append((t_end, 2, bytes([0x80 | ch, held_midi, 0])))

        tracks.append(_wrap_track(trk_evs))

    # Optional dedicated Chords accompaniment track on its own MIDI channel so the player
    # can toggle chord accompaniment on/off live without re-rendering MIDI.
    if include_chords and score.voices:
        chord_events: list[tuple[Fraction, str]] = []
        total_dur = Fraction(0)
        v0 = score.voices[0]
        cur_w = Fraction(0)
        for _eid, ev in _iter_voice_events_with_ids(v0, 0, expand_repeats=expand_repeats):
            if ev.chord:
                chord_events.append((cur_w, ev.chord))
            cur_w += ev.duration
        total_dur = cur_w
        if chord_events:
            finnish_h = score_uses_finnish_h([c for _, c in chord_events])
            chord_ch = _midi_channel_zero_based(len(score.voices))
            c_prog = max(0, min(127, int(chord_program)))
            c_vel = max(1, min(127, int(chord_velocity)))
            chord_trk: list[tuple[int, int, bytes]] = [
                (0, 0, _meta_event(0x03, b"Chords")),
                (0, 1, bytes([0xC0 | chord_ch, c_prog])),
            ]
            for idx_c, (start_w, ch_str) in enumerate(chord_events):
                end_w = chord_events[idx_c + 1][0] if idx_c + 1 < len(chord_events) else total_dur
                if end_w <= start_w:
                    continue
                t0 = int(round(float(start_w * 4 * PPQN)))
                t1 = max(t0 + 1, int(round(float(end_w * 4 * PPQN))) - 4)
                for pm in chord_midi_pitches(ch_str, finnish_h=finnish_h):
                    chord_trk.append((t0, 3, bytes([0x90 | chord_ch, pm, c_vel])))
                    chord_trk.append((t1, 2, bytes([0x80 | chord_ch, pm, 0])))
            tracks.append(_wrap_track(chord_trk))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQN)
    return header + b"".join(tracks)
