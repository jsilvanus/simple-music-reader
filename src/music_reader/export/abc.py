"""ABC exporter. Works purely from the Music IR; knows nothing about recognition."""
from __future__ import annotations

from fractions import Fraction
from math import gcd

from ..ir import Event, KeySignature, Pitch, Score

_ACC = {1: "^", -1: "_", 0: "="}


def _unit_length(score: Score) -> Fraction:
    durs = {_written(e) for v in score.voices for e in v.events()}
    if not durs:
        return Fraction(1, 4)
    # 1/8 if any duration is shorter than a quarter, else 1/4
    return Fraction(1, 8) if min(durs) < Fraction(1, 4) else Fraction(1, 4)


def _written(e: Event) -> Fraction:
    """The length as printed: a triplet eighth sounds 1/12 but is written as an eighth."""
    return e.duration * e.tuplet[0] / e.tuplet[1] if e.tuplet else e.duration


def _pitch_token(p: Pitch) -> str:
    if p.octave >= 5:
        return p.step.lower() + "'" * (p.octave - 5)
    return p.step + "," * (4 - p.octave)


def _length_token(dur: Fraction, unit: Fraction) -> str:
    r = dur / unit
    n, d = r.numerator, r.denominator
    if d == 1:
        return "" if n == 1 else str(n)
    if n == 1:
        return "/" if d == 2 else f"/{d}"
    return f"{n}/{d}"


def _format_voice_body(voice, init_key: KeySignature, unit: Fraction) -> list[str]:
    key = init_key
    bars: list[tuple[bool, int | None, str, bool, list[tuple[list[str], bool]]]] = []
    prev_volta: int | None = None
    for m in voice.measures:
        # accidental state is per bar: (step, octave) -> alter in force
        state: dict[tuple[str, int], int] = {}
        toks: list[str] = []
        note_lyrics: list[tuple[list[str], bool]] = []
        run = 0  # events of the tuplet that is open
        if m.key_fifths is not None and m.key_fifths != key.fifths:
            key = KeySignature(m.key_fifths)
            toks.append(f"[K:{key.tonic}]")
        if m.segno:
            toks.append("!segno!")
        for e in m.events:
            if e.tuplet and run == 0:
                toks.append(f"({e.tuplet[0]}")
                run = e.tuplet[0]
            if run:
                run -= 1
            toks.append(_event_token(e, key, state, unit))
            if e.kind == "note":
                note_lyrics.append((e.lyrics, e.tie_stop))
        if m.fine:
            toks.append("!fine!")
        if m.da_capo:
            toks.append("!D.C.!")
        if m.dal_segno:
            toks.append("!D.S.!")
        volta_start = m.volta if (m.volta is not None and m.volta != prev_volta) else None
        prev_volta = m.volta
        bars.append((m.repeat_start, volta_start, " ".join(toks), m.repeat_end, note_lyrics))
    body: list[str] = []
    for i in range(0, len(bars), 4):
        chunk_bars = bars[i : i + 4]
        parts = []
        chunk_lyrics: list[tuple[list[str], bool]] = []
        for j, (rep_s, volta_start, txt, rep_e, n_ly) in enumerate(chunk_bars):
            is_last = i + j == len(bars) - 1
            end_bar = ":|" if rep_e else ("|]" if is_last else "|")
            prefix = ""
            if rep_s:
                prefix += "|: "
            if volta_start is not None:
                prefix += f"[{volta_start} "
            parts.append(f"{prefix}{txt} {end_bar}")
            chunk_lyrics.extend(n_ly)
        body.append(" ".join(parts))
        max_v = max((len(ly) for ly, _ in chunk_lyrics), default=0)
        for v_idx in range(max_v):
            w_toks: list[str] = []
            has_any = False
            for ly, tie_stop in chunk_lyrics:
                if v_idx < len(ly) and ly[v_idx]:
                    tok = ly[v_idx].replace(" ", "~")
                    w_toks.append(tok)
                    if tok not in ("*", "_"):
                        has_any = True
                elif tie_stop:
                    w_toks.append("_")
                else:
                    w_toks.append("*")
            if has_any:
                body.append("w: " + " ".join(w_toks))
    return body


def export_abc(score: Score, title: str | None = None) -> str:
    voice = score.melody
    meter = score.meter
    lines = ["X:1", f"T:{title or score.metadata.get('title') or 'Untitled'}"]
    if meter is not None:
        lines.append(f"M:{meter.numerator}/{meter.denominator}")
    unit = _unit_length(score)
    lines.append(f"L:{unit.numerator}/{unit.denominator}")
    lines.append(f"K:{score.key.tonic}{'m' if score.key.mode == 'minor' else ''}")
    header_comments = [f"% {d}" for d in score.diagnostics if d.severity != "info"]
    if score.selection:
        header_comments.insert(0, f"% melody source: {score.selection.get('description', '')}")
    out = header_comments + lines[:]
    if voice is None:
        return "\n".join(out) + "\n"

    if len(score.voices) <= 1:
        out.extend(_format_voice_body(voice, score.key, unit))
        return "\n".join(out) + "\n"

    for v in score.voices:
        clef = next((m.clef for m in v.measures if m.clef), None) or "treble"
        abc_clef = "bass" if clef == "bass" else "treble"
        name_attr = f' name="{v.label}"' if v.label else ""
        out.append(f"V:{v.id}{name_attr} clef={abc_clef}")
        out.extend(_format_voice_body(v, score.key, unit))
    return "\n".join(out) + "\n"


def _event_token(e: Event, key, state, unit: Fraction) -> str:
    length = _length_token(_written(e), unit)
    ferm = "!fermata!" if e.fermata else ""
    if e.kind == "rest":
        return f"{ferm}z{length}"
    graces = ""
    if e.graces:
        gt = []
        for g in e.graces:  # an accidental on a grace note is written, but does not stay in force
            inf = state.get((g.step, g.octave), key.alter_for(g.step))
            gt.append(f"{_ACC[g.alter] if g.alter != inf else ''}{_pitch_token(g)}")
        graces = "{" + "".join(gt) + "}"
    p = e.pitch
    in_force = state.get((p.step, p.octave), key.alter_for(p.step))
    acc = ""
    if p.alter != in_force:
        acc = _ACC[p.alter]
    state[(p.step, p.octave)] = p.alter
    chord_tok = f'"{e.chord}"' if e.chord else ""
    slur_o = "(" if e.slur_start else ""
    slur_c = ")" if e.slur_stop else ""
    return f"{chord_tok}{slur_o}{ferm}{graces}{acc}{_pitch_token(p)}{length}{'-' if e.tie_start else ''}{slur_c}"
