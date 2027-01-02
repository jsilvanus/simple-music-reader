"""Lyrics tokenization, Finnish syllabification, and note-to-syllable alignment."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from .ir import Event, Score

_VOWELS = set("aeiouyäöåAEIOUYÄÖÅ")
_DIPHTHONGS = {
    "ai", "ei", "oi", "ui", "yi", "äi", "öi",
    "au", "eu", "iu", "ou", "ey", "iy", "äy", "öy",
    "ie", "uo", "yö",
}
_PUNCT_RE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.UNICODE)


def _is_vowel(ch: str) -> bool:
    return ch in _VOWELS


def _syllabify_finnish_core(word: str) -> list[str]:
    """Syllabify a plain alphabetic Finnish word (no hyphens or punctuation)."""
    n = len(word)
    if n <= 2:
        return [word] if word else []

    # Build split-before indices
    splits: list[int] = []
    i = 0
    while i < n:
        if not _is_vowel(word[i]):
            i += 1
            continue
        # word[i] is a vowel; check if followed by another vowel or consonant(s)+vowel
        if i + 1 < n and _is_vowel(word[i + 1]):
            pair = (word[i] + word[i + 1]).lower()
            if word[i].lower() == word[i + 1].lower() or pair in _DIPHTHONGS:
                # Long vowel or diphthong stays together; advance to second vowel
                i += 1
                continue
            # Vowel hiatus (e.g. i-a, u-a, e-a, o-a): split between them
            splits.append(i + 1)
            i += 1
            continue
        # word[i] is a vowel followed by consonant(s); find next vowel
        j = i + 1
        while j < n and not _is_vowel(word[j]):
            j += 1
        if j < n and j > i + 1:
            # Consonant cluster from i+1 .. j-1 before vowel at j: split before last consonant (j-1)
            splits.append(j - 1)
        i = j

    if not splits:
        return [word]
    out: list[str] = []
    prev = 0
    for idx in splits:
        if idx > prev:
            out.append(word[prev:idx])
            prev = idx
    if prev < n:
        out.append(word[prev:])
    return out or [word]


def syllabify_word(word: str) -> list[str]:
    """Split a word into lyric syllables, marking non-final syllables with a trailing ``-``.

    Respects explicit hyphens (e.g. ``"Jee-sus"``) and applies Finnish syllabification
    rules to unhyphenated parts while preserving leading/trailing punctuation.
    """
    m = _PUNCT_RE.match(word.strip())
    if not m:
        return [word] if word.strip() else []
    lead, core, trail = m.groups()
    if not core:
        return [word.strip()] if word.strip() else []

    parts = [p for p in core.split("-") if p]
    syls: list[str] = []
    for part in parts:
        syls.extend(_syllabify_finnish_core(part))
    if not syls:
        return [word.strip()]
    syls[0] = lead + syls[0]
    syls[-1] = syls[-1] + trail
    return [s + "-" if i < len(syls) - 1 else s for i, s in enumerate(syls)]


def extract_verse(text: str, verse: int = 1) -> str:
    """Extract a single stanza (1-based) from multi-verse lyrics text, stripping verse numbers."""
    stanzas = [s.strip() for s in re.split(r"\r?\n\s*\r?\n", text.strip()) if s.strip()]
    if not stanzas:
        return ""
    idx = min(max(0, verse - 1), len(stanzas) - 1)
    lines = stanzas[idx].splitlines()
    if lines and re.match(r"^\d+\.?\s*$", lines[0].strip()):
        lines = lines[1:]
    return "\n".join(lines)


def tokenize_lyrics(text: str) -> list[str]:
    """Tokenize lyrics text into syllables (handling ``Jee - sus`` and unhyphenated words)."""
    # Normalize spaced hyphens like "Jee - sus" -> "Jee-sus"
    normalized = re.sub(r"\s+-\s+", "-", text.strip())
    tokens: list[str] = []
    for raw in normalized.split():
        if raw in ("_", "*"):
            tokens.append(raw)
        else:
            tokens.extend(syllabify_word(raw))
    return tokens


@dataclass(frozen=True)
class LyricToken:
    """A positioned syllable/word token extracted from a PDF or OCR."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def group_spans_to_lyric_lines(
    spans: Sequence,
    staff_bottom: float,
    sp: float,
    x_min: float,
    x_max: float,
    next_staff_top: Optional[float] = None,
) -> list[list[LyricToken]]:
    """Group PyMuPDF ``_VecSpan`` objects in the lyric band below a staff into verse lines."""
    y_min = staff_bottom + 1.2 * sp
    y_max = staff_bottom + 8.5 * sp
    if next_staff_top is not None:
        y_max = min(y_max, next_staff_top - 1.2 * sp)
    if y_max <= y_min:
        return []

    cand = [
        s for s in spans
        if s.glyph is None
        and s.char
        and not s.char.isspace()
        and y_min <= s.cy <= y_max
        and x_min <= s.cx <= x_max
    ]
    if not cand:
        return []

    # Cluster into horizontal lines by cy
    cand.sort(key=lambda s: s.cy)
    line_tol = max(0.6 * sp, 0.5 * float(cand[0].size or sp))
    lines_raw: list[list] = [[cand[0]]]
    for s in cand[1:]:
        ref_cy = sum(x.cy for x in lines_raw[-1]) / len(lines_raw[-1])
        if abs(s.cy - ref_cy) <= line_tol:
            lines_raw[-1].append(s)
        else:
            lines_raw.append([s])

    out_lines: list[list[LyricToken]] = []
    for line_spans in lines_raw:
        line_spans.sort(key=lambda s: s.x0)
        tokens: list[LyricToken] = []
        cur_chars: list[str] = [line_spans[0].char]
        cur_x0, cur_y0, cur_x1, cur_y1 = line_spans[0].bbox
        prev = line_spans[0]
        for s in line_spans[1:]:
            gap = s.x0 - prev.x1
            char_tol = max(0.45 * max(prev.size, s.size, 1.0), 0.5 * sp)
            if gap <= char_tol:
                cur_chars.append(s.char)
                cur_x0 = min(cur_x0, s.x0)
                cur_y0 = min(cur_y0, s.y0)
                cur_x1 = max(cur_x1, s.x1)
                cur_y1 = max(cur_y1, s.y1)
            else:
                tokens.append(LyricToken("".join(cur_chars), cur_x0, cur_y0, cur_x1, cur_y1))
                cur_chars = [s.char]
                cur_x0, cur_y0, cur_x1, cur_y1 = s.bbox
            prev = s
        tokens.append(LyricToken("".join(cur_chars), cur_x0, cur_y0, cur_x1, cur_y1))

        # Merge standalone hyphens ("Jee" "-" "sus" -> "Jee-", "sus")
        merged: list[LyricToken] = []
        for tok in tokens:
            t = tok.text
            if t in ("-", "–") and merged:
                p = merged[-1]
                if not p.text.endswith("-"):
                    merged[-1] = LyricToken(p.text + "-", p.x0, p.y0, p.x1, p.y1)
                continue
            if t.startswith("-") and len(t) > 1 and merged:
                p = merged[-1]
                if not p.text.endswith("-"):
                    merged[-1] = LyricToken(p.text + "-", p.x0, p.y0, p.x1, p.y1)
                t = t.lstrip("-")
            merged.append(LyricToken(t, tok.x0, tok.y0, tok.x1, tok.y1))
        if merged:
            out_lines.append(merged)
    return out_lines


def align_tokens_to_notes(
    note_xs: Sequence[float],
    tokens: Sequence[LyricToken],
    max_dist: float,
    *,
    slur_spans: Optional[dict[int, float]] = None,
    continuation_mask: Optional[Sequence[bool]] = None,
    continuation_penalty: float = 0.0,
) -> list[str]:
    """Monotonically align positioned lyric tokens to note x-coordinates.

    When ``slur_spans`` (mapping ``slur_start`` note index -> end-note x-coordinate) and
    ``continuation_mask`` (True for slur/tie continuation notes) are provided:
    - A syllable placed below or centered under a slur snaps to the ``slur_start`` note.
    - Slur/tie continuation notes incur ``continuation_penalty`` so a single melisma syllable
      never steals the continuation note, while genuine multi-syllable optional ties can still
      align every printed syllable.

    Returns a list of length ``len(note_xs)`` with the aligned token text or ``""``.
    """
    n = len(note_xs)
    m = len(tokens)
    out = [""] * n
    if n == 0 or m == 0:
        return out

    # Monotonic DP: dp[j][i] = min cost aligning first j tokens to notes within 0..i-1
    inf = 1e18
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    choice = [[-1] * (n + 1) for _ in range(m + 1)]
    for i in range(n + 1):
        dp[0][i] = 0.0

    for j in range(1, m + 1):
        tok_x = tokens[j - 1].cx
        for i in range(j, n + 1):
            # Option 1: skip note i-1
            best_val = dp[j][i - 1]
            best_c = 0  # skipped note i-1
            # Option 2: match token j-1 to note i-1
            note_idx = i - 1
            nx = note_xs[note_idx]
            if slur_spans and note_idx in slur_spans:
                end_x = slur_spans[note_idx]
                mid_x = 0.5 * (nx + end_x)
                if nx <= tok_x <= mid_x:
                    # Token sits directly under the note or centered under the slur arc
                    d = 0.05 * (tok_x - nx)
                else:
                    d = min(abs(nx - tok_x), abs(mid_x - tok_x))
            else:
                d = abs(nx - tok_x)
            if d <= max_dist:
                pen = (
                    continuation_penalty
                    if (continuation_mask is not None and note_idx < len(continuation_mask) and continuation_mask[note_idx])
                    else 0.0
                )
                cand = dp[j - 1][i - 1] + d + pen
                if cand < best_val:
                    best_val = cand
                    best_c = 1
            dp[j][i] = best_val
            choice[j][i] = best_c

    # Backtrack from the best j matched (all m if possible, else largest j with finite cost)
    best_j = m
    while best_j > 0 and dp[best_j][n] >= inf / 2:
        best_j -= 1

    j, i = best_j, n
    while j > 0 and i > 0:
        if choice[j][i] == 1:
            out[i - 1] = tokens[j - 1].text
            j -= 1
            i -= 1
        else:
            i -= 1
    return out


def align_syllables_to_events(
    notes: Sequence[Event],
    syllables: Sequence[str],
    note_ink_priors: Optional[Sequence[bool]] = None,
) -> list[str]:
    """Forced-align a sequence of syllables to ``Event`` notes (handling ties and melismas).

    Returns a list of length ``len(notes)`` where tied notes and melisma continuations
    receive ``"_"`` and unaligned trailing notes receive ``"*"``.
    """
    n = len(notes)
    s = len(syllables)
    if n == 0:
        return []
    if s == 0:
        return [""] * n

    # Eligible (non-tie_stop) note indices
    eligible = [idx for idx, ev in enumerate(notes) if not ev.tie_stop]
    e_len = len(eligible)
    if e_len == 0:
        return ["_" if ev.tie_stop else "*" for ev in notes]

    # Exact 1-to-1 match
    if s == e_len:
        out = ["_"] * n
        for k, idx in enumerate(eligible):
            out[idx] = syllables[k]
        return out

    # If more syllables than eligible notes, assign greedily up to e_len
    if s > e_len:
        out = ["_"] * n
        for k, idx in enumerate(eligible):
            out[idx] = syllables[k]
        return out

    # s < e_len: monotonic DP choosing which eligible notes carry syllables vs melisma "_"
    # Cost of skipping eligible note k (making it a melisma):
    # - Lower if note k is short (<= 1/8) or follows a note of same/longer duration
    # - Lower if note_ink_priors indicates no lyric ink below note k
    skip_cost = []
    in_slur_note = [False] * n
    cur_slur = False
    for idx, ev in enumerate(notes):
        if cur_slur:
            in_slur_note[idx] = True
            if ev.slur_stop:
                cur_slur = False
        if ev.slur_start:
            cur_slur = True
    for k, idx in enumerate(eligible):
        ev = notes[idx]
        c = 1.0
        if in_slur_note[idx] or ev.slur_stop:
            c = 0.08
        else:
            if ev.duration <= 0.125:
                c -= 0.35
            if k > 0 and notes[eligible[k - 1]].duration >= ev.duration:
                c -= 0.15
            if note_ink_priors is not None and idx < len(note_ink_priors):
                c += 0.6 if note_ink_priors[idx] else -0.4
        skip_cost.append(max(0.05, c))

    inf = 1e18
    dp = [[inf] * (e_len + 1) for _ in range(s + 1)]
    take = [[False] * (e_len + 1) for _ in range(s + 1)]
    dp[0][0] = 0.0
    for k in range(1, e_len + 1):
        dp[0][k] = dp[0][k - 1] + skip_cost[k - 1]

    for j in range(1, s + 1):
        for k in range(j, e_len + 1):
            # Skip eligible note k-1 (melisma)
            best = dp[j][k - 1] + skip_cost[k - 1]
            took = False
            # Take eligible note k-1 for syllable j-1
            if dp[j - 1][k - 1] < best:
                best = dp[j - 1][k - 1]
                took = True
            dp[j][k] = best
            take[j][k] = took

    out = ["_"] * n
    j, k = s, e_len
    while k > 0:
        if j > 0 and take[j][k]:
            out[eligible[k - 1]] = syllables[j - 1]
            j -= 1
            k -= 1
        else:
            k -= 1

    # Leading notes before first syllable should be "*" rather than "_"
    for i in range(n):
        if out[i] in ("_", "*"):
            out[i] = "*"
        else:
            break
    return out


def apply_lyrics_to_score(
    score: Score,
    text: str,
    verse: int = 1,
    note_ink_priors: Optional[Sequence[bool]] = None,
) -> list[str]:
    """Align verse ``verse`` of ``text`` onto ``score.melody`` note events in-place."""
    voice = score.melody
    if voice is None:
        return []
    notes = [e for e in voice.events() if e.kind == "note"]
    if not notes:
        return []
    verse_text = extract_verse(text, verse=verse)
    syllables = tokenize_lyrics(verse_text)
    aligned = align_syllables_to_events(notes, syllables, note_ink_priors=note_ink_priors)
    for ev, syl in zip(notes, aligned):
        if syl:
            ev.lyrics.append(syl)
    return aligned
