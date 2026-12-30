"""Gregorian chant square-note symbol recognition on a 4-line staff."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional

import cv2
import numpy as np

from ..ir import Diagnostic, Source
from .staff import Ledger, Staff
from .symbols import (
    Comp,
    Head,
    Item,
    StaffResult,
    _is_dot,
    _mark,
    _merge_comps,
    _note_for_dot,
    _staff_pos,
    classify_accidental,
    longest_run,
)

CHANT_PULSE = Fraction(1, 8)
CHANT_MORA = Fraction(1, 4)


def _pos(staff: Staff, y: float) -> float:
    """Return staff half-space position for y (also supports SimpleNamespace stubs in unit tests)."""
    if hasattr(staff, "position"):
        return float(staff.position(y))
    return (staff.bottom - y) / (staff.spacing / 2.0)


def _snap_line_number(staff: Staff, y: float) -> int:
    """Return 1-based line number from bottom (1..n_lines) nearest to y."""
    pos = int(round(_pos(staff, y)))
    even = max(0, min(2 * (len(staff.lines) - 1), 2 * round(pos / 2)))
    return even // 2 + 1


def detect_chant_clef(c: Comp, staff: Staff, sp: float) -> Optional[str]:
    """Detect a Gregorian Do (c1-c4) or Fa (f1-f4) clef from a single component."""
    if not (0.45 * sp <= c.w <= 2.5 * sp and 1.0 * sp <= c.h <= 2.8 * sp):
        return None
    if c.y0 > staff.bottom + 0.8 * sp or c.y1 < staff.top - 0.8 * sp:
        return None

    # Fa clef (merged): left centered square head + right C-clef (two arms with open middle-right).
    # Width is 0.85..1.38*sp (wider 1.4+sp shapes are 3-note torculus/porrectus neumes, not clefs).
    if 0.85 * sp <= c.w <= 1.38 * sp and 1.2 * sp <= c.h <= 2.3 * sp:
        mid_x = max(1, int(0.45 * c.w))
        rx_fa = min(c.w - 1, max(mid_x, int(0.52 * c.w)))
        left = c.mask[:, :mid_x]
        right = c.mask[:, rx_fa:]
        if left.any() and right.any():
            h3 = max(1, int(0.35 * c.h))
            h6 = min(c.h - 1, int(0.65 * c.h))
            top_l = float(left[:h3, :].mean())
            mid_l = float(left[h3:h6, :].mean()) if h6 > h3 else 0.0
            bot_l = float(left[h6:, :].mean())
            top_r = float(right[:h3, :].mean())
            mid_r = float(right[h3:h6, :].mean()) if h6 > h3 else 0.0
            bot_r = float(right[h6:, :].mean())
            right_edge_mid = float(right[h3:h6, max(0, right.shape[1] - 2) :].any(axis=1).mean()) if h6 > h3 else 0.0
            ys = np.nonzero(left)[0]
            left_cy = c.y0 + float(ys.mean())
            left_pos = _pos(staff, left_cy)
            nearest_line_pos = 2 * round(left_pos / 2.0)
            if (
                mid_l >= 0.35
                and top_l <= 0.25
                and bot_l <= 0.30
                and top_r >= 0.25
                and bot_r >= 0.25
                and mid_r <= 0.48 * min(top_r, bot_r)
                and right_edge_mid <= 0.45
                and abs(left_pos - nearest_line_pos) <= 0.45
            ):
                return f"f{_snap_line_number(staff, left_cy)}"

    # Do clef: left vertical spine + symmetric top-right and bottom-right arms, open middle-right.
    # A real Do clef is ~0.45-0.85*sp wide (wider 1.0+sp components are multi-note neumes, not Do clefs).
    left_w = max(1, int(0.42 * c.w))
    spine_run = max(longest_run(c.mask[:, x]) for x in range(left_w))
    left_cov = float(c.mask[:, :left_w].any(axis=1).mean())
    if (spine_run >= 0.65 * c.h or (spine_run >= 0.50 * c.h and left_cov >= 0.80)) and c.w <= 0.95 * sp and c.h <= 2.1 * sp:
        h3 = max(1, int(0.35 * c.h))
        h6 = min(c.h - 1, int(0.65 * c.h))
        rx = max(1, int(0.38 * c.w))
        top_r = float(c.mask[:h3, rx:].mean())
        bot_r = float(c.mask[h6:, rx:].mean())
        pos_f = _pos(staff, c.cy)
        nearest_line_pos = 2 * round(pos_f / 2.0)
        if h6 > h3:
            mid_r = float(c.mask[h3:h6, rx:].mean())
            right_edge_mid = float(c.mask[h3:h6, max(0, c.w - 2) :].any(axis=1).mean())
            # On vintage book scans (e.g. 1903 Liber Usualis), a 2-3px residual staff line running
            # right through the center of the C-clef can bisect its middle gap, leaving >=2 completely
            # open-right rows immediately above/below the staff line.
            m_lo, m_hi = max(1, int(0.30 * c.h)), min(c.h - 1, int(0.70 * c.h))
            open_rows = sum(
                1
                for r in range(m_lo, m_hi)
                if float(c.mask[r, rx:].mean()) <= 0.20 and not c.mask[r, max(0, c.w - 2) :].any()
            )
            vintage_open = c.w <= 0.80 * sp and top_r >= 0.70 and bot_r >= 0.70 and open_rows >= 2
            vintage_open_right = (
                c.w <= 0.85 * sp
                and top_r >= 0.45
                and bot_r >= 0.45
                and mid_r <= 0.60 * min(top_r, bot_r)
                and right_edge_mid <= 0.15
                and open_rows >= 3
            )
        else:
            mid_r = 0.0
            right_edge_mid = 0.0
            vintage_open = False
            vintage_open_right = False
        if (
            top_r >= 0.22
            and bot_r >= 0.22
            and min(top_r, bot_r) >= 0.55 * max(top_r, bot_r)
            and ((mid_r <= 0.45 * min(top_r, bot_r) and right_edge_mid <= 0.55) or vintage_open or vintage_open_right)
            and abs(pos_f - nearest_line_pos) <= 0.45
        ):
            return f"c{_snap_line_number(staff, c.cy)}"

    return None


def _trim_header_clef_candidate(c: Comp, sp: float) -> Optional[Comp]:
    """Trim thin residual staff-line tails or page-margin hairlines from a header clef candidate."""
    # 1. Thin horizontal residual staff-line stub sticking out to the right of a C-clef
    if 0.95 * sp < c.w <= 3.5 * sp and 1.0 * sp <= c.h <= 2.4 * sp:
        col_sums = c.mask.sum(axis=0)
        thin_h = max(3, int(round(0.22 * sp)))
        body_cols = np.nonzero(col_sums > thin_h)[0]
        if len(body_cols) and int(body_cols[0]) <= int(0.15 * sp):
            bx1 = int(body_cols[-1]) + 1
            if 0.40 * sp <= bx1 <= 0.95 * sp and bx1 < c.w - int(0.25 * sp):
                sub = c.mask[:, :bx1]
                ys = np.nonzero(sub.any(axis=1))[0]
                if len(ys):
                    by0, by1 = int(ys[0]), int(ys[-1]) + 1
                    cropped = sub[by0:by1, :]
                    return Comp(c.id, c.x0, c.y0 + by0, c.x0 + bx1, c.y0 + by1, int(cropped.sum()), cropped)
    # 2. Thin vertical page-border hairline attached to the top or bottom of a left-edge C-clef
    if 0.38 * sp <= c.w <= 0.85 * sp and 1.8 * sp <= c.h <= 3.2 * sp:
        row_sums = c.mask.sum(axis=1)
        thin_w = max(2, int(round(0.22 * sp)))
        body_rows = np.nonzero(row_sums > thin_w)[0]
        if len(body_rows):
            by0, by1 = int(body_rows[0]), int(body_rows[-1]) + 1
            if 1.0 * sp <= by1 - by0 <= 2.1 * sp and (by0 > 0 or by1 < c.h):
                sub = c.mask[by0:by1, :]
                xs = np.nonzero(sub.any(axis=0))[0]
                if len(xs):
                    bx0, bx1 = int(xs[0]), int(xs[-1]) + 1
                    cropped = sub[:, bx0:bx1]
                    return Comp(c.id, c.x0 + bx0, c.y0 + by0, c.x0 + bx1, c.y0 + by1, int(cropped.sum()), cropped)
    return None


def _try_split_do_clef(comps: list[Comp], idx: int, staff: Staff, sp: float) -> Optional[tuple[str, list[int]]]:
    """Detect a Do (C) clef split vertically into two stacked halves where a staff line erased its spine."""
    c0 = comps[idx]
    if not (0.35 * sp <= c0.w <= 1.4 * sp and 0.4 * sp <= c0.h <= 1.2 * sp):
        return None
    if c0.y0 > staff.bottom + 0.8 * sp or c0.y1 < staff.top - 0.8 * sp:
        return None
    for j in range(idx + 1, min(len(comps), idx + 8)):
        c1 = comps[j]
        if c1.x0 - c0.x0 > 0.45 * sp:
            break
        if abs(c1.cx - c0.cx) > 0.4 * sp:
            continue
        if not (0.35 * sp <= c1.w <= 1.4 * sp and 0.4 * sp <= c1.h <= 1.2 * sp):
            continue
        top_c, bot_c = (c0, c1) if c0.y0 <= c1.y0 else (c1, c0)
        gap = bot_c.y0 - top_c.y1
        if not (-0.1 * sp <= gap <= 0.45 * sp):
            continue
        merged = _merge_comps(top_c, bot_c)
        if not (1.1 * sp <= merged.h <= 2.6 * sp and 0.4 * sp <= merged.w <= 1.4 * sp):
            continue
        left_w = max(1, int(0.45 * merged.w))
        left_cov = float(merged.mask[:, :left_w].any(axis=1).mean())
        h3, h6 = max(1, int(0.35 * merged.h)), min(merged.h - 1, int(0.65 * merged.h))
        rx = max(1, int(0.38 * merged.w))
        top_r = float(merged.mask[:h3, rx:].mean())
        mid_r = float(merged.mask[h3:h6, rx:].mean()) if h6 > h3 else 0.0
        bot_r = float(merged.mask[h6:, rx:].mean())
        pos_f = _pos(staff, merged.cy)
        on_line = abs(pos_f - 2 * round(pos_f / 2.0)) <= 0.45
        sym_halves = (
            min(top_c.w, bot_c.w) >= 0.65 * max(top_c.w, bot_c.w)
            and min(top_c.h, bot_c.h) >= 0.60 * max(top_c.h, bot_c.h)
            and gap >= 0.12 * sp
        )
        if left_cov >= 0.65 and top_r >= 0.30 and bot_r >= 0.30 and on_line and (mid_r <= 0.35 * min(top_r, bot_r) or sym_halves):
            return f"c{_snap_line_number(staff, merged.cy)}", [idx, j]
    return None


def _try_split_fa_clef(comps: list[Comp], idx: int, staff: Staff, sp: float) -> Optional[tuple[str, list[int]]]:
    """Detect a Fa clef split into a left punctum/virga and a right C-clef or two dots."""
    c0 = comps[idx]
    if not (0.4 * sp <= c0.w <= 1.2 * sp and 0.4 * sp <= c0.h <= 3.0 * sp):
        return None
    if c0.y0 > staff.bottom + 0.8 * sp or c0.y1 < staff.top - 0.8 * sp:
        return None
    # A standalone C-clef on the left must not be misinterpreted as the left head of a Fa clef.
    if detect_chant_clef(c0, staff, sp) is not None:
        return None
    # The left part of a Fa clef must have a solid square head at its top (rejects hollow psalm-tone brackets '[').
    head_h = min(c0.h, max(2, int(round(0.75 * sp))))
    if float(c0.mask[:head_h, :].mean()) < 0.45:
        return None
    # When the left part has a descending stem (e.g. f3 clef), the square head sits at its top.
    head_cy = c0.y0 + 0.45 * sp if c0.h > 1.15 * sp else c0.cy
    # A genuine Fa clef head sits on a staff line (even staff position).
    head_pos = staff.position(head_cy) if hasattr(staff, "position") else (staff.bottom - head_cy) / (sp / 2.0)
    if abs(head_pos - 2 * round(head_pos / 2.0)) > 0.45:
        return None
    # Collect nearby in-staff components to the right (skipping interleaved lyric letters above/below the staff).
    right_cands: list[tuple[int, Comp]] = []
    for j in range(idx + 1, min(len(comps), idx + 12)):
        cj = comps[j]
        if cj.x0 - c0.x1 > 0.8 * sp:
            break
        if cj.x0 < c0.x1:
            continue
        if cj.y0 > staff.bottom + 0.8 * sp or cj.y1 < staff.top - 0.8 * sp:
            continue
        right_cands.append((j, cj))
    # Case 1: punctum + C-clef (or two merged vertical squares open on the right) immediately to its right
    for j, c1 in right_cands:
        if abs(c1.cy - head_cy) <= 0.6 * sp:
            clef1 = detect_chant_clef(c1, staff, sp)
            if clef1 and clef1.startswith("c"):
                return f"f{_snap_line_number(staff, head_cy)}", [idx, j]
            if 0.4 * sp <= c1.w <= 0.75 * sp and 1.1 * sp <= c1.h <= 2.2 * sp:
                h3, h6 = max(1, int(0.42 * c1.h)), min(c1.h - 1, int(0.58 * c1.h))
                top_r = float(c1.mask[:h3, :].mean())
                mid_r = float(c1.mask[h3:h6, :].mean()) if h6 > h3 else 0.0
                bot_r = float(c1.mask[h6:, :].mean())
                right_edge_mid = float(c1.mask[h3:h6, max(0, c1.w - 2) :].any(axis=1).mean()) if h6 > h3 else 0.0
                if top_r >= 0.25 and bot_r >= 0.25 and mid_r <= 0.15 * min(top_r, bot_r) and right_edge_mid <= 0.35:
                    return f"f{_snap_line_number(staff, head_cy)}", [idx, j]
    # Case 2: punctum + two vertically stacked dots/squares to its right
    for a_i in range(len(right_cands)):
        j1, c1 = right_cands[a_i]
        if not (0.22 * sp <= c1.w <= 0.95 * sp and 0.22 * sp <= c1.h <= 0.95 * sp):
            continue
        for b_i in range(a_i + 1, len(right_cands)):
            j2, c2 = right_cands[b_i]
            if not (0.22 * sp <= c2.w <= 0.95 * sp and 0.22 * sp <= c2.h <= 0.95 * sp):
                continue
            if (
                abs(c1.cx - c2.cx) <= 0.5 * sp
                and 0.7 * sp <= abs(c1.cy - c2.cy) <= 1.6 * sp
                and abs((c1.cy + c2.cy) / 2 - head_cy) <= 0.6 * sp
            ):
                return f"f{_snap_line_number(staff, head_cy)}", [idx, j1, j2]
    return None


def classify_divisio(c: Comp, staff: Staff, sp: float) -> Optional[str]:
    """Classify a vertical barline on a 4-line chant staff into minima, minor, major, or finalis."""
    if c.w > 1.6 * sp or c.h < 0.65 * sp:
        return None
    if is_diamond_head(c, sp):
        return None
    col_sums = c.mask.sum(axis=0)
    tall_cols = col_sums >= 0.70 * c.h
    if not tall_cols.any():
        return None

    spans_staff = (
        c.h >= 0.75 * staff.height
        and c.y0 <= staff.top + 0.6 * sp
        and c.y1 >= staff.bottom - 0.6 * sp
    )

    # Double bar (finalis) in a single merged component
    if c.w >= 0.45 * sp and spans_staff:
        # Count separated vertical stroke runs across columns
        in_run = False
        runs = 0
        for v in tall_cols:
            if v and not in_run:
                runs += 1
                in_run = True
            elif not v:
                in_run = False
        if runs >= 2:
            return "finalis"

    if c.w > 0.42 * sp:
        return None
    # Reject psalm-tone brackets ([ or ]) and curved parentheses (( or )) around minima
    if c.w >= 0.20 * sp and c.area / max(1, c.w * c.h) < 0.65:
        return None
    max_run = max(longest_run(c.mask[:, x]) for x in range(c.w))
    if max_run < 0.75 * c.h:
        return None

    if spans_staff:
        return "major"
    if len(staff.lines) >= 3:
        mid_y = (staff.lines[1] + staff.lines[2]) / 2.0
        if 0.85 * sp <= c.h <= 2.2 * sp and abs(c.cy - mid_y) <= 0.65 * sp:
            return "minor"
    # A minima divisio is a thin vertical barline on the top line, never a wide diamond notehead
    if (
        c.w <= 0.28 * sp
        and c.h >= 2.2 * c.w
        and 0.60 * sp <= c.h <= 1.65 * sp
        and abs(c.cy - staff.top) <= 0.75 * sp
    ):
        return "minima"
    return None


def is_episema(c: Comp, sp: float) -> bool:
    """Thin horizontal stroke above or below a chant notehead."""
    return (
        0.45 * sp <= c.w <= 2.0 * sp
        and 1 <= c.h <= 0.45 * sp
        and c.w / max(1, c.h) >= 2.0
        and c.area / max(1, c.w * c.h) >= 0.55
    )


def is_diamond_head(c: Comp, sp: float) -> bool:
    """Rotated-square punctum inclinatum (diamond) head, including diminished liquescent diamonds."""
    # Shaved diminished diamond sitting on a staff line (left/right 1px tips erased by staff-line removal):
    # leaves a compact solid core with tapered top and bottom rows (distinct from thin 1-2px vertical episemata).
    if 0.21 * sp <= c.w <= 0.34 * sp and 0.48 * sp <= c.h <= 0.72 * sp:
        extent = c.area / max(1, c.w * c.h)
        if extent >= 0.65 and c.h >= 6:
            top_w = int(c.mask[0, :].sum())
            bot_w = int(c.mask[-1, :].sum())
            mid_fill = float(c.mask[c.h // 4 : (3 * c.h) // 4, :].mean())
            if top_w <= 0.55 * c.w and bot_w <= 0.55 * c.w and mid_fill >= 0.90:
                return True
    if not (0.28 * sp <= c.w <= 1.35 * sp and 0.45 * sp <= c.h <= 1.35 * sp):
        return False
    if not (0.52 <= c.w / c.h <= 1.50):
        return False
    extent = c.area / (c.w * c.h)
    if not (0.38 <= extent <= 0.72):
        return False
    # Check that corners are largely empty while center is filled
    ch, cw = c.h, c.w
    cy0, cy1 = max(0, ch // 4), min(ch, 3 * ch // 4 + 1)
    cx0, cx1 = max(0, cw // 4), min(cw, 3 * cw // 4 + 1)
    center_fill = float(c.mask[cy0:cy1, cx0:cx1].mean()) if cy1 > cy0 and cx1 > cx0 else 0.0
    if center_fill < 0.75:
        return False
    corners = (c.mask[0, 0], c.mask[0, -1], c.mask[-1, 0], c.mask[-1, -1])
    return sum(bool(v) for v in corners) <= 1


def is_hollow_square(c: Comp, sp: float) -> bool:
    """Hollow square Gregorian reciting tone (tenor / tuba), standalone or flanked by breve bars."""
    if not (0.40 * sp <= c.w <= 1.25 * sp and 0.40 * sp <= c.h <= 1.10 * sp):
        return False
    fill = c.area / max(1, c.w * c.h)
    if not (0.32 <= fill <= 0.80):
        return False
    # Find white pixels strictly enclosed inside c.mask (not touching the 1px white border)
    padded = np.pad((~c.mask).astype(np.uint8), 1, constant_values=1)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(padded, connectivity=4)
    bg_label = int(lab[0, 0])
    for i in range(1, n):
        if i == bg_label:
            continue
        _hx, _hy, hw, hh, ha = (int(v) for v in stats[i])
        if (
            0.18 * sp <= hw <= 0.85 * sp
            and 0.18 * sp <= hh <= 0.75 * sp
            and ha >= 0.04 * sp * sp
        ):
            hcx = float(cents[i][0]) - 1.0
            hcy = float(cents[i][1]) - 1.0
            if abs(hcx - c.w / 2.0) <= 0.25 * c.w and abs(hcy - c.h / 2.0) <= 0.25 * c.h:
                return True
    return False


def _split_staircase_blob(
    c: Comp,
    x: int,
    y: int,
    w: int,
    h: int,
    blob: np.ndarray,
    pad: int,
    sp: float,
    ribbon_boxes: Optional[list[tuple[float, float, float, float]]] = None,
) -> Optional[list[Head]]:
    """Split merged horizontal/stepwise square-head chains (clivis, 3-note torculus, 4-note compounds, bistropha)."""
    # 1. Wide multi-head horizontal chain (e.g. 3-note stepwise torculus w ~ 1.5*sp, 4-note compounds, tristropha)
    if 1.18 * sp <= w <= 3.6 * sp and 0.45 * sp <= h <= 1.8 * sp:
        k = max(2, min(5, int(round(w / (0.52 * sp)))))
        heads: list[Head] = []
        for s_i in range(k):
            xs0 = int(round(s_i * w / k))
            xs1 = int(round((s_i + 1) * w / k))
            if xs1 <= xs0:
                continue
            sub = blob[:, xs0:xs1]
            ys, xs = np.nonzero(sub)
            if len(ys) < max(4, int(0.06 * sp * sp)):
                continue
            by0, by1 = int(ys.min()), int(ys.max()) + 1
            if by1 - by0 < max(2, int(0.28 * sp)):
                continue
            bx0, bx1 = xs0 + int(xs.min()), xs0 + int(xs.max()) + 1
            cx = c.x0 + x + xs0 + float(xs.mean()) - pad
            cy = c.y0 + y + float(ys.mean()) - pad
            ink = float(sub[by0:by1, int(xs.min()) : int(xs.max()) + 1].mean())
            heads.append(Head(cx, cy, c.x0 + x + bx0 - pad, c.y0 + y + by0 - pad, c.x0 + x + bx1 - pad, c.y0 + y + by1 - pad, ink, False))
        if len(heads) >= 2:
            def _is_descending_ribbon(seq: list[Head]) -> bool:
                if len(seq) < 3:
                    return False
                dy = seq[-1].cy - seq[0].cy
                if dy < 0.24 * sp:
                    return False
                if not all(seq[t + 1].cy >= seq[t].cy - 0.08 * sp for t in range(len(seq) - 1)):
                    return False
                # Smooth linear diagonal ribbon (not a discrete vertical step + flat plateau)
                dx = max(1e-3, seq[-1].cx - seq[0].cx)
                for mid_h in seq[1:-1]:
                    frac = (mid_h.cx - seq[0].cx) / dx
                    y_interp = seq[0].cy + frac * dy
                    if abs(mid_h.cy - y_interp) > 0.18 * sp:
                        return False
                return True

            def _ribbon_endpoints(seq: list[Head], xs_start: int, xs_end: int) -> list[Head]:
                # Measure start/end pitches near the outer quarters of the diagonal ribbon so
                # the downward slope of the first slice does not drag the start pitch down.
                rw = max(1, xs_end - xs_start)
                q = max(2, int(round(0.22 * rw)))
                h_start, h_end = seq[0], seq[-1]
                ys_l = np.nonzero(blob[:, xs_start : min(xs_end, xs_start + q)])[0]
                ys_r = np.nonzero(blob[:, max(xs_start, xs_end - q) : xs_end])[0]
                if len(ys_l):
                    cy_l = c.y0 + y + float(ys_l.mean()) - pad
                    h_start = Head(h_start.cx, cy_l, h_start.x0, h_start.y0, h_start.x1, h_start.y1, h_start.ink, False)
                if len(ys_r):
                    cy_r = c.y0 + y + float(ys_r.mean()) - pad
                    h_end = Head(h_end.cx, cy_r, h_end.x0, h_end.y0, h_end.x1, h_end.y1, h_end.ink, False)
                return [h_start, h_end]

            # A monotonically descending thick diagonal blob is a 2-note porrectus ribbon
            # (start pitch -> end pitch), NOT 3-4 separate puncta.
            if _is_descending_ribbon(heads):
                if ribbon_boxes is not None:
                    ribbon_boxes.append((c.x0 + x - pad, c.y0 + y - pad, c.x0 + x + w - pad, c.y0 + y + h - pad))
                return _ribbon_endpoints(heads, 0, w)
            # An ascending note followed by a 3-slice descending diagonal ribbon (e.g. torculus
            # resupinus / pes + porrectus such as ghgh, gihi, f!hgh): collapse the ribbon suffix to 2 notes.
            if (
                len(heads) == 4
                and heads[1].cy <= heads[0].cy - 0.15 * sp
                and _is_descending_ribbon(heads[1:])
            ):
                xs_rib0 = int(round(w / 4.0))
                if ribbon_boxes is not None:
                    ribbon_boxes.append((c.x0 + x + xs_rib0 - pad, c.y0 + y - pad, c.x0 + x + w - pad, c.y0 + y + h - pad))
                return [heads[0]] + _ribbon_endpoints(heads[1:], xs_rib0, w)
            # Accept if vertical pitch steps occur (torculus/scandicus/clivis) OR width clearly holds multiple puncta
            y_span = max(hh.cy for hh in heads) - min(hh.cy for hh in heads)
            if y_span >= 0.30 * sp or w >= 1.30 * sp:
                return heads

    # 2. Two diagonally touching square heads (clivis / ascending pair) that overlapped by 1 row
    if not (0.80 * sp <= w <= 1.7 * sp and 0.78 * sp <= h <= 1.7 * sp):
        return None
    my, mx = h // 2, w // 2
    if my < 2 or mx < 2:
        return None
    tl = float(blob[:my, :mx].mean())
    tr = float(blob[:my, mx:].mean())
    bl = float(blob[my:, :mx].mean())
    br = float(blob[my:, mx:].mean())
    is_desc = tl >= 0.60 and br >= 0.60 and tr <= 0.30 and bl <= 0.30
    is_asc = bl >= 0.60 and tr >= 0.60 and tl <= 0.30 and br <= 0.30
    if not (is_desc or is_asc):
        return None
    heads = []
    for xs0, xs1 in ((0, mx), (mx, w)):
        sub = blob[:, xs0:xs1]
        ys, xs = np.nonzero(sub)
        if len(ys) < 4:
            return None
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = xs0 + int(xs.min()), xs0 + int(xs.max()) + 1
        cx = c.x0 + x + xs0 + float(xs.mean()) - pad
        cy = c.y0 + y + float(ys.mean()) - pad
        ink = float(sub[by0:by1, int(xs.min()) : int(xs.max()) + 1].mean())
        heads.append(Head(cx, cy, c.x0 + x + bx0 - pad, c.y0 + y + by0 - pad, c.x0 + x + bx1 - pad, c.y0 + y + by1 - pad, ink, False))
    return heads


def _find_liquescent_subhead(c: Comp, existing: list[Head], sp: float) -> Optional[Head]:
    """Find a smaller secondary liquescent head (epiphonus/cephalicus/torculus liquescens) in a neume."""
    if not existing:
        return None
    if len(existing) == 1:
        if not (1.05 * sp <= c.h <= 2.6 * sp and c.w <= 0.90 * sp):
            return None
    elif len(existing) == 2:
        if not (1.05 * sp <= c.h <= 2.6 * sp and c.w <= 1.35 * sp):
            return None
    else:
        return None
    rem = c.mask.copy()
    for eh in existing:
        rx0 = max(0, int(np.floor(eh.x0 - c.x0)) - 1)
        rx1 = min(c.w, int(np.ceil(eh.x1 - c.x0)) + 1)
        ry0 = max(0, int(np.floor(eh.y0 - c.y0)) - 1)
        ry1 = min(c.h, int(np.ceil(eh.y1 - c.y0)) + 1)
        if len(existing) == 1:
            rem[ry0:ry1, :] = False
        else:
            rem[ry0:ry1, rx0:rx1] = False
    if int(rem.sum()) < max(8, int(0.06 * sp * sp)):
        return None
    pad = 2
    rm = np.pad(rem.astype(np.uint8) * 255, pad)
    d_liq = max(2, int(round(0.24 * sp)))
    k_liq = cv2.getStructuringElement(cv2.MORPH_RECT, (d_liq, d_liq))
    opened = cv2.dilate(
        cv2.erode(rm, k_liq, anchor=(d_liq // 2, d_liq // 2)),
        k_liq,
        anchor=((d_liq - 1) // 2, (d_liq - 1) // 2),
    )
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=4)
    ref_h = max(existing, key=lambda h: h.cx)
    best: Optional[Head] = None
    best_area = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if not (0.22 * sp <= w <= 0.65 * sp and 0.28 * sp <= h <= 0.70 * sp and a >= 0.06 * sp * sp):
            continue
        cx = c.x0 + float(cents[i][0]) - pad
        cy = c.y0 + float(cents[i][1]) - pad
        if abs(cy - ref_h.cy) < 0.45 * sp:
            continue
        if len(existing) == 2 and cx < ref_h.cx - 0.15 * sp:
            continue
        if any(abs(cx - eh.cx) < 0.30 * sp and abs(cy - eh.cy) < 0.40 * sp for eh in existing):
            continue
        ink = float((rm[lab == i] > 0).mean())
        if ink < 0.65:
            continue
        if a > best_area:
            best_area = a
            best = Head(
                cx,
                cy,
                c.x0 + x - pad,
                c.y0 + y - pad,
                c.x0 + x + w - pad,
                c.y0 + y + h - pad,
                ink,
                False,
            )
    return best


def _split_podatus_blob(c: Comp, x: int, y: int, w: int, h: int, m: np.ndarray, pad: int, sp: float) -> list[tuple[Head, str]]:
    """Split a tall vertically-aligned podatus blob into lower and upper square heads."""
    hh = max(2, int(round(0.75 * sp)))
    top_box = m[y : min(m.shape[0], y + hh), x : x + w] > 0
    bot_box = m[max(0, y + h - hh) : y + h, x : x + w] > 0
    top_ink = float(top_box.mean()) if top_box.size else 0.0
    bot_ink = float(bot_box.mean()) if bot_box.size else 0.0
    cx = c.x0 + x + w / 2.0 - pad
    x0 = c.x0 + x - pad
    x1 = c.x0 + x + w - pad
    bot_head = Head(cx, c.y0 + (y + h - hh / 2.0) - pad, x0, c.y0 + y + h - hh - pad, x1, c.y0 + y + h - pad, bot_ink, False)
    top_head = Head(cx, c.y0 + (y + hh / 2.0) - pad, x0, c.y0 + y - pad, x1, c.y0 + y + hh - pad, top_ink, False)
    # Podatus emits lower pitch first, then upper pitch
    return [(bot_head, "podatus"), (top_head, "podatus")]


def _col_thick_run_span(col: np.ndarray, min_len: int, max_len: Optional[int] = None) -> Optional[tuple[int, int]]:
    """Return (r0, r1_exclusive) of the longest vertical ink run in a column if >= min_len (and <= max_len)."""
    h = len(col)
    best_len = 0
    best_span = (0, 0)
    r = 0
    while r < h:
        if col[r]:
            r0 = r
            while r < h and col[r]:
                r += 1
            if r - r0 > best_len:
                best_len = r - r0
                best_span = (r0, r)
        else:
            r += 1
    if best_len < min_len:
        return None
    if max_len is not None and best_len > max_len:
        return None
    return best_span


def _col_thick_run_center(col: np.ndarray, min_len: int, max_len: Optional[int] = None) -> Optional[float]:
    """Return the vertical center of the longest vertical ink run in a column if >= min_len (and <= max_len)."""
    span = _col_thick_run_span(col, min_len, max_len=max_len)
    if span is None:
        return None
    return (span[0] + span[1] - 1) / 2.0


def _extract_descending_ribbon(c: Comp, x_end: int, sp: float) -> Optional[list[tuple[Head, str]]]:
    """Detect a 2-note descending diagonal porrectus ribbon in columns [0..x_end) of component c.

    Handles both bare 2-note porrectus ribbons (when the 3rd note is a separate component) and
    the left diagonal half of 4-note porrectus flexus compounds (ribbon + right clivis).
    """
    if x_end < int(0.85 * sp) or c.h < 0.85 * sp:
        return None
    m = c.mask[:, :x_end]
    min_run = max(3, int(round(0.25 * sp)))
    max_run = max(min_run + 2, int(round(0.85 * sp)))
    # Skip the thin vertical descending entry stem at the leftmost edge of a porrectus ribbon
    # so the stem does not pull the first note's vertical center downward.
    x_start = min(max(0, x_end - 6), max(2, int(round(0.08 * x_end))))
    spans: list[tuple[int, int, int]] = []
    for x in range(x_start, x_end):
        spn = _col_thick_run_span(m[:, x], min_run, max_len=max_run)
        if spn is None:
            spn = _col_thick_run_span(m[:, x], min_run)
        if spn is not None:
            spans.append((x, spn[0], spn[1]))
    if len(spans) < max(5, int(0.50 * (x_end - x_start))):
        return None
    # Median vertical ribbon thickness from the interior columns (immune to entry stem / staff-line merge)
    mid_spans = spans[len(spans) // 4 : max(len(spans) // 4 + 1, (3 * len(spans)) // 4)]
    t_med = float(np.median([r1 - r0 for _, r0, r1 in mid_spans]))
    centers = [(x, (r0 + r1 - 1) / 2.0) for x, r0, r1 in spans]
    left_spans = spans[: max(1, len(spans) // 4)]
    right_pts = centers[-max(1, len(centers) // 4) :]
    # For the start pitch on the left, use top-of-ribbon + t_med/2 when a hanging staff-line or
    # entry tail stretches the run downward beyond 1.25 * t_med.
    best_l = min(left_spans, key=lambda s: s[1])
    x_l = best_l[0]
    if best_l[2] - best_l[1] > 1.25 * t_med:
        yl = best_l[1] + (t_med - 1.0) / 2.0
    else:
        yl = (best_l[1] + best_l[2] - 1) / 2.0
    x_r, yr = max(right_pts, key=lambda p: p[1])
    if x_r - x_l < 0.65 * sp or yr - yl < 0.40 * sp:
        return None
    # Verify monotonic overall descent across middle columns (not a horizontal bar or arch)
    mid_ys = [y for x, y in centers if x_l < x < x_r]
    if not mid_ys:
        return None
    mid_med = float(np.median(mid_ys))
    if not (yl + 0.10 * sp <= mid_med <= yr - 0.10 * sp):
        return None
    r = 0.35 * sp
    return [
        (Head(c.x0 + x_l, c.y0 + yl, c.x0 + x_l - r, c.y0 + yl - r, c.x0 + x_l + r, c.y0 + yl + r, 0.85, False), "porrectus"),
        (Head(c.x0 + x_r, c.y0 + yr, c.x0 + x_r - r, c.y0 + yr - r, c.x0 + x_r + r, c.y0 + yr + r, 0.85, False), "porrectus"),
    ]


def _detect_porrectus(c: Comp, sp: float) -> Optional[list[tuple[Head, str]]]:
    """Detect a 3-note porrectus (high -> low -> high) with a thick diagonal descending stroke."""
    if not (1.25 * sp <= c.w <= 4.0 * sp and 0.9 * sp <= c.h <= 3.5 * sp):
        return None
    m = c.mask
    min_run = max(3, int(round(0.25 * sp)))
    # Sample thickest vertical ink run per column to ignore thin descending/ascending stems
    centers: list[tuple[int, float]] = []
    for x in range(c.w):
        yc = _col_thick_run_center(m[:, x], min_run)
        if yc is not None:
            centers.append((x, yc))
    if len(centers) < max(6, int(0.5 * c.w)):
        return None
    left_pts = [(x, y) for x, y in centers if int(0.08 * c.w) <= x <= int(0.26 * c.w)]
    mid_pts = [(x, y) for x, y in centers if int(0.38 * c.w) <= x <= int(0.72 * c.w)]
    right_pts = [(x, y) for x, y in centers if int(0.76 * c.w) <= x <= int(0.94 * c.w)]
    if not left_pts or not mid_pts or not right_pts:
        return None
    # Left point: earliest thick ribbon columns (highest point before diagonal descends)
    x_l, yl = min(left_pts[: max(1, len(left_pts) // 2)], key=lambda p: p[1])
    # Middle valley: deepest (largest y) thick ribbon column
    x_m, ym = max(mid_pts, key=lambda p: p[1])
    # Right head: median center across the right square head
    x_r = int(round(float(np.median([x for x, _ in right_pts]))))
    yr = float(np.median([y for _, y in right_pts]))
    # Must descend significantly from left to middle, then ascend to right
    if ym - yl < 0.35 * sp or ym - yr < 0.30 * sp:
        return None
    # Ensure a continuous descending diagonal ribbon spans left -> middle (not isolated square heads)
    if x_m <= x_l + max(2, int(0.20 * c.w)):
        return None
    ribbon_cols = sum(1 for x, _ in centers if x_l <= x <= x_m)
    if ribbon_cols < 0.65 * (x_m - x_l + 1):
        return None
    r = 0.35 * sp
    return [
        (Head(c.x0 + x_l, c.y0 + yl, c.x0 + x_l - r, c.y0 + yl - r, c.x0 + x_l + r, c.y0 + yl + r, 0.85, False), "porrectus"),
        (Head(c.x0 + x_m, c.y0 + ym, c.x0 + x_m - r, c.y0 + ym - r, c.x0 + x_m + r, c.y0 + ym + r, 0.85, False), "porrectus"),
        (Head(c.x0 + x_r, c.y0 + yr, c.x0 + x_r - r, c.y0 + yr - r, c.x0 + x_r + r, c.y0 + yr + r, 0.85, False), "porrectus"),
    ]


def _find_quilisma_heads(
    c: Comp,
    existing: list[Head],
    sp: float,
    exclude_boxes: Optional[list[tuple[float, float, float, float]]] = None,
) -> list[Head]:
    """Recover jagged quilisma noteheads eroded by the square kernel (inside a neume or standalone)."""
    if not (0.35 * sp <= c.w <= 3.5 * sp and 0.35 * sp <= c.h <= 3.5 * sp):
        return []
    rem = c.mask.copy()
    for h in existing:
        x0 = max(0, int(np.floor(h.x0 - c.x0)) - 1)
        x1 = min(c.w, int(np.ceil(h.x1 - c.x0)) + 1)
        y0 = max(0, int(np.floor(h.y0 - c.y0)) - 1)
        y1 = min(c.h, int(np.ceil(h.y1 - c.y0)) + 1)
        rem[y0:y1, x0:x1] = False
    if exclude_boxes:
        for bx0, by0, bx1, by1 in exclude_boxes:
            x0 = max(0, int(np.floor(bx0 - c.x0)) - 1)
            x1 = min(c.w, int(np.ceil(bx1 - c.x0)) + 1)
            y0 = max(0, int(np.floor(by0 - c.y0)) - 1)
            y1 = min(c.h, int(np.ceil(by1 - c.y0)) + 1)
            rem[y0:y1, x0:x1] = False
    if int(rem.sum()) < max(12, int(0.08 * sp * sp)):
        return []
    pad = 3
    rm = np.pad(rem.astype(np.uint8) * 255, pad)
    # Small close bridges the 1-2px jagged teeth of a quilisma; open erases thin 1-2px stems
    dc = max(2, int(round(0.18 * sp)))
    closed = cv2.morphologyEx(rm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (dc, dc)))
    do = max(3, int(round(0.28 * sp)))
    k_o = cv2.getStructuringElement(cv2.MORPH_RECT, (do, do))
    opened = cv2.dilate(cv2.erode(closed, k_o, anchor=(do // 2, do // 2)), k_o, anchor=((do - 1) // 2, (do - 1) // 2))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=4)
    found: list[Head] = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if not (0.30 * sp <= w <= 0.78 * sp and 0.28 * sp <= h <= 0.75 * sp and a >= 0.09 * sp * sp):
            continue
        # Verify real ink density in the original (unclosed) remaining mask
        sub_orig = rm[y : y + h, x : x + w] > 0
        orig_ink = float(sub_orig.mean()) if sub_orig.size else 0.0
        if orig_ink < 0.42:
            continue
        cx = c.x0 + float(cents[i][0]) - pad
        cy = c.y0 + float(cents[i][1]) - pad
        if any(abs(cx - eh.cx) < 0.30 * sp and abs(cy - eh.cy) < 0.35 * sp for eh in existing):
            continue
        found.append(Head(cx, cy, c.x0 + x - pad, c.y0 + y - pad, c.x0 + x + w - pad, c.y0 + y + h - pad, orig_ink, False))
    return found


def _classify_chant_accidental(c: Comp, sp: float, holes: Optional[list[Head]]) -> Optional[str]:
    """Classify Gregorian chant flat (b) or natural (n), including compact GregorioTeX flats (h ~ 1.1*sp)."""
    if c.w > 0.90 * sp:
        return None
    acc = classify_accidental(c, sp)
    if acc not in ("b", "n"):
        # Compact Gregorian chant flat: tall left vertical stem + empty top-right + bowl at bottom-right
        if 1.00 * sp <= c.h <= 2.4 * sp and 0.38 * sp <= c.w <= 0.85 * sp:
            left_w = max(1, int(0.38 * c.w))
            left_run = max(longest_run(c.mask[:, x]) for x in range(left_w))
            top_r = c.mask[: max(1, int(0.42 * c.h)), left_w:]
            bot_r = c.mask[int(0.48 * c.h) :, left_w:]
            top_r_mean = float(top_r.mean()) if top_r.size else 1.0
            bot_r_mean = float(bot_r.mean()) if bot_r.size else 0.0
            if left_run >= 0.70 * c.h and top_r_mean <= 0.05 and 0.20 <= bot_r_mean <= 0.75:
                acc = "b"
        # Compact Gregorian chant natural: top-left ascending stem, bottom-right descending stem,
        # empty top-right & bottom-left quadrants, and middle crossbar box.
        if acc is None and 1.15 * sp <= c.h <= 2.6 * sp and 0.28 * sp <= c.w <= 0.85 * sp:
            fill = c.area / max(1, c.w * c.h)
            if 0.25 <= fill <= 0.68:
                lw = max(1, int(0.35 * c.w))
                rw = max(1, int(0.35 * c.w))
                th = max(2, int(0.22 * c.h))
                bh = max(2, int(0.22 * c.h))
                top_l = float(c.mask[:th, :lw].mean())
                top_r = float(c.mask[:th, lw:].mean()) if c.w > lw else 1.0
                bot_l = float(c.mask[-bh:, : c.w - rw].mean()) if c.w > rw else 1.0
                bot_r = float(c.mask[-bh:, -rw:].mean())
                left_run = max(longest_run(c.mask[: int(0.80 * c.h), x]) for x in range(lw))
                right_run = max(longest_run(c.mask[int(0.20 * c.h) :, x]) for x in range(c.w - rw, c.w))
                mid_box = c.mask[th : c.h - bh, :]
                mid_cov = float(mid_box.any(axis=0).mean()) if mid_box.size else 0.0
                if (
                    top_l >= 0.35
                    and top_r <= 0.08
                    and bot_r >= 0.35
                    and bot_l <= 0.08
                    and left_run >= 0.50 * c.h
                    and right_run >= 0.50 * c.h
                    and mid_cov >= 0.90
                ):
                    acc = "n"
    if acc not in ("b", "n"):
        return None
    if find_chant_heads(c, sp):
        return None
    if acc == "b":
        # Reject a solid-headed stem-up virga/punctum mistaken for a flat (a flat has a hollow bowl).
        bot_fill = float(c.mask[int(0.60 * c.h) :, :].mean())
        has_hole = bool(holes and any(c.x0 - 0.2 * sp <= h.cx <= c.x1 + 0.2 * sp and c.y0 <= h.cy <= c.y1 for h in holes))
        if not has_hole and bot_fill >= 0.78:
            return None
    return acc


def find_chant_heads(c: Comp, sp: float) -> list[tuple[Head, str]]:
    """Extract square or diamond chant noteheads from a component using square-kernel opening."""
    if is_diamond_head(c, sp):
        ink = float(c.area / (c.w * c.h))
        return [(Head(c.cx, c.cy, c.x0, c.y0, c.x1, c.y1, ink, False), "diamond")]

    pad = 4
    m = np.pad(c.mask.astype(np.uint8) * 255, pad)
    d = max(2, int(round(0.36 * sp)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
    # Complementary anchors give exact zero-shift opening for both even and odd kernel sizes
    eroded = cv2.erode(m, k, anchor=(d // 2, d // 2))
    opened = cv2.dilate(eroded, k, anchor=((d - 1) // 2, (d - 1) // 2))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=4)

    raw_heads: list[Head] = []
    podatus_pairs: list[tuple[Head, str]] = []
    ribbon_boxes: list[tuple[float, float, float, float]] = []
    used_staircase = False
    n_head_blobs = 0
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if 1.45 * sp <= h <= 3.0 * sp and 0.45 * sp <= w <= 1.5 * sp and a >= 0.7 * sp * sp:
            podatus_pairs.extend(_split_podatus_blob(c, x, y, w, h, m, pad, sp))
            n_head_blobs += 1
            continue
        if not (0.11 * sp * sp <= a <= 3.6 * sp * sp and 0.32 * sp <= w <= 3.6 * sp and 0.32 * sp <= h <= 1.8 * sp):
            continue
        stair = _split_staircase_blob(c, x, y, w, h, lab[y : y + h, x : x + w] == i, pad, sp, ribbon_boxes=ribbon_boxes)
        if stair is not None:
            raw_heads.extend(stair)
            used_staircase = True
            n_head_blobs += 1
            continue
        if not (a <= 2.2 * sp * sp and w <= 1.6 * sp and h <= 1.5 * sp):
            continue
        ink = float((m[lab == i] > 0).mean())
        raw_heads.append(Head(
            c.x0 + cents[i][0] - pad,
            c.y0 + cents[i][1] - pad,
            c.x0 + x - pad,
            c.y0 + y - pad,
            c.x0 + x + w - pad,
            c.y0 + y + h - pad,
            ink,
            False,
        ))
        n_head_blobs += 1

    # A 3-note porrectus has a wide continuous descending diagonal ribbon that _split_staircase_blob
    # can slice into 4+ fake puncta; prefer _detect_porrectus when <=2 blobs survived opening
    # (never override a 3+ discrete-head neume such as h.f!gwh!iv).
    if (len(raw_heads) + len(podatus_pairs) < 3) or (
        not podatus_pairs and used_staircase and n_head_blobs <= 2 and c.w <= 2.35 * sp
    ):
        porrectus = _detect_porrectus(c, sp)
        if porrectus is not None:
            return porrectus

    # Check for a descending porrectus ribbon left of detected right-side heads (e.g. 4-note porrectus flexus)
    # or a standalone 2-note descending diagonal ribbon when no square heads survived opening.
    ribbon_extracted = False
    if c.w >= 1.25 * sp and c.h >= 0.85 * sp:
        if raw_heads:
            min_hx = min(int(np.floor(h.x0 - c.x0)) for h in raw_heads)
            if min_hx >= int(0.95 * sp):
                ribbon = _extract_descending_ribbon(c, min_hx, sp)
                if ribbon is not None:
                    raw_heads.extend(h for h, _ in ribbon)
                    ribbon_boxes.append((c.x0, c.y0, c.x0 + min_hx, c.y1))
                    ribbon_extracted = True
        elif not podatus_pairs:
            ribbon = _extract_descending_ribbon(c, c.w, sp)
            if ribbon is not None:
                return ribbon

    # Recover any jagged quilisma noteheads eroded by the square opening (e.g. quilisma-pes);
    # mask out collapsed porrectus ribbon regions so the ribbon interior is never double-counted.
    if raw_heads and not ribbon_extracted and c.w >= 0.85 * sp:
        q_heads = _find_quilisma_heads(
            c, raw_heads + [h for h, _ in podatus_pairs], sp, exclude_boxes=ribbon_boxes or None
        )
        if q_heads:
            raw_heads.extend(q_heads)

    if podatus_pairs and not raw_heads:
        return podatus_pairs

    if podatus_pairs and raw_heads:
        # Preserve lower-before-upper order within each podatus pair while ordering left-to-right overall
        groups: list[tuple[float, list[tuple[Head, str]]]] = []
        for k_i in range(0, len(podatus_pairs), 2):
            pair = podatus_pairs[k_i : k_i + 2]
            groups.append((pair[0][0].cx, pair))
        for h in raw_heads:
            groups.append((h.cx, [(h, "neume")]))
        groups.sort(key=lambda g: g[0])
        return [item for _, grp in groups for item in grp]

    if len(raw_heads) == 1:
        h0 = raw_heads[0]
        liq = _find_liquescent_subhead(c, [h0], sp)
        if liq is not None:
            if liq.cy < h0.cy:
                return [(h0, "epiphonus"), (liq, "epiphonus")]
            return [(h0, "cephalicus"), (liq, "cephalicus")]
        kind = "virga" if c.h >= 1.4 * sp and c.w <= 1.5 * sp else "punctum"
        return [(h0, kind)]

    if len(raw_heads) == 2:
        h0, h1 = sorted(raw_heads, key=lambda h: (h.cx, -h.cy))
        # Strictly vertically aligned -> podatus (lower pitch first, then upper);
        # side-by-side upper-left to lower-right (~0.5*sp horizontal offset) is a clivis!
        # Note: a 1-step podatus (adjacent line/space) has |dy| ~ 0.50*sp.
        if abs(h0.cx - h1.cx) <= 0.28 * sp and abs(h0.cy - h1.cy) >= 0.35 * sp:
            lower, upper = (h0, h1) if h0.cy > h1.cy else (h1, h0)
            base_pair = [(lower, "podatus"), (upper, "podatus")]
        elif h0.cy < h1.cy and h0.cx < h1.cx:
            base_pair = [(h0, "clivis"), (h1, "clivis")]
        elif h0.cy > h1.cy and h0.cx < h1.cx:
            base_pair = [(h0, "podatus"), (h1, "podatus")]
        else:
            base_pair = [(h0, "punctum"), (h1, "punctum")]
        liq = _find_liquescent_subhead(c, [base_pair[0][0], base_pair[1][0]], sp)
        if liq is not None:
            # A trailing liquescent ornament on a 2-head neume (torculus/scandicus liquescens)
            # always sounds last (never swapped before its preceding upper head).
            return [base_pair[0], base_pair[1], (liq, "liquescent")]
        return base_pair

    if len(raw_heads) > 2:
        # Sort left-to-right; within a narrow vertical column (<= 0.28*sp) order lower pitch before upper (podatus/quilisma-pes)
        raw_heads.sort(key=lambda h: h.cx)
        ordered: list[Head] = []
        i = 0
        while i < len(raw_heads):
            j = i + 1
            while j < len(raw_heads) and raw_heads[j].cx - raw_heads[i].cx <= 0.28 * sp:
                j += 1
            col_grp = sorted(raw_heads[i:j], key=lambda h: -h.cy)
            ordered.extend(col_grp)
            i = j
        return [(h, "neume") for h in ordered]

    # Fallback for touching diamond heads (climacus) that erode under the square kernel
    if c.w >= 0.9 * sp and c.h >= 0.9 * sp:
        d_dia = max(2, int(round(0.26 * sp)))
        k_dia = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_dia, d_dia))
        dia_open = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_dia)
        nd, dlab, dstats, dcents = cv2.connectedComponentsWithStats(dia_open, connectivity=8)
        dia_heads: list[Head] = []
        for i in range(1, nd):
            x, y, w, h, a = (int(v) for v in dstats[i])
            if 0.08 * sp * sp <= a <= 1.2 * sp * sp and 0.28 * sp <= w <= 1.2 * sp and 0.28 * sp <= h <= 1.2 * sp:
                ink = float((m[dlab == i] > 0).mean())
                dia_heads.append(Head(
                    c.x0 + dcents[i][0] - pad,
                    c.y0 + dcents[i][1] - pad,
                    c.x0 + x - pad,
                    c.y0 + y - pad,
                    c.x0 + x + w - pad,
                    c.y0 + y + h - pad,
                    ink,
                    False,
                ))
        if len(dia_heads) >= 2:
            dia_heads.sort(key=lambda h: (h.cx, -h.cy))
            return [(h, "diamond") for h in dia_heads]

    return []


def is_custos(c: Comp, staff: Staff, sp: float, after_final_divisio: bool, is_last_on_staff: bool = True) -> bool:
    """Return True if component is a guide note (custos) at the right end of the staff."""
    if c.cx < staff.x1 - 3.5 * sp:
        return False
    if not (staff.top - 2.0 * sp <= c.cy <= staff.bottom + 2.0 * sp):
        return False
    if not is_last_on_staff or c.w > 0.90 * sp:
        return False
    if after_final_divisio:
        return True
    # Without a preceding finalis, only a stemmed guide note at the very right end of the staff is a custos
    if c.x1 >= staff.x1 - 1.2 * sp and c.h >= 0.85 * sp:
        return True
    return False


def analyze_chant_staff(staff: Staff, comps: list[Comp], ledgers: list[Ledger], page: int, system: int,
                        holes: Optional[list[Head]] = None) -> StaffResult:
    """Recognize Gregorian chant clefs, neumes, accidentals, mora dots, episemata, custos, and divisiones."""
    sp = staff.spacing
    res = StaffResult(staff, clef="c4", clef_confirmed=False, key_fifths=0)

    def diag(code: str, sev: str, msg: str, c: Optional[Comp] = None):
        src = Source(page, c.bbox if c else None, system, staff.index, c.id if c else None)
        res.diagnostics.append(Diagnostic(code, sev, msg, src))

    # 1. Header clef detection at the start of the staff
    header_used: set[int] = set()
    for idx, c in enumerate(comps):
        if c.x0 > staff.x0 + 5.0 * sp:
            break
        if c.x1 < staff.x0 - 0.5 * sp:
            continue
        fa = _try_split_fa_clef(comps, idx, staff, sp)
        if fa is not None:
            res.clef, used_idxs = fa
            res.clef_confirmed = True
            header_used.update(used_idxs)
            bx0 = min(comps[k].x0 for k in used_idxs)
            by0 = min(comps[k].y0 for k in used_idxs)
            bx1 = max(comps[k].x1 for k in used_idxs)
            by1 = max(comps[k].y1 for k in used_idxs)
            _mark(res, "clef", (bx0, by0, bx1, by1), res.clef)
            break
        clef = detect_chant_clef(c, staff, sp)
        if clef is not None:
            res.clef = clef
            res.clef_confirmed = True
            header_used.add(idx)
            _mark(res, "clef", c.bbox, clef)
            break
        trimmed = _trim_header_clef_candidate(c, sp)
        if trimmed is not None:
            clef = detect_chant_clef(trimmed, staff, sp)
            if clef is not None:
                res.clef = clef
                res.clef_confirmed = True
                header_used.add(idx)
                _mark(res, "clef", trimmed.bbox, clef)
                break
        split_do = _try_split_do_clef(comps, idx, staff, sp)
        if split_do is not None:
            res.clef, used_idxs = split_do
            res.clef_confirmed = True
            header_used.update(used_idxs)
            bx0 = min(comps[k].x0 for k in used_idxs)
            by0 = min(comps[k].y0 for k in used_idxs)
            bx1 = max(comps[k].x1 for k in used_idxs)
            by1 = max(comps[k].y1 for k in used_idxs)
            _mark(res, "clef", (bx0, by0, bx1, by1), res.clef)
            break

    # 2. Pre-scan divisiones and hollow square reciting tones
    divisio_map: dict[int, str] = {}
    hollow_sq_indices: set[int] = set()
    for idx, c in enumerate(comps):
        if idx in header_used:
            continue
        if staff.top - 1.5 * sp <= c.cy <= staff.bottom + 1.5 * sp and is_hollow_square(c, sp):
            hollow_sq_indices.add(idx)
            continue
        div = classify_divisio(c, staff, sp)
        if div is not None:
            divisio_map[idx] = div

    # Merge adjacent major barlines into finalis, and drop minor/minima pairs that are
    # actually the left/right vertical walls of a hollow breve/reciting tone (|□|).
    div_indices = sorted(divisio_map)
    merged_skip: set[int] = set()
    for a_idx, b_idx in zip(div_indices, div_indices[1:]):
        if a_idx in merged_skip:
            continue
        ca, cb = comps[a_idx], comps[b_idx]
        if divisio_map[a_idx] == "major" and divisio_map[b_idx] == "major":
            if cb.x0 - ca.x1 <= 1.2 * sp:
                divisio_map[a_idx] = "finalis"
                merged_skip.add(b_idx)
        elif divisio_map[a_idx] in ("minor", "minima") and divisio_map[b_idx] == divisio_map[a_idx]:
            if 0.4 * sp <= cb.x0 - ca.x1 <= 1.6 * sp and abs(ca.y0 - cb.y0) <= 0.3 * sp and abs(ca.y1 - cb.y1) <= 0.3 * sp:
                has_hole = bool(
                    holes and any(ca.x0 <= h.cx <= cb.x1 and ca.y0 - 0.3 * sp <= h.cy <= ca.y1 + 0.3 * sp for h in holes)
                )
                has_hsq = any(
                    ca.x0 <= comps[hi].cx <= cb.x1 and ca.y0 - 0.3 * sp <= comps[hi].cy <= ca.y1 + 0.3 * sp
                    for hi in hollow_sq_indices
                )
                if has_hole or has_hsq:
                    del divisio_map[a_idx]
                    del divisio_map[b_idx]
                    merged_skip.add(a_idx)
                    merged_skip.add(b_idx)

    last_finalis_x: Optional[float] = None
    for idx, div in divisio_map.items():
        if idx not in merged_skip and div == "finalis":
            last_finalis_x = max(last_finalis_x or -1e9, comps[idx].x1)

    # Pre-compute rightmost in-staff symbol x so is_custos never eats a real neume standing before the custos
    rightmost_in_staff_idx = -1
    for idx, c in enumerate(comps):
        if idx in header_used or idx in merged_skip or idx in divisio_map:
            continue
        if staff.top - 1.5 * sp <= c.cy <= staff.bottom + 1.5 * sp and c.w >= 0.15 * sp and c.h >= 0.35 * sp:
            if rightmost_in_staff_idx < 0 or c.x1 > comps[rightmost_in_staff_idx].x1:
                rightmost_in_staff_idx = idx
    header_x1 = max((comps[i].x1 for i in header_used), default=staff.x0)

    # 3. Main left-to-right pass
    dots: list[Comp] = []
    episemata: list[Comp] = []
    notes: list[Item] = []
    pending_acc: Optional[tuple[str, int, Comp]] = None
    consumed_mid: set[int] = set()

    for idx, c in enumerate(comps):
        if idx in header_used or idx in merged_skip or idx in consumed_mid:
            continue
        if c.x1 < staff.x0 - 0.3 * sp or (res.clef_confirmed and c.cx < header_x1 - 0.1 * sp):
            continue

        if idx in divisio_map:
            div = divisio_map[idx]
            res.items.append(Item("bar", c.cx, c.bbox, 0.9, c.id, bar_kind=div))
            _mark(res, "bar", c.bbox, div)
            pending_acc = None
            continue

        if idx in hollow_sq_indices:
            h_sq = Head(
                (c.x0 + c.x1 - 1) / 2.0,
                (c.y0 + c.y1 - 1) / 2.0,
                c.x0,
                c.y0,
                c.x1,
                c.y1,
                float(c.area / max(1, c.w * c.h)),
                False,
            )
            pos_pair = _staff_pos(staff, h_sq, ledgers, res)
            if pos_pair is not None:
                pos, pos_f = pos_pair
                conf = float(round(max(0.0, 1.0 - 2.0 * abs(pos_f - pos)), 3))
                it = Item(
                    "note",
                    h_sq.cx,
                    c.bbox,
                    conf,
                    c.id,
                    pos=pos,
                    duration=CHANT_MORA,
                    hollow=True,
                )
                res.items.append(it)
                notes.append(it)
                _mark(res, "note", it.bbox, f"tenor p={pos}")
            continue

        # Check mid-system clef change
        fa = _try_split_fa_clef(comps, idx, staff, sp)
        if fa is not None:
            clef_name, used_idxs = fa
            consumed_mid.update(used_idxs)
            bx0 = min(comps[k].x0 for k in used_idxs)
            by0 = min(comps[k].y0 for k in used_idxs)
            bx1 = max(comps[k].x1 for k in used_idxs)
            by1 = max(comps[k].y1 for k in used_idxs)
            res.items.append(Item("clef_change", c.cx, (bx0, by0, bx1, by1), 0.85, c.id, clef=clef_name))
            _mark(res, "clef", (bx0, by0, bx1, by1), clef_name)
            continue
        clef_name = detect_chant_clef(c, staff, sp)
        if clef_name is not None:
            res.items.append(Item("clef_change", c.cx, c.bbox, 0.85, c.id, clef=clef_name))
            _mark(res, "clef", c.bbox, clef_name)
            continue

        # Mora dot (small round dot; do not eat larger square punctums or sharp-tipped diminished diamonds)
        is_sharp_diamond = is_diamond_head(c, sp) and (
            c.area / max(1, c.w * c.h) <= 0.62 or c.w <= 0.34 * sp
        )
        if c.area <= 0.18 * sp * sp and _is_dot(c, sp) and not is_sharp_diamond:
            dots.append(c)
            continue

        # Horizontal episema
        if is_episema(c, sp):
            episemata.append(c)
            _mark(res, "episema", c.bbox, "episema")
            continue

        # Accidentals (flat / natural) — genuine chant accidentals are narrow and contain no solid square noteheads.
        acc = _classify_chant_accidental(c, sp, holes)
        if acc in ("b", "n"):
            acc_pos = int(round(staff.position(c.cy)))
            if acc == "b":
                # Center of the flat's bowl lies in the right half of its mask (the left is the tall ascending stem).
                bowl_ys = np.nonzero(c.mask[:, max(1, int(0.45 * c.w)) :])[0]
                bowl_cy = c.y0 + (float(bowl_ys.mean()) if len(bowl_ys) else 0.72 * c.h)
                acc_pos = int(round(staff.position(bowl_cy)))
                # A flat standing directly after the header clef (e.g. cb3 / cb4) acts as a staff key flat on B.
                if not notes and res.clef_confirmed and c.x0 <= header_x1 + 1.4 * sp:
                    res.key_fifths = -1
                    _mark(res, "acc", c.bbox, "key b")
                    continue
            pending_acc = (acc, acc_pos, c)
            _mark(res, "acc", c.bbox, acc)
            continue

        # Custos at right end of staff
        after_div = last_finalis_x is not None and c.x0 > last_finalis_x
        if is_custos(c, staff, sp, after_div, is_last_on_staff=(idx == rightmost_in_staff_idx)):
            _mark(res, "custos", c.bbox, "custos")
            continue

        # Noteheads / neumes
        heads = find_chant_heads(c, sp)
        if not heads:
            continue

        prev_x = -1e9
        for h, kind in heads:
            pos_pair = _staff_pos(staff, h, ledgers, res)
            if pos_pair is None:
                continue
            pos, pos_f = pos_pair
            conf = float(round(max(0.0, 1.0 - 2.0 * abs(pos_f - pos)), 3))
            acc_for_note = None
            if pending_acc is not None and pos == pending_acc[1]:
                acc_for_note = pending_acc[0]
                pending_acc = None
            # Preserve within-component pitch ordering (e.g. lower-before-upper podatus / quilisma-pes)
            # even when the upper head's centroid lies fractionally left of the lower head.
            item_x = max(h.cx, prev_x + 1e-3)
            prev_x = item_x
            it = Item(
                "note",
                item_x,
                (int(h.x0), int(h.y0), int(h.x1), int(h.y1)),
                conf,
                c.id,
                pos=pos,
                duration=CHANT_PULSE,
                accidental=acc_for_note,
            )
            res.items.append(it)
            notes.append(it)
            _mark(res, "note", it.bbox, f"{kind} p={pos}")

    # 4. Attach mora dots (double duration to 1/4)
    for d in dots:
        target = _note_for_dot(notes, d, sp)
        if target is not None:
            target.dots += 1
            target.duration = CHANT_MORA
            _mark(res, "dot", d.bbox, "mora")

    # 5. Hollow square reciting tones (tenor / tuba) from enclosed white regions
    if holes:
        header_x1 = max((comps[i].x1 for i in header_used), default=staff.x0)
        div_boxes = [comps[i].bbox for i in divisio_map if i not in merged_skip]
        for h in holes:
            if h.half:
                continue
            if not (staff.top - 1.5 * sp <= h.cy <= staff.bottom + 1.5 * sp):
                continue
            if h.cx <= header_x1 + 0.3 * sp:
                continue
            if any(bx0 - 0.3 * sp <= h.cx <= bx1 + 0.3 * sp for bx0, _by0, bx1, _by1 in div_boxes):
                continue
            if any(abs(n.x - h.cx) < 0.7 * sp and abs(n.bbox[1] + n.bbox[3] - 2 * h.cy) < 1.4 * sp for n in notes):
                continue
            pos_pair = _staff_pos(staff, h, ledgers, res)
            if pos_pair is None:
                continue
            pos, pos_f = pos_pair
            conf = float(round(max(0.0, 1.0 - 2.0 * abs(pos_f - pos)), 3))
            it = Item(
                "note",
                h.cx,
                (int(h.x0), int(h.y0), int(h.x1), int(h.y1)),
                conf,
                -1,
                pos=pos,
                duration=CHANT_MORA,
                hollow=True,
            )
            res.items.append(it)
            notes.append(it)
            _mark(res, "note", it.bbox, f"tenor p={pos}")

    res.items.sort(key=lambda it: it.x)
    if not res.items:
        diag("EMPTY_STAFF", "info", "no chant symbols recognised on this staff")
    return res
