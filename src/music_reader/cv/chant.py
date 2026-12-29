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


def _snap_line_number(staff: Staff, y: float) -> int:
    """Return 1-based line number from bottom (1..n_lines) nearest to y."""
    pos = int(round(staff.position(y)))
    even = max(0, min(2 * (len(staff.lines) - 1), 2 * round(pos / 2)))
    return even // 2 + 1


def detect_chant_clef(c: Comp, staff: Staff, sp: float) -> Optional[str]:
    """Detect a Gregorian Do (c1-c4) or Fa (f1-f4) clef from a single component."""
    if not (0.45 * sp <= c.w <= 2.5 * sp and 1.0 * sp <= c.h <= 2.8 * sp):
        return None
    if c.y0 > staff.bottom + 0.8 * sp or c.y1 < staff.top - 0.8 * sp:
        return None

    # Fa clef (merged): wider component with left head/stem + two right squares/dots
    if c.w >= 1.15 * sp:
        mid_x = max(1, int(0.45 * c.w))
        left = c.mask[:, :mid_x]
        right = c.mask[:, mid_x:]
        if left.any() and right.any():
            h3 = max(1, int(0.35 * c.h))
            h6 = min(c.h - 1, int(0.65 * c.h))
            top_r = float(right[:h3, :].mean())
            mid_r = float(right[h3:h6, :].mean()) if h6 > h3 else 0.0
            bot_r = float(right[h6:, :].mean())
            if top_r >= 0.20 and bot_r >= 0.20 and mid_r <= 0.45 * min(top_r, bot_r):
                ys = np.nonzero(left)[0]
                left_cy = c.y0 + float(ys.mean())
                return f"f{_snap_line_number(staff, left_cy)}"

    # Do clef: left vertical spine + top-right and bottom-right arms, hollow middle-right
    left_w = max(1, int(0.42 * c.w))
    spine_run = max(longest_run(c.mask[:, x]) for x in range(left_w))
    left_cov = float(c.mask[:, :left_w].any(axis=1).mean())
    if (spine_run >= 0.65 * c.h or (spine_run >= 0.50 * c.h and left_cov >= 0.80)) and c.w <= 1.6 * sp:
        h3 = max(1, int(0.35 * c.h))
        h6 = min(c.h - 1, int(0.65 * c.h))
        rx = max(1, int(0.38 * c.w))
        top_r = float(c.mask[:h3, rx:].mean())
        mid_r = float(c.mask[h3:h6, rx:].mean()) if h6 > h3 else 0.0
        bot_r = float(c.mask[h6:, rx:].mean())
        if top_r >= 0.22 and bot_r >= 0.22 and mid_r <= 0.45 * min(top_r, bot_r):
            return f"c{_snap_line_number(staff, c.cy)}"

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
        if left_cov >= 0.65 and top_r >= 0.30 and bot_r >= 0.30 and mid_r <= 0.35 * min(top_r, bot_r):
            return f"c{_snap_line_number(staff, merged.cy)}", [idx, j]
    return None


def _try_split_fa_clef(comps: list[Comp], idx: int, staff: Staff, sp: float) -> Optional[tuple[str, int]]:
    """Detect a Fa clef split into a left punctum/virga and a right C-clef or two dots."""
    c0 = comps[idx]
    if not (0.4 * sp <= c0.w <= 1.2 * sp and 0.4 * sp <= c0.h <= 3.0 * sp):
        return None
    if c0.y0 > staff.bottom + 0.8 * sp or c0.y1 < staff.top - 0.8 * sp:
        return None
    # When the left part has a descending stem (e.g. f3 clef), the square head sits at its top.
    head_cy = c0.y0 + 0.45 * sp if c0.h > 1.6 * sp else c0.cy
    # Case 1: punctum + C-clef (or two merged vertical squares) immediately to its right
    if idx + 1 < len(comps):
        c1 = comps[idx + 1]
        if 0 <= c1.x0 - c0.x1 <= 0.8 * sp and abs(c1.cy - head_cy) <= 0.6 * sp:
            clef1 = detect_chant_clef(c1, staff, sp)
            if clef1 and clef1.startswith("c"):
                return f"f{_snap_line_number(staff, head_cy)}", 2
            if 0.4 * sp <= c1.w <= 0.75 * sp and 1.1 * sp <= c1.h <= 2.5 * sp:
                h3, h6 = max(1, int(0.42 * c1.h)), min(c1.h - 1, int(0.58 * c1.h))
                top_r = float(c1.mask[:h3, :].mean())
                mid_r = float(c1.mask[h3:h6, :].mean()) if h6 > h3 else 0.0
                bot_r = float(c1.mask[h6:, :].mean())
                if top_r >= 0.25 and bot_r >= 0.25 and mid_r <= 0.15 * min(top_r, bot_r):
                    return f"f{_snap_line_number(staff, head_cy)}", 2
    # Case 2: punctum + two vertically stacked dots/squares to its right
    if idx + 2 < len(comps):
        c1, c2 = comps[idx + 1], comps[idx + 2]
        if (
            0 <= c1.x0 - c0.x1 <= 0.8 * sp
            and 0 <= c2.x0 - c0.x1 <= 0.8 * sp
            and abs(c1.cx - c2.cx) <= 0.5 * sp
            and abs(c1.cy - c2.cy) >= 0.7 * sp
            and abs((c1.cy + c2.cy) / 2 - head_cy) <= 0.6 * sp
            and max(c1.w, c2.w) <= 0.95 * sp
            and max(c1.h, c2.h) <= 0.95 * sp
        ):
            return f"f{_snap_line_number(staff, head_cy)}", 3
    return None


def classify_divisio(c: Comp, staff: Staff, sp: float) -> Optional[str]:
    """Classify a vertical barline on a 4-line chant staff into minima, minor, major, or finalis."""
    if c.w > 1.6 * sp or c.h < 0.65 * sp:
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
    if 0.60 * sp <= c.h <= 1.65 * sp and abs(c.cy - staff.top) <= 0.75 * sp:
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
    """Rotated-square punctum inclinatum (diamond) head."""
    if not (0.45 * sp <= c.w <= 1.35 * sp and 0.45 * sp <= c.h <= 1.35 * sp):
        return False
    if not (0.65 <= c.w / c.h <= 1.50):
        return False
    extent = c.area / (c.w * c.h)
    if not (0.38 <= extent <= 0.68):
        return False
    # Check that corners are largely empty while center is filled
    ch, cw = c.h, c.w
    cy0, cy1 = max(0, ch // 4), min(ch, 3 * ch // 4 + 1)
    cx0, cx1 = max(0, cw // 4), min(cw, 3 * cw // 4 + 1)
    center_fill = float(c.mask[cy0:cy1, cx0:cx1].mean()) if cy1 > cy0 and cx1 > cx0 else 0.0
    return center_fill >= 0.75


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


def _detect_porrectus(c: Comp, sp: float) -> Optional[list[tuple[Head, str]]]:
    """Detect a 3-note porrectus (high -> low -> high) with a thick diagonal descending stroke."""
    if not (1.3 * sp <= c.w <= 4.0 * sp and 0.9 * sp <= c.h <= 3.5 * sp):
        return None
    m = c.mask
    # Sample left, middle-valley, and right third columns for vertical ink centroids
    x_l = max(0, min(c.w - 1, int(round(0.22 * c.w))))
    x_m = max(0, min(c.w - 1, int(round(0.55 * c.w))))
    x_r = max(0, min(c.w - 1, int(round(0.82 * c.w))))
    ys_l = np.nonzero(m[:, x_l])[0]
    ys_m = np.nonzero(m[:, x_m])[0]
    ys_r = np.nonzero(m[:, x_r])[0]
    if len(ys_l) < max(2, int(0.3 * sp)) or len(ys_m) < max(2, int(0.3 * sp)) or len(ys_r) < max(2, int(0.3 * sp)):
        return None
    yl = float(ys_l.mean())
    ym = float(ys_m.mean())
    yr = float(ys_r.mean())
    # Must descend significantly from left to middle, then ascend to right
    if ym - yl < 0.45 * sp or ym - yr < 0.40 * sp:
        return None
    r = 0.35 * sp
    return [
        (Head(c.x0 + x_l, c.y0 + yl, c.x0 + x_l - r, c.y0 + yl - r, c.x0 + x_l + r, c.y0 + yl + r, 0.85, False), "porrectus"),
        (Head(c.x0 + x_m, c.y0 + ym, c.x0 + x_m - r, c.y0 + ym - r, c.x0 + x_m + r, c.y0 + ym + r, 0.85, False), "porrectus"),
        (Head(c.x0 + x_r, c.y0 + yr, c.x0 + x_r - r, c.y0 + yr - r, c.x0 + x_r + r, c.y0 + yr + r, 0.85, False), "porrectus"),
    ]


def find_chant_heads(c: Comp, sp: float) -> list[tuple[Head, str]]:
    """Extract square or diamond chant noteheads from a component using square-kernel opening."""
    if is_diamond_head(c, sp):
        ink = float(c.area / (c.w * c.h))
        return [(Head(c.cx, c.cy, c.x0, c.y0, c.x1, c.y1, ink, False), "diamond")]

    pad = 4
    m = np.pad(c.mask.astype(np.uint8) * 255, pad)
    d = max(2, int(round(0.36 * sp)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)

    raw_heads: list[Head] = []
    podatus_pairs: list[tuple[Head, str]] = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if 1.45 * sp <= h <= 3.0 * sp and 0.45 * sp <= w <= 1.5 * sp and a >= 0.7 * sp * sp:
            podatus_pairs.extend(_split_podatus_blob(c, x, y, w, h, m, pad, sp))
            continue
        if not (0.11 * sp * sp <= a <= 2.2 * sp * sp and 0.32 * sp <= w <= 1.6 * sp and 0.32 * sp <= h <= 1.5 * sp):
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

    if len(raw_heads) < 3:
        porrectus = _detect_porrectus(c, sp)
        if porrectus is not None:
            return porrectus

    if podatus_pairs and not raw_heads:
        return podatus_pairs

    if len(raw_heads) == 1:
        h0 = raw_heads[0]
        kind = "virga" if c.h >= 1.4 * sp and c.w <= 1.5 * sp else "punctum"
        return [(h0, kind)]

    if len(raw_heads) == 2:
        h0, h1 = sorted(raw_heads, key=lambda h: (h.cx, -h.cy))
        # Vertically aligned -> podatus (lower pitch first, then upper)
        if abs(h0.cx - h1.cx) <= 0.65 * sp and abs(h0.cy - h1.cy) >= 0.65 * sp:
            lower, upper = (h0, h1) if h0.cy > h1.cy else (h1, h0)
            return [(lower, "podatus"), (upper, "podatus")]
        # Upper-left to lower-right -> clivis (upper pitch first, then lower)
        if h0.cy < h1.cy and h0.cx < h1.cx:
            return [(h0, "clivis"), (h1, "clivis")]
        # Lower-left to upper-right -> podatus
        if h0.cy > h1.cy and h0.cx < h1.cx:
            return [(h0, "podatus"), (h1, "podatus")]
        return [(h0, "punctum"), (h1, "punctum")]

    if len(raw_heads) > 2:
        raw_heads.sort(key=lambda h: (h.cx, -h.cy))
        return [(h, "neume") for h in raw_heads]

    if podatus_pairs:
        return podatus_pairs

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


def is_custos(c: Comp, staff: Staff, sp: float, after_final_divisio: bool) -> bool:
    """Return True if component is a guide note (custos) at the right end of the staff."""
    if c.cx < staff.x1 - 3.5 * sp:
        return False
    if after_final_divisio:
        return True
    # Near the very end of the staff with a custos-like tail or small head
    if c.cx >= staff.x1 - 2.0 * sp and (c.h >= 1.15 * sp and c.w <= 1.2 * sp) and c.x1 >= staff.x1 - 1.5 * sp:
        return True
    return False


def analyze_chant_staff(staff: Staff, comps: list[Comp], ledgers: list[Ledger], page: int, system: int,
                        holes: Optional[list[Head]] = None) -> StaffResult:
    """Recognize Gregorian chant clefs, neumes, accidentals, mora dots, episemata, custos, and divisiones."""
    sp = staff.spacing
    res = StaffResult(staff, clef="c4", clef_confirmed=False)

    def diag(code: str, sev: str, msg: str, c: Optional[Comp] = None):
        src = Source(page, c.bbox if c else None, system, staff.index, c.id if c else None)
        res.diagnostics.append(Diagnostic(code, sev, msg, src))

    # 1. Header clef detection at the start of the staff
    header_used: set[int] = set()
    for idx, c in enumerate(comps):
        if c.x0 > staff.x0 + 5.0 * sp:
            break
        fa = _try_split_fa_clef(comps, idx, staff, sp)
        if fa is not None:
            res.clef, count = fa
            res.clef_confirmed = True
            for k in range(idx, idx + count):
                header_used.add(k)
            _mark(res, "clef", comps[idx].bbox, res.clef)
            break
        clef = detect_chant_clef(c, staff, sp)
        if clef is not None:
            res.clef = clef
            res.clef_confirmed = True
            header_used.add(idx)
            _mark(res, "clef", c.bbox, clef)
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

    # 2. Pre-scan divisiones to locate any final/major divisio before a trailing custos
    divisio_map: dict[int, str] = {}
    last_major_x: Optional[float] = None
    for idx, c in enumerate(comps):
        if idx in header_used:
            continue
        div = classify_divisio(c, staff, sp)
        if div is not None:
            divisio_map[idx] = div
            if div in ("major", "finalis"):
                last_major_x = max(last_major_x or -1e9, c.x1)

    # Merge adjacent major barlines into finalis, and drop minor-divisio pairs that are
    # actually the left/right vertical walls of a hollow reciting tone.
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
        elif divisio_map[a_idx] == "minor" and divisio_map[b_idx] == "minor":
            if (0.4 * sp <= cb.x0 - ca.x1 <= 1.3 * sp
                    and abs(ca.y0 - cb.y0) <= 0.3 * sp and abs(ca.y1 - cb.y1) <= 0.3 * sp
                    and holes and any(ca.x0 <= h.cx <= cb.x1 and ca.y0 - 0.3 * sp <= h.cy <= ca.y1 + 0.3 * sp for h in holes)):
                del divisio_map[a_idx]
                del divisio_map[b_idx]
                merged_skip.add(a_idx)
                merged_skip.add(b_idx)

    # 3. Main left-to-right pass
    dots: list[Comp] = []
    episemata: list[Comp] = []
    notes: list[Item] = []
    pending_acc: Optional[tuple[str, int, Comp]] = None
    skip_until = -1

    for idx, c in enumerate(comps):
        if idx in header_used or idx in merged_skip or idx <= skip_until:
            continue

        if idx in divisio_map:
            div = divisio_map[idx]
            res.items.append(Item("bar", c.cx, c.bbox, 0.9, c.id, bar_kind=div))
            _mark(res, "bar", c.bbox, div)
            pending_acc = None
            continue

        # Check mid-system clef change
        fa = _try_split_fa_clef(comps, idx, staff, sp)
        if fa is not None:
            clef_name, count = fa
            skip_until = idx + count - 1
            res.items.append(Item("clef_change", c.cx, c.bbox, 0.85, c.id, clef=clef_name))
            _mark(res, "clef", c.bbox, clef_name)
            continue
        clef_name = detect_chant_clef(c, staff, sp)
        if clef_name is not None:
            res.items.append(Item("clef_change", c.cx, c.bbox, 0.85, c.id, clef=clef_name))
            _mark(res, "clef", c.bbox, clef_name)
            continue

        # Mora dot (small round dot; do not eat larger square punctums)
        if c.area <= 0.18 * sp * sp and _is_dot(c, sp):
            dots.append(c)
            continue

        # Horizontal episema
        if is_episema(c, sp):
            episemata.append(c)
            _mark(res, "episema", c.bbox, "episema")
            continue

        # Accidentals (flat / natural)
        acc = classify_accidental(c, sp)
        if acc == "b":
            # Reject a solid-headed virga/stem-up punctum mistaken for a flat (a flat has a hollow bowl).
            bot_fill = float(c.mask[int(0.60 * c.h) :, :].mean())
            has_hole = bool(holes and any(c.x0 - 0.2 * sp <= h.cx <= c.x1 + 0.2 * sp and c.y0 <= h.cy <= c.y1 for h in holes))
            if not has_hole and bot_fill >= 0.65:
                acc = None
        if acc in ("b", "n"):
            acc_pos = int(round(staff.position(c.cy)))
            if acc == "b":
                # Bowl of flat sits near bottom-center of component
                acc_pos = int(round(staff.position(c.y0 + 0.68 * c.h)))
            pending_acc = (acc, acc_pos, c)
            _mark(res, "acc", c.bbox, acc)
            continue

        # Custos at right end of staff
        after_div = last_major_x is not None and c.x0 > last_major_x
        if is_custos(c, staff, sp, after_div):
            _mark(res, "custos", c.bbox, "custos")
            continue

        # Noteheads / neumes
        heads = find_chant_heads(c, sp)
        if not heads:
            continue

        for h, kind in heads:
            pos_pair = _staff_pos(staff, h, ledgers, res)
            if pos_pair is None:
                continue
            pos, _pos_f = pos_pair
            acc_for_note = None
            if pending_acc is not None and (abs(pending_acc[1] - pos) <= 1 or c.x0 - pending_acc[2].x1 <= 2.5 * sp):
                acc_for_note = pending_acc[0]
                pending_acc = None
            it = Item(
                "note",
                h.cx,
                (int(h.x0), int(h.y0), int(h.x1), int(h.y1)),
                0.85,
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
            pos, _ = pos_pair
            it = Item(
                "note",
                h.cx,
                (int(h.x0), int(h.y0), int(h.x1), int(h.y1)),
                0.85,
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
