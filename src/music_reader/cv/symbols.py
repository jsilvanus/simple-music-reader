"""Symbol recognition on a staff-line-free image, in units of the staff spacing."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import cv2
import numpy as np

from ..ir import Diagnostic, Source
from . import digits as cvdigits
from .staff import Ledger, Staff

BASE_TREBLE = 4 * 7 + 2  # E4: bottom line of a treble staff, as a diatonic number
BASE_BASS = 2 * 7 + 4  # G2


@dataclass
class Comp:
    id: int
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int
    area: int
    mask: np.ndarray  # bool crop

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def h(self):
        return self.y1 - self.y0

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def bbox(self):
        return (self.x0, self.y0, self.x1, self.y1)


def extract_components(res: np.ndarray, sp: float) -> list[Comp]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(res, connectivity=8)
    min_area = max(4, int(0.08 * sp * sp))
    comps: list[Comp] = []
    next_id = n + 1
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < min_area:
            continue
        mask = lab[y : y + h, x : x + w] == i
        # A grand-staff barline (spanning >= 11*sp continuously across treble + bass staves)
        # can touch a tie/slur/notehead and merge into a wide component. Peel the thin vertical
        # barline columns cleanly so both staves receive the barline and the touched symbol stays intact.
        if h >= 11.0 * sp and w > 0.5 * sp:
            runs = np.array([longest_run(mask[:, col]) for col in range(w)])
            bar_cols = (runs >= 0.92 * h) | (runs >= 10.5 * sp)
            if bar_cols.any():
                bar_spans: list[tuple[int, int]] = []
                col = 0
                while col < w:
                    if bar_cols[col]:
                        c0 = col
                        while col < w and bar_cols[col]:
                            col += 1
                        if col - c0 <= max(3, int(round(0.45 * sp))):
                            bar_spans.append((c0, col))
                    else:
                        col += 1
                if bar_spans:
                    rem = mask.copy()
                    for c0, c1 in bar_spans:
                        # Trim barline vertically to its actual continuous run so slurs/stems extending
                        # above or below the barline remain intact in `rem`.
                        r0_best, r1_best = 0, h - 1
                        best_len = 0
                        for col_i in range(c0, c1):
                            for ra, rb in _runs(mask[:, col_i]):
                                if rb - ra + 1 > best_len:
                                    best_len = rb - ra + 1
                                    r0_best, r1_best = int(ra), int(rb)
                        sub = mask[r0_best : r1_best + 1, c0:c1]
                        ba = int(sub.sum())
                        if ba >= min_area:
                            comps.append(Comp(next_id, x + c0, y + r0_best, x + c1, y + r1_best + 1, ba, sub.copy()))
                            next_id += 1
                        rem[r0_best : r1_best + 1, max(0, c0 - 1) : min(w, c1 + 1)] = False
                    rn, rlab, rstats, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), connectivity=8)
                    for ri in range(1, rn):
                        rx, ry, rw, rh, ra = (int(v) for v in rstats[ri])
                        if ra < min_area:
                            continue
                        comps.append(
                            Comp(next_id, x + rx, y + ry, x + rx + rw, y + ry + rh, ra, rlab[ry : ry + rh, rx : rx + rw] == ri)
                        )
                        next_id += 1
                    continue
        comps.append(Comp(i, x, y, x + w, y + h, a, mask))
    comps.sort(key=lambda c: c.x0)
    return comps


@dataclass
class Head:
    cx: float  # page coordinates
    cy: float
    x0: float
    y0: float
    x1: float
    y1: float
    ink: float  # fraction of the head blob that is ink: ~1 filled, ~0.6 hollow
    hollow: bool = False
    half: bool = False


def find_heads(c: Comp, sp: float) -> list[Head]:
    if c.area / (c.w * c.h) >= 0.93 and c.w / c.h >= 1.5 and c.h <= 0.9 * sp:
        return []  # a solid bar: half or whole rest
    pad = 4
    m = np.pad(c.mask.astype(np.uint8) * 255, pad)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled = m.copy()
    if hier is not None:
        for i, cnt in enumerate(cnts):
            if hier[0][i][3] != -1 and cv2.contourArea(cnt) <= 0.8 * sp * sp:
                cv2.drawContours(filled, [cnt], -1, 255, -1)
    d = max(3, int(round(0.62 * sp)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    heads = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if 1.7 * sp < h <= 2.7 * sp and 0.7 * sp <= w <= 1.7 * sp and 1.0 * sp * sp <= a <= 4.2 * sp * sp:
            # two heads one above the other (a third in two voices on one stem column): split the blob in two
            hh = 0.92 * sp
            for top in (True, False):
                ya, yb = (y, int(y + hh)) if top else (int(y + h - hh), y + h)
                box = m[ya:yb, x : x + w] > 0
                inside = np.zeros(box.shape, np.uint8)  # ink is judged inside the ellipse of the head, not in the box corners
                cv2.ellipse(inside, (box.shape[1] // 2, box.shape[0] // 2), (max(1, box.shape[1] // 2 - 1), max(1, box.shape[0] // 2 - 1)), 0, 0, 360, 1, -1)
                ink = float(box[inside > 0].mean()) if inside.any() else 0.0
                heads.append(Head(c.x0 + x + w / 2 - pad, c.y0 + (ya + yb) / 2 - pad, c.x0 + x - pad, c.y0 + ya - pad,
                                  c.x0 + x + w - pad, c.y0 + yb - pad, ink, ink < 0.8))
            continue
        if (c.h >= 2.8 * sp and 1.75 * sp < w <= 2.8 * sp
                and 0.95 * sp <= h <= 2.2 * sp and 1.1 * sp * sp <= a <= 4.5 * sp * sp):
            # two heads side-by-side (a harmonic second in two voices touching across a shared stem): split left/right
            region_mask = lab == i
            ww = max(3, int(round(0.95 * sp)))
            pair: list[Head] = []
            for left in (True, False):
                xa, xb = (x, min(x + w, x + ww)) if left else (max(x, x + w - ww), x + w)
                sub_reg = region_mask[y : y + h, xa:xb]
                ys_sub = np.nonzero(sub_reg.any(axis=1))[0]
                if not len(ys_sub):
                    continue
                ya, yb = y + int(ys_sub[0]), y + int(ys_sub[-1]) + 1
                if not (0.60 * sp <= yb - ya <= 1.65 * sp):
                    continue
                box = m[ya:yb, xa:xb] > 0
                inside = np.zeros(box.shape, np.uint8)
                cv2.ellipse(inside, (box.shape[1] // 2, box.shape[0] // 2),
                            (max(1, box.shape[1] // 2 - 1), max(1, box.shape[0] // 2 - 1)), 0, 0, 360, 1, -1)
                ink = float(box[inside > 0].mean()) if inside.any() else 0.0
                if ink < 0.40:
                    continue
                cy_sub = y + float(np.nonzero(sub_reg)[0].mean())
                pair.append(Head(c.x0 + (xa + xb) / 2 - pad, c.y0 + cy_sub - pad,
                                 c.x0 + xa - pad, c.y0 + ya - pad, c.x0 + xb - pad, c.y0 + yb - pad, ink, ink < 0.72))
            if len(pair) == 2 and abs(pair[0].cy - pair[1].cy) >= 0.25 * sp:
                heads.extend(pair)
                continue
        if not (0.45 * sp * sp <= a <= 2.4 * sp * sp and 0.70 * sp <= w <= 2.0 * sp and 0.70 * sp <= h <= 1.7 * sp):
            continue
        region = (lab == i).astype(np.uint8)
        solid_head = w >= 0.95 * sp and h <= 1.45 * w and a / (w * h) >= 0.65
        if not solid_head and not _head_like_orientation(region):
            continue  # e.g. a steep flag stroke
        ink = float((m[lab == i] > 0).mean())
        if ink >= 0.8 and h < 0.90 * sp and int((m[y : y + h, x : x + w] > 0).sum(axis=0).max()) < 0.72 * sp:
            continue  # slanted beam segment mistaken for a small filled head
        heads.append(Head(c.x0 + cents[i][0] - pad, c.y0 + cents[i][1] - pad, c.x0 + x - pad, c.y0 + y - pad,
                          c.x0 + x + w - pad, c.y0 + y + h - pad, ink, ink < 0.8))
    return heads


def _head_like_orientation(region: np.ndarray) -> bool:
    """Note heads are round or elongated along (roughly) the horizontal; steep elongated blobs are not heads."""
    mo = cv2.moments(region, binaryImage=True)
    if mo["m00"] == 0:
        return False
    mu20, mu02, mu11 = mo["mu20"] / mo["m00"], mo["mu02"] / mo["m00"], mo["mu11"] / mo["m00"]
    common = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4 * mu11**2))
    l1, l2 = (mu20 + mu02 + common) / 2, (mu20 + mu02 - common) / 2
    if l2 <= 0 or np.sqrt(l1 / l2) <= 1.4:
        return True
    theta = 0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02))
    return abs(theta) <= 55.0


def _solidity(region: np.ndarray) -> float:
    cnts, _ = cv2.findContours(np.pad(region.astype(np.uint8), 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(cnt))
    return float(cv2.contourArea(cnt) / hull) if hull > 0 else 0.0


def find_holes(bw: np.ndarray, sp: float, half_out: Optional[list[Head]] = None) -> list[Head]:
    """Hollow note heads found as small enclosed white regions of the page *with* staff lines in place.

    A hollow head sitting between two lines is tangent to both, so removing the lines breaks its ring;
    the white inside survives, which is why heads are also searched for this way. For a hollow head
    sitting ON a line, the line cuts its hole in two; the two halves are merged across the line.
    """
    n, lab, stats, cents = cv2.connectedComponentsWithStats(255 - bw, connectivity=4)
    out = []
    small_split = []
    pad_x, pad_y = 0.25 * sp, 0.2 * sp
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if 0.2 * sp * sp <= a <= 0.9 * sp * sp and 0.5 * sp <= w <= 1.3 * sp and h <= 1.22 * w:
            fill = a / (w * h)
            if 0.25 * sp <= h <= 0.8 * sp and 0.42 <= fill <= 1.0 and _solidity(lab[y : y + h, x : x + w] == i) >= 0.85:
                out.append(Head(float(cents[i][0]), float(cents[i][1]), x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y, 0.6, True))
                continue
            # Whole notes and tilted LilyPond/Emmentaler half notes sitting in a space can have a taller
            # oval hole (0.80..0.90 sp) with diagonal fill ~0.42..0.88, whereas rectangular pockets
            # between staff lines and vertical strokes have fill >= 0.90 or h > 1.22*w.
            if (0.8 * sp < h <= 0.90 * sp and 0.50 * sp <= w <= 1.25 * sp
                    and 0.42 <= fill <= 0.88 and _solidity(lab[y : y + h, x : x + w] == i) >= 0.85):
                out.append(Head(float(cents[i][0]), float(cents[i][1]), x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y, 0.6, True))
                continue
        # Split half-hole cut by a staff line
        if 0.015 * sp * sp <= a <= 0.5 * sp * sp and 0.15 * sp <= w <= 1.3 * sp and h <= 0.6 * sp:
            small_split.append((x, y, w, h, a, float(cents[i][0]), float(cents[i][1])))

    # Pair up split half-holes across staff lines. Also allow a small hole already in `out`
    # (e.g. a tilted LilyPond half note sitting on a staff line where one side of the line is
    # >= 0.20*sp^2 and the other side is in `small_split`) to merge with its opposite half so
    # the combined hole's centroid lands squarely on the staff line instead of half a space off.
    used: set[int] = set()
    used_out: set[int] = set()
    out_raw: list[tuple[int, int, int, int, int, float, float]] = []
    # Reconstruct raw hole tuples for small entries in `out` that could be one half of a line-split hole
    for oi, oh in enumerate(out):
        rw = oh.x1 - oh.x0 - 2 * pad_x
        rh = oh.y1 - oh.y0 - 2 * pad_y
        if rh <= 0.58 * sp and rw <= 1.25 * sp:
            out_raw.append((oi, int(round(oh.x0 + pad_x)), int(round(oh.y0 + pad_y)), int(round(rw)), int(round(rh)), oh.cx, oh.cy))
    for oi, ox, oy, ow, oh_h, ocx, ocy in out_raw:
        for k, h2 in enumerate(small_split):
            if k in used:
                continue
            if abs(ocx - h2[5]) > 0.65 * sp:
                continue
            top_y0, top_y1, bot_y0, bot_y1 = (oy, oy + oh_h, h2[1], h2[1] + h2[3]) if oy < h2[1] else (h2[1], h2[1] + h2[3], oy, oy + oh_h)
            gap = bot_y0 - top_y1
            if not (0 <= gap <= 0.4 * sp):
                continue
            tot_x0 = min(ox, h2[0])
            tot_x1 = max(ox + ow, h2[0] + h2[2])
            tot_y0, tot_y1 = top_y0, bot_y1
            tot_w, tot_h = tot_x1 - tot_x0, tot_y1 - tot_y0
            if 0.5 * sp <= tot_w <= 1.35 * sp and 0.35 * sp <= tot_h <= 1.05 * sp:
                used.add(k)
                used_out.add(oi)
                out[oi] = Head((ocx + h2[5]) / 2, (ocy + h2[6]) / 2, tot_x0 - pad_x, tot_y0 - pad_y, tot_x1 + pad_x, tot_y1 + pad_y, 0.6, True)
                break
    for j, h1 in enumerate(small_split):
        if j in used:
            continue
        for k in range(j + 1, len(small_split)):
            if k in used:
                continue
            h2 = small_split[k]
            if abs(h1[5] - h2[5]) > 0.6 * sp:
                continue
            top_h, bot_h = (h1, h2) if h1[1] < h2[1] else (h2, h1)
            gap = bot_h[1] - (top_h[1] + top_h[3])
            if not (0 <= gap <= 0.4 * sp):
                continue
            tot_x0 = min(top_h[0], bot_h[0])
            tot_x1 = max(top_h[0] + top_h[2], bot_h[0] + bot_h[2])
            tot_y0 = top_h[1]
            tot_y1 = bot_h[1] + bot_h[3]
            tot_w = tot_x1 - tot_x0
            tot_h = tot_y1 - tot_y0
            tot_a = top_h[4] + bot_h[4] + gap * min(top_h[2], bot_h[2])
            if (0.2 * sp * sp <= tot_a <= 0.9 * sp * sp and 0.5 * sp <= tot_w <= 1.3 * sp and 0.35 * sp <= tot_h <= 1.0 * sp):
                used.add(j)
                used.add(k)
                cx = (top_h[5] + bot_h[5]) / 2
                cy = (top_h[6] + bot_h[6]) / 2
                out.append(Head(cx, cy, tot_x0 - pad_x, tot_y0 - pad_y, tot_x1 + pad_x, tot_y1 + pad_y, 0.6, True))
                break
    if half_out is not None:
        for j, h1 in enumerate(small_split):
            if j in used:
                continue
            x, y, w, h, a, cx, cy = h1
            if 0.10 * sp * sp <= a <= 0.5 * sp * sp and 0.45 * sp <= w <= 1.3 * sp and 0.2 * sp <= h <= 0.6 * sp:
                half_out.append(Head(cx, cy, x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y, 0.6, True, half=True))
    return out


def _on_beam(beams: np.ndarray, h: "Head") -> bool:
    y0, y1 = max(0, int(h.y0 - 2)), min(beams.shape[0], int(h.y1 + 3))
    x0, x1 = max(0, int(h.x0 - 2)), min(beams.shape[1], int(h.x1 + 3))
    return bool((beams[y0:y1, x0:x1] > 0).any())


def find_beams(res: np.ndarray, sp: float) -> np.ndarray:
    """Mask of long, thick strokes of a staff-line-free image: beams, flat or slanted.

    A beam survives an erosion that takes away stems, slurs and flags, is long, and is thin across (a note head is not)."""
    d = max(2, int(round(0.3 * sp)))
    core = cv2.erode(res, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    out = np.zeros_like(res)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if np.hypot(w, h) < 2.2 * sp:
            continue
        ys, xs = np.nonzero(lab[y : y + h, x : x + w] == i)
        cov = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else None
        if cov is None:
            continue
        ev, vec = np.linalg.eigh(cov)
        if ev[0] <= 0 or ev[1] / ev[0] < 16.0:  # length at least 4x the thickness
            continue
        if abs(vec[1, 1]) > abs(vec[0, 1]) * 0.85:  # steeper than about 40 degrees: a stem with its head, not a beam
            continue
        out[y : y + h, x : x + w][lab[y : y + h, x : x + w] == i] = 255
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d + 2, d + 2)))


def longest_run(col: np.ndarray) -> int:
    best = cur = 0
    for v in col:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def strokes(c: Comp, frac: float = 0.55):
    """Vertical strokes: groups of columns whose longest ink run is >= frac of the height."""
    runs = np.array([longest_run(c.mask[:, x]) for x in range(c.w)])
    on = runs >= frac * c.h
    out, x = [], 0
    while x < c.w:
        if on[x]:
            x0 = x
            while x < c.w and on[x]:
                x += 1
            out.append(((x0 + x - 1) / 2.0, int(runs[x0:x].max())))
        else:
            x += 1
    return out


def classify_accidental(c: Comp, sp: float) -> Optional[str]:
    # shorter than a note with stem, whose head+stem is taller (the bowl of a flat looks like a head)
    if not (1.6 * sp <= c.h <= 3.6 * sp and 0.5 * sp <= c.w <= 1.8 * sp):
        return None
    st = strokes(c)
    if len(st) >= 2 and all(r >= 0.8 * c.h for _, r in st[:2]):
        return "#"
    if len(st) >= 2 and all(0.45 * c.h <= r < 0.82 * c.h for _, r in st[:2]):
        return "n"
    if len(st) == 1 and st[0][1] >= 0.7 * c.h and st[0][0] <= 0.38 * c.w and c.w <= 1.5 * sp:
        top_right = c.mask[:max(1, int(0.5 * c.h)), max(1, int(0.35 * c.w)):]
        if not top_right.any() or int(top_right.sum()) <= 1 or float(top_right.mean()) <= 0.03:
            return "b"
    return None


def _merge_comps(c1: Comp, c2: Comp) -> Comp:
    x0, y0 = min(c1.x0, c2.x0), min(c1.y0, c2.y0)
    x1, y1 = max(c1.x1, c2.x1), max(c1.y1, c2.y1)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    mask[c1.y0 - y0 : c1.y1 - y0, c1.x0 - x0 : c1.x1 - x0] |= c1.mask
    mask[c2.y0 - y0 : c2.y1 - y0, c2.x0 - x0 : c2.x1 - x0] |= c2.mask
    return Comp(c1.id, x0, y0, x1, y1, int(mask.sum()), mask)


def _try_merge_accidental(c1: Comp, c2: Comp, sp: float) -> Optional[tuple[str, Comp]]:
    if not (0 <= c2.x0 - c1.x1 <= 0.6 * sp):
        return None
    if not (0.5 * sp <= (c2.x1 - c1.x0) <= 1.8 * sp):
        return None
    ov = min(c1.y1, c2.y1) - max(c1.y0, c2.y0)
    if ov < 0.4 * min(c1.h, c2.h):
        return None
    merged = _merge_comps(c1, c2)
    acc = classify_accidental(merged, sp)
    if acc in ("#", "b", "n"):
        return acc, merged
    return None


def _extract_merged_accidental(c: Comp, sp: float) -> Optional[tuple[str, Comp]]:
    """Extract a sharp or natural accidental that touched a thin horizontal slur/tie stroke."""
    if not (1.6 * sp <= c.h <= 3.8 * sp and c.w > 1.8 * sp):
        return None
    st = strokes(c, 0.50)
    if len(st) < 2:
        return None
    for i in range(len(st) - 1):
        xa, _ = st[i]
        xb, _ = st[i + 1]
        if not (0.15 * sp <= xb - xa <= 0.85 * sp):
            continue
        pad = int(round(0.35 * sp))
        x0 = max(0, int(np.floor(xa)) - pad)
        x1 = min(c.w, int(np.ceil(xb)) + pad + 1)
        if not (0.5 * sp <= (x1 - x0) <= 1.8 * sp):
            continue
        # Outside the accidental columns there should only be a thin slur/tie, never a notehead or stem.
        outside_max = 0
        for x in range(c.w):
            if x0 <= x < x1:
                continue
            r = longest_run(c.mask[:, x])
            if r > outside_max:
                outside_max = r
        if outside_max >= 0.9 * sp:
            continue
        sub_mask = c.mask[:, x0:x1]
        ys = np.nonzero(sub_mask.any(axis=1))[0]
        if not len(ys):
            continue
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        trimmed = sub_mask[y0:y1, :]
        sub = Comp(c.id, c.x0 + x0, c.y0 + y0, c.x0 + x1, c.y0 + y1, int(trimmed.sum()), trimmed)
        acc = classify_accidental(sub, sp)
        if acc in ("#", "n"):
            return acc, sub
    return None


def _extract_embedded_sharps(
    c: Comp, heads: list[Head], sp: float
) -> Optional[tuple[list[Head], list[tuple[str, Comp]]]]:
    """Detect sharp (#) glyphs merged into a beamed+slurred component that find_heads mistook for heads."""
    # Group candidate heads by horizontal column (~0.5*sp); an embedded sharp produces 1 or 2 heads
    # (typically ink < 0.90) standing on columns with two tall vertical sharp legs just left of a real head.
    drop_ids: set[int] = set()
    found_accs: list[tuple[str, Comp]] = []
    # Check each unique x-band of heads that has a real head to its right within 2.5*sp
    checked_x: list[float] = []
    for idx, h in enumerate(heads):
        if idx in drop_ids:
            continue
        if any(abs(h.cx - px) <= 0.5 * sp for px in checked_x):
            continue
        col_idxs = [j for j, o in enumerate(heads) if abs(o.cx - h.cx) <= 0.5 * sp]
        if all(heads[j].ink >= 0.92 for j in col_idxs):
            continue  # solid real notehead(s), not a sharp
        right_real = any(
            j not in col_idxs and 0.6 * sp <= heads[j].cx - h.cx <= 2.5 * sp and heads[j].ink >= 0.90
            for j in range(len(heads))
        )
        if not right_real:
            continue
        checked_x.append(h.cx)
        x0 = max(0, int(np.floor(min(heads[j].x0 for j in col_idxs) - c.x0)) - 2)
        x1 = min(c.w, int(np.ceil(max(heads[j].x1 for j in col_idxs) - c.x0)) + 2)
        if not (0.5 * sp <= x1 - x0 <= 1.8 * sp):
            continue
        # Vertically crop around the head band (±1.8*sp) so we isolate the sharp legs without the top beam
        cy_lo = max(0, int(np.floor(min(heads[j].y0 for j in col_idxs) - c.y0 - 1.5 * sp)))
        cy_hi = min(c.h, int(np.ceil(max(heads[j].y1 for j in col_idxs) - c.y0 + 1.5 * sp)))
        sub_mask = c.mask[cy_lo:cy_hi, x0:x1]
        # Find the two longest vertical strokes inside sub_mask
        runs = np.array([longest_run(sub_mask[:, x]) for x in range(sub_mask.shape[1])])
        # Trim to rows covered by the tallest vertical runs
        tall_cols = np.where(runs >= 1.6 * sp)[0]
        if len(tall_cols) < 2:
            continue
        # Must have two separate vertical strokes with a gap between them
        groups = []
        cur = [int(tall_cols[0])]
        for tc in tall_cols[1:]:
            if int(tc) == cur[-1] + 1:
                cur.append(int(tc))
            else:
                groups.append(cur)
                cur = [int(tc)]
        groups.append(cur)
        if len(groups) < 2:
            continue
        # Crop tightly to the vertical span of the sharp's two legs
        leg_rows = np.nonzero(sub_mask[:, groups[0] + groups[1]].any(axis=1))[0]
        if not len(leg_rows):
            continue
        ry0, ry1 = int(leg_rows[0]), int(leg_rows[-1]) + 1
        trimmed = sub_mask[ry0:ry1, :]
        sub = Comp(c.id, c.x0 + x0, c.y0 + cy_lo + ry0, c.x0 + x1, c.y0 + cy_lo + ry1, int(trimmed.sum()), trimmed)
        if classify_accidental(sub, sp) == "#":
            drop_ids.update(col_idxs)
            found_accs.append(("#", sub))
    if not drop_ids:
        return None
    return [h for j, h in enumerate(heads) if j not in drop_ids], found_accs


@dataclass
class Item:
    kind: str  # "note" | "rest" | "bar" | "key_change" | "clef_change"
    x: float
    bbox: tuple
    conf: float
    comp: int
    pos: Optional[int] = None  # staff position in half-spaces above the bottom line
    duration: Optional[Fraction] = None
    dots: int = 0
    accidental: Optional[str] = None
    tie_start: bool = False
    slur_start: bool = False
    slur_stop: bool = False
    hollow: bool = False
    stem: Optional[str] = None
    both_stems: bool = False
    flags: int = 0
    notes: list = field(default_factory=list)
    graces: list = field(default_factory=list)  # grace-note Items leaning on this note
    tuplet: Optional[tuple] = None  # (actual, normal)
    bar_kind: str = "|"  # "|" | ":|" | "|:" | ":|:"
    fermata: bool = False
    volta: Optional[int] = None
    da_capo: bool = False
    dal_segno: bool = False
    segno: bool = False
    fine: bool = False
    lyrics: list[str] = field(default_factory=list)
    chord: Optional[str] = None
    key_fifths: Optional[int] = None
    clef: Optional[str] = None
    meter: Optional[str] = None


@dataclass
class StaffResult:
    staff: Staff
    clef: str = "treble"
    clef_confirmed: bool = False
    key_fifths: Optional[int] = None
    time_sig_seen: bool = False
    dual_time_sig_seen: bool = False
    time_signature: Optional[str] = None
    alt_time_signatures: list[str] = field(default_factory=list)
    time_signature_confidence: float = 0.0
    items: list[Item] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)  # for debug rendering


def _mark(res, kind, bbox, label="", conf=1.0):
    res.marks.append({"kind": kind, "bbox": tuple(int(v) for v in bbox), "label": label, "conf": float(conf)})


def analyze_staff(staff: Staff, comps: list[Comp], ledgers: list[Ledger], page: int, system: int,
                  holes: Optional[list[Head]] = None, beams: Optional[np.ndarray] = None,
                  voice: str = "top") -> StaffResult:
    sp = staff.spacing
    res = StaffResult(staff)
    src = lambda c=None: Source(page, c.bbox if c else None, system, staff.index, c.id if c else None)  # noqa: E731

    def diag(code, sev, msg, c=None):
        res.diagnostics.append(Diagnostic(code, sev, msg, src(c)))

    bars = [c for c in comps if _is_barline(c, staff)]
    rest = sorted((c for c in comps if c not in bars), key=lambda c: c.x0)

    # ---- header: clef, key signature, time signature -------------------------------
    header_end = float(staff.x0)
    clef = next(
        (c for c in rest
         if c.x0 < staff.x0 + 8 * sp and c.h >= 2.0 * sp and 0.7 * sp <= c.w <= 3.5 * sp
         and staff.top - 1.5 * sp <= c.cy <= staff.bottom + 1.5 * sp),
        None,
    )
    bass_dot_ids: set[int] = set()
    if clef is None:
        diag("CLEF_MISSING", "warning", "no clef found at the start of the staff; treble clef assumed")
    else:
        header_end = clef.x1
        # Check for the two bass-clef dots in spaces 3 & 4 immediately right of the clef body
        if clef.h < 4.5 * sp:
            dot_cands = [
                d for d in rest
                if d.id != clef.id
                and 0 <= d.x0 - clef.x1 <= 1.6 * sp
                and 0.15 * sp <= d.w <= 0.85 * sp and 0.15 * sp <= d.h <= 0.90 * sp
            ]
            top_d = [d for d in dot_cands if staff.lines[0] - 0.3 * sp <= d.cy <= staff.lines[1] + 0.15 * sp]
            bot_d = [d for d in dot_cands if staff.lines[1] - 0.15 * sp <= d.cy <= staff.lines[2] + 0.3 * sp]
            bpair = next(((td, bd) for td in top_d for bd in bot_d if abs(td.cx - bd.cx) <= 0.55 * sp), None)
        else:
            bpair = None
        _mark(res, "clef", clef.bbox, f"clef h={clef.h / sp:.1f}sp")
        if clef.h >= 5.0 * sp:
            res.clef_confirmed = True
            # Check for choral Tenor octave-down clef ("treble_8"): small '8' directly beneath the treble clef
            # (either as a separate component or merged onto the clef's bottom tail).
            def _has_enclosed_loop(mask: np.ndarray) -> bool:
                pad_inv = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
                n_w, lab_w, st_w, _ = cv2.connectedComponentsWithStats(pad_inv, connectivity=4)
                bg = int(lab_w[0, 0])
                return any(int(st_w[k, cv2.CC_STAT_AREA]) >= 2 for k in range(1, n_w) if k != bg)

            c8 = next(
                (
                    d for d in rest
                    if d.id != clef.id
                    and clef.x0 - 0.2 * sp <= d.cx <= clef.x1 + 0.2 * sp
                    and clef.y1 - 0.15 * sp <= d.y0 <= clef.y1 + 0.65 * sp
                    and 0.35 * sp <= d.w <= 1.10 * sp
                    and 0.55 * sp <= d.h <= 1.35 * sp
                    and _has_enclosed_loop(d.mask)
                ),
                None,
            )
            if c8 is not None:
                res.clef = "treble_8"
                bass_dot_ids.add(c8.id)
                _mark(res, "clef", c8.bbox, "treble_8")
            elif clef.y1 - staff.bottom >= 2.15 * sp and clef.h >= 7.8 * sp:
                bot_strip = clef.mask[max(0, clef.h - int(round(1.1 * sp))) :, :]
                cols_b = np.nonzero(bot_strip.any(axis=0))[0]
                if len(cols_b) and 0.35 * sp <= (cols_b[-1] - cols_b[0] + 1) <= 1.25 * sp and _has_enclosed_loop(bot_strip):
                    res.clef = "treble_8"
                    _mark(res, "clef", clef.bbox, "treble_8")
        elif bpair is not None:
            res.clef = "bass"
            res.clef_confirmed = True
            bass_dot_ids.update((bpair[0].id, bpair[1].id))
            header_end = max(header_end, float(bpair[0].x1), float(bpair[1].x1))
        elif 2.2 * sp <= clef.h < 4.5 * sp:
            res.clef = "bass"
            diag("CLEF_BASS_GUESSED", "warning", "clef looks like a bass clef; pitches are computed for a bass staff but this is a guess", clef)
        else:
            diag("CLEF_UNCERTAIN", "warning", "clef shape is ambiguous; treble clef assumed", clef)
    base = BASE_BASS if res.clef == "bass" else (BASE_TREBLE - 7 if res.clef == "treble_8" else BASE_TREBLE)

    tail = [c for c in rest if c.id not in bass_dot_ids and (clef is None or c.x0 >= header_end - 0.3 * sp)]
    heads_cache: dict[int, list[Head]] = {}

    def heads_of(c):
        if c.id not in heads_cache:
            if classify_accidental(c, sp) or _extract_merged_accidental(c, sp) is not None:
                heads_cache[c.id] = []
            else:
                found = find_heads(c, sp)
                if beams is not None:  # a blob where a stem meets a beam (and a staff line crosses it) is not a head
                    kept = [h for h in found if not _on_beam(beams, h)]
                    if not kept and found:
                        kept = [
                            h for h in found
                            if float((beams[max(0, int(h.y0)):min(beams.shape[0], int(h.y1) + 1),
                                            max(0, int(h.x0)):min(beams.shape[1], int(h.x1) + 1)] > 0).mean()) < 0.05
                        ]
                    found = kept
                heads_cache[c.id] = found
        return heads_cache[c.id]

    def looks_like_time(c):
        return (3.0 * sp <= c.h <= 4.4 * sp and 0.8 * sp <= c.w <= 2.2 * sp and abs(c.cy - staff.lines[2]) <= 0.7 * sp)

    key_accs, last_x1, idx = [], header_end, 0
    consumed_header: set[int] = set()
    while idx < len(tail):
        c = tail[idx]
        if c.cy < staff.top - 1.2 * sp or c.cy > staff.bottom + 1.2 * sp:
            idx += 1
            continue
        if c.x0 - last_x1 > 3.0 * sp:
            break
        if not key_accs and _read_time_block(tail, idx, last_x1, staff) is not None:
            break  # a narrow digit (1) looks like a flat; what follows reads as a time signature
        kind = classify_accidental(c, sp)
        advance = 1
        merged_k = None
        if kind is None:
            k_next = next(
                (k for k in range(idx + 1, len(tail))
                 if tail[k].id not in consumed_header
                 and staff.top - 1.5 * sp <= tail[k].cy <= staff.bottom + 1.5 * sp),
                None,
            )
            if k_next is not None:
                m = _try_merge_accidental(c, tail[k_next], sp)
                if m is not None:
                    kind, c = m
                    merged_k = k_next
        if kind in ("#", "b"):
            after_idx = (merged_k + 1) if merged_k is not None else (idx + advance)
            nxt_idx = next(
                (k for k in range(after_idx, len(tail))
                 if tail[k].id not in consumed_header
                 and staff.top - 1.5 * sp <= tail[k].cy <= staff.bottom + 1.5 * sp),
                None,
            )
            nxt = tail[nxt_idx] if nxt_idx is not None else None
            # Do NOT check `holes` here: `find_holes` matches the enclosed triangle inside digit `4`
            # of `2/4` and `5/4` time signatures, which would prematurely break key signatures (e.g. 920, 952).
            # Also do not break if `nxt` is the top/bottom notehead of a header vocal ambitus (two vertically
            # aligned stemless noteheads + centered vertical range bar immediately preceding a time signature).
            nxt_is_ambitus = False
            if nxt is not None and 0.8 * sp <= nxt.w <= 1.8 * sp and 0.7 * sp <= nxt.h <= 1.5 * sp and len(heads_of(nxt)) == 1:
                amb_cands = [
                    tail[ak] for ak in range(after_idx, min(len(tail), after_idx + 14))
                    if tail[ak].id not in consumed_header and tail[ak].x0 <= nxt.x0 + 1.8 * sp
                    and staff.top - 3.5 * sp <= tail[ak].cy <= staff.bottom + 3.5 * sp
                ]
                ah = [ac for ac in amb_cands if 0.8 * sp <= ac.w <= 1.8 * sp and 0.7 * sp <= ac.h <= 1.5 * sp and len(heads_of(ac)) == 1]
                ab = [ac for ac in amb_cands if ac.w <= 0.35 * sp and ac.h >= 1.0 * sp]
                if len(ah) == 2 and len(ab) == 1 and abs(ah[0].cx - ah[1].cx) <= 0.4 * sp:
                    nxt_is_ambitus = True
            note_gap_lim = 0.85 * sp if not key_accs else 1.5 * sp
            if (nxt is not None and not nxt_is_ambitus and not looks_like_time(nxt) and heads_of(nxt) and nxt.x0 - c.x1 <= note_gap_lim
                    and any(abs(h.cy - c.cy) <= 1.2 * sp for h in heads_of(nxt))
                    and not _time_cluster(tail, nxt_idx, c.x1, staff)):
                break  # belongs to the first note, not to the key signature
            key_accs.append((kind, c))
            consumed_header.add(tail[idx].id)
            if merged_k is not None:
                consumed_header.add(tail[merged_k].id)
            _mark(res, "key", c.bbox, kind)
            last_x1, idx = c.x1, after_idx
            continue
        break
    if key_accs:
        kinds = {k for k, _ in key_accs}
        if len(kinds) == 1:
            n = len(key_accs)
            res.key_fifths = n if "#" in kinds else -n
        else:
            diag("KEY_MIXED", "warning", "key signature mixes sharps and flats; key not set")
    else:
        res.key_fifths = 0
    header_end = last_x1
    # Skip an optional choral vocal ambitus (two vertically aligned stemless noteheads joined by a
    # centered thin vertical range line) placed between key signature and time signature.
    amb_start = next(
        (k for k, c in enumerate(tail)
         if c.id not in consumed_header and c.x0 >= header_end - 0.1 * sp
         and staff.top - 3.5 * sp <= c.cy <= staff.bottom + 3.5 * sp),
        None,
    )
    if amb_start is not None:
        amb_x0 = tail[amb_start].x0
        if amb_x0 - header_end <= 2.8 * sp:
            amb_grp: list[tuple[int, Comp]] = []
            for ak in range(amb_start, min(len(tail), amb_start + 16)):
                ac = tail[ak]
                if ac.id in consumed_header:
                    continue
                if ac.x0 > amb_x0 + 1.8 * sp:
                    break
                if staff.top - 3.5 * sp <= ac.cy <= staff.bottom + 3.5 * sp:
                    amb_grp.append((ak, ac))
            amb_heads = [
                (ak, ac) for ak, ac in amb_grp
                if 0.8 * sp <= ac.w <= 1.8 * sp and 0.7 * sp <= ac.h <= 1.5 * sp and len(heads_of(ac)) == 1
            ]
            amb_bars = [
                (ak, ac) for ak, ac in amb_grp
                if ac.w <= 0.35 * sp and ac.h >= 1.0 * sp
            ]
            if len(amb_heads) == 2 and len(amb_bars) == 1:
                h_top, h_bot = sorted((ac for _, ac in amb_heads), key=lambda c: c.cy)
                b_mid = amb_bars[0][1]
                if (abs(h_top.cx - h_bot.cx) <= 0.4 * sp
                        and abs(b_mid.cx - (h_top.cx + h_bot.cx) / 2.0) <= 0.4 * sp
                        and b_mid.y0 >= h_top.y0 and b_mid.y1 <= h_bot.y1):
                    amb_end = max(ac.x1 for _, ac in amb_heads + amb_bars)
                    next_idx = max(ak for ak, _ in amb_heads + amb_bars) + 1
                    while next_idx < len(tail) and (tail[next_idx].cy < staff.top - 1.2 * sp or tail[next_idx].cy > staff.bottom + 1.2 * sp):
                        next_idx += 1
                    if next_idx < len(tail) and _read_time_block(tail, next_idx, float(amb_end), staff) is not None:
                        for _, ac in amb_heads + amb_bars:
                            consumed_header.add(ac.id)
                        _mark(res, "clef", (min(h_top.x0, h_bot.x0), h_top.y0, max(h_top.x1, h_bot.x1), h_bot.y1), "ambitus")
                        header_end = float(amb_end)
                        idx = next_idx

    def _is_header_note(c: Comp) -> bool:
        if c.w > 1.8 * sp:
            return False
        # A single stemmed note has a thin stem (<= 0.40 sp wide) in one vertical end and a head in the other;
        # stacked time-signature digits and C/C| are wide in both halves.
        band_h = max(2, int(round(0.35 * c.h)))
        def _span_w(sub: np.ndarray) -> float:
            ws = []
            for r in range(sub.shape[0]):
                xs = np.nonzero(sub[r])[0]
                if len(xs):
                    ws.append(int(xs[-1] - xs[0] + 1))
            return float(np.median(ws)) if ws else 0.0
        if min(_span_w(c.mask[:band_h]), _span_w(c.mask[-band_h:])) > 0.45 * sp:
            return False
        if any(_find_stem(c, h, sp)[0] is not None for h in heads_of(c)):
            return True
        return any(
            c.x0 - 0.5 * sp <= h.cx <= c.x1 + 0.5 * sp
            and c.y0 - 0.5 * sp <= h.cy <= c.y1 + 0.5 * sp
            and _find_stem(c, h, sp)[0] is not None
            for h in (holes or [])
            if not h.half
        )

    read = _read_time_block(tail, idx, header_end, staff) if idx < len(tail) else None
    if read is not None and idx < len(tail):
        r_text, r_conf, r_lbl, _r_bb, _r_end, r_used = read
        if r_lbl not in ("common time 4/4", "cut time 2/2"):
            if (r_used == 1 and _is_header_note(tail[idx])) or r_text.split("+")[0].endswith("/1"):
                read = None
    if idx < len(tail):
        s0 = tail[idx]
        if read is not None:
            text, conf, label, bbox, header_end, used = read
            parts = text.split("+")
            res.time_sig_seen, res.time_signature, res.time_signature_confidence = True, parts[0], conf
            if len(parts) > 1:
                res.alt_time_signatures = parts[1:]
                res.dual_time_sig_seen = True
            _mark(res, "time", bbox, label, conf)
            idx += used
        else:
            cluster = _time_cluster(tail, idx, header_end, staff)
            cluster_is_hollow_note = (
                bool(cluster)
                and max(c.x1 for c in cluster) - min(c.x0 for c in cluster) <= 1.8 * sp
                and any(
                    c.h >= 2.8 * sp and c.w <= 0.85 * sp and _is_header_note(c)
                    for c in cluster
                )
            )
            if cluster and not cluster_is_hollow_note and not (
                len(cluster) == 1
                and (
                    classify_accidental(cluster[0], sp) is not None
                    or heads_of(cluster[0])
                    or any(
                        cluster[0].x0 - 0.5 * sp <= h.cx <= cluster[0].x1 + 0.5 * sp
                        and cluster[0].y0 - 0.5 * sp <= h.cy <= cluster[0].y1 + 0.5 * sp
                        for h in (holes or [])
                        if not h.half
                    )
                )
            ):
                res.time_sig_seen = True
                bx0, by0 = min(c.x0 for c in cluster), min(c.y0 for c in cluster)
                bx1, by1 = max(c.x1 for c in cluster), max(c.y1 for c in cluster)
                if (bx1 - bx0 >= 2.2 * sp
                        and not any(c.h >= 2.5 * sp and classify_accidental(c, sp) is not None for c in cluster)):
                    res.dual_time_sig_seen = True
                _mark(res, "time", (bx0, by0, bx1, by1), "time signature (digits not read)")
                header_end = bx1
                idx = tail.index(cluster[-1]) + 1
            elif (s0.x0 - header_end <= 3.0 * sp and looks_like_time(s0)
                  and classify_accidental(s0, sp) is None
                  and not _is_header_note(s0)):
                res.time_sig_seen = True  # two touching digits whose reading failed
                _mark(res, "time", s0.bbox, "time signature (digits not read)")
                header_end = s0.x1
                idx += 1
    if res.time_signature is None and idx + 1 < len(tail):
        a, b = tail[idx], tail[idx + 1]
        if (a.x0 - header_end <= 3.0 * sp and 1.2 * sp <= a.h <= 2.7 * sp and 1.2 * sp <= b.h <= 2.7 * sp
                and abs(a.cx - b.cx) <= 0.6 * sp and a.cy < staff.lines[2] < b.cy):
            res.time_sig_seen = True
            _mark(res, "time", (min(a.x0, b.x0), a.y0, max(a.x1, b.x1), b.y1), "time signature (digits not read)")
            header_end = max(a.x1, b.x1)
            idx += 2

    extra_offstaff = [c for c in tail[:idx]
                      if c.id not in consumed_header and (c.cy < staff.top - 1.2 * sp or c.cy > staff.bottom + 1.2 * sp)]
    content = sorted(extra_offstaff + tail[idx:], key=lambda c: c.x0)

    # ---- content ------------------------------------------------------------------
    notes: list[Item] = []
    accs: list[tuple[str, Comp]] = []
    dots: list[Comp] = []
    ties: list[Comp] = []
    frags: list[Comp] = []
    # hollow heads found as enclosed white regions, attached to the component that holds their stem
    double_bars = [(min(b1.x0, b2.x0), max(b1.x1, b2.x1)) for i, b1 in enumerate(bars) for b2 in bars[i + 1:] if abs(b1.cx - b2.cx) <= 1.2 * sp]

    def _touches_bar(h: Head) -> bool:
        ix0 = min(h.cx, h.x0 + 0.25 * sp)
        ix1 = max(h.cx, h.x1 - 0.25 * sp)
        for b in bars:
            if not (b.y0 - 0.2 * sp <= h.cy <= b.y1 + 0.2 * sp):
                continue
            cols = np.nonzero(b.mask.any(axis=0))[0]
            if not len(cols):
                continue
            bx0 = b.x0 + int(cols[0])
            bx1 = b.x0 + int(cols[-1]) + 1
            # A white pocket formed *against* a barline touches the barline's ink directly (no black rim);
            # a real hollow notehead has a ~0.25 sp black rim separating its white hole from any barline.
            if ix0 <= bx1 + 0.08 * sp and ix1 >= bx0 - 0.08 * sp:
                return True
        return False

    all_holes = [
        h for h in (holes or [])
        if staff.top - 5 * sp <= h.cy <= staff.bottom + 5 * sp
        and h.cx > header_end
        and not any(x0 - 0.2 * sp <= h.cx <= x1 + 0.2 * sp for x0, x1 in double_bars)
        and not _touches_bar(h)
    ]
    my_holes = [h for h in all_holes if not h.half]
    half_holes = [h for h in all_holes if h.half]
    comp_heads: dict[int, list[Head]] = {c.id: ([] if classify_accidental(c, sp) else list(heads_of(c))) for c in content}
    # Filter out embedded sharp (#) blobs inside beamed+slurred components (e.g. a sharp touching
    # the slur underneath a beamed pair, which find_heads splits into bogus heads next to the real head).
    for c in content:
        hs = comp_heads[c.id]
        if len(hs) < 2 or c.w <= 2.2 * sp:
            continue
        embedded = _extract_embedded_sharps(c, hs, sp)
        if embedded:
            keep_hs, found_accs = embedded
            comp_heads[c.id] = keep_hs
            accs.extend(found_accs)
    split_acc_ids: set[int] = set()
    for ci in range(len(content)):
        c1 = content[ci]
        if c1.id in split_acc_ids or not (staff.top - 2.5 * sp <= c1.cy <= staff.bottom + 2.5 * sp):
            continue
        for cj in range(ci + 1, min(len(content), ci + 8)):
            c2 = content[cj]
            if c2.x0 - c1.x1 > 0.6 * sp:
                break
            if c2.id in split_acc_ids:
                continue
            if _try_merge_accidental(c1, c2, sp) is not None:
                split_acc_ids.add(c1.id)
                split_acc_ids.add(c2.id)
                break
    standalone: list[Head] = []
    for hole in my_holes:
        if any(abs(hole.cx - b.cx) < 0.7 * sp and abs(hole.cy - b.cy) < 0.7 * sp for hs in comp_heads.values() for b in hs):
            for hs in comp_heads.values():
                for b in hs:
                    if abs(hole.cx - b.cx) < 0.7 * sp and abs(hole.cy - b.cy) < 0.7 * sp:
                        b.hollow = True
                        if abs(staff.position(hole.cy) - round(staff.position(hole.cy))) < abs(staff.position(b.cy) - round(staff.position(b.cy))):
                            b.cy = hole.cy
            continue
        owners = [c for c in content
                  if c.x0 - 0.5 * sp <= hole.cx <= c.x1 + 0.5 * sp and c.y0 - 0.5 * sp <= hole.cy <= c.y1 + 0.5 * sp
                  and (not (c.w > 6.0 * sp and c.area / (c.w * c.h) < 0.15) or _find_stem(c, hole, sp)[0] is not None)]
        stemmed_owners = [c for c in owners if _find_stem(c, hole, sp)[0] is not None]
        owner = max(stemmed_owners or owners, key=lambda c: c.area, default=None)
        if owner is not None:
            if owner.id in split_acc_ids or classify_accidental(owner, sp) or _classify_rest(owner, staff) is not None:
                continue  # the bowl of a flat sign (whole or split) or a rest pocket, not a note head
            if any(not h.hollow for h in comp_heads[owner.id]):
                continue  # stem already has a solid head; cannot also hold a hollow head
            if owner.h >= 1.5 * sp and _find_stem(owner, hole, sp)[0] is not None:
                comp_heads[owner.id].append(hole)
            elif (0.25 * sp <= owner.w <= 1.0 * sp and 0.8 * sp <= owner.h <= 2.4 * sp
                  and any(any(not h.hollow for h in comp_heads[o.id])
                          and 0 <= owner.x0 - o.x1 <= 1.2 * sp
                          and o.y0 - 0.5 * sp <= hole.cy <= o.y1 + 0.5 * sp
                          for o in content if o.id != owner.id)):
                continue  # white pocket between a filled note's stem and its detached flag
            else:
                standalone.append(hole)
        else:
            standalone.append(hole)
    for c in content:
        if (comp_heads[c.id] or c.id in split_acc_ids or c.h < 2.2 * sp or c.w > 1.5 * sp
                or classify_accidental(c, sp) or _classify_rest(c, staff) is not None):
            continue
        if c.w > 0.7 * sp and len(strokes(c, 0.55)) > 1:
            continue
        matched = False
        x_pad = 1.2 * sp if c.w <= 0.7 * sp else 0.4 * sp
        y_pad = 0.7 * sp if c.w <= 0.7 * sp else 0.85 * sp
        for hh in half_holes:
            if not (c.x0 - x_pad <= hh.cx <= c.x1 + x_pad):
                continue
            if min(abs(hh.cy - c.y0), abs(hh.cy - c.y1)) > y_pad:
                continue
            staff_ledgers = [l.y for l in (ledgers or []) if l.staff == staff.uid and l.x0 - 0.6 * sp <= hh.cx <= l.x1 + 0.6 * sp]
            cand_lines = list(staff.lines) + staff_ledgers
            line = min(cand_lines, key=lambda ly: abs(hh.cy - ly))
            if abs(hh.cy - line) <= 0.6 * sp:
                cand = Head(hh.cx, float(line), hh.x0, line - 0.5 * sp, hh.x1, line + 0.5 * sp, 0.6, True)
                if _find_stem(c, cand, sp)[0] is not None:
                    comp_heads[c.id].append(cand)
                    matched = True
                    break
        if matched or c.w > 0.85 * sp:
            continue
        # Broken-ring hollow head: stem + detached arc fragment (e.g. space-sitting half note)
        for f in content:
            if f is c or comp_heads[f.id] or classify_accidental(f, sp):
                continue
            if not (0.25 * sp <= f.w <= 0.95 * sp and 0.3 * sp <= f.h <= 1.4 * sp):
                continue
            gap_x = max(f.x0 - c.x1, c.x0 - f.x1)
            comb_w = max(c.x1, f.x1) - min(c.x0, f.x0)
            if 0 <= gap_x <= 0.4 * sp and 0.8 * sp <= comb_w <= 1.6 * sp and min(abs(f.cy - c.y0), abs(f.cy - c.y1)) <= 0.8 * sp:
                cy = float(min(staff.lines, key=lambda ly: abs(f.cy - ly))) if f.h < 0.5 * sp and min(abs(f.cy - ly) for ly in staff.lines) <= 0.6 * sp else f.cy
                comp_heads[c.id].append(Head((c.cx + f.cx) / 2, cy, min(c.x0, f.x0), f.y0, max(c.x1, f.x1), f.y1, 0.6, True))
                break
    graces: list[Item] = []
    tri_digits: list[Comp] = []
    tri_brackets: list[Comp] = []

    def other(c, c_next=None):
        """A component that holds no note head: accidental, dot, tie, rest, grace note or leftover.
        Returns True if ``c_next`` was also consumed (merged into a split accidental), else False."""
        gh = (
            find_grace_head(c, sp)
            if (_classify_rest(c, staff) is None and classify_accidental(c, sp) is None
                and _extract_merged_accidental(c, sp) is None)
            else None
        )  # an eighth rest or accidental is not a grace note
        if gh is not None:
            g = _grace_item(staff, c, gh, base, ledgers, res)
            if g is not None:
                graces.append(g)
            return False
        acc = classify_accidental(c, sp) if staff.top - 2.5 * sp <= c.cy <= staff.bottom + 2.5 * sp else None
        acc_comp = c
        used_next = False
        if acc is None and staff.top - 2.5 * sp <= c.cy <= staff.bottom + 2.5 * sp:
            m_slur = _extract_merged_accidental(c, sp)
            if m_slur is not None:
                acc, acc_comp = m_slur
        if acc is None and c_next is not None and staff.top - 2.5 * sp <= c.cy <= staff.bottom + 2.5 * sp:
            m = _try_merge_accidental(c, c_next, sp)
            if m is not None:
                acc, acc_comp = m
                used_next = True
        if acc:
            accs.append((acc, acc_comp))
            return used_next
        if _is_dot(c, sp):
            dots.append(c)
            return False
        if _is_tie(c, sp):
            ties.append(c)
            return False
        r = _classify_rest(c, staff)
        if r is not None:
            kind, dur = r
            res.items.append(Item("rest", c.cx, c.bbox, 0.7, c.id, duration=dur, notes=[kind]))
            _mark(res, "rest", c.bbox, kind, 0.7)
            return False
        if c.w >= 0.3 * sp and c.h <= 1.3 * sp and c.w >= 1.2 * c.h:
            frags.append(c)  # maybe a piece of a tie/slur that a staff line cut apart
            return False
        if staff.top - 0.2 * sp <= c.cy <= staff.bottom + 0.2 * sp and c.h >= 0.8 * sp:
            diag("UNCLASSIFIED_SYMBOL", "info", f"unrecognised symbol {c.w / sp:.1f}x{c.h / sp:.1f} sp", c)
            _mark(res, "unknown", c.bbox, "?", 0.0)
        return False

    bars.extend(_extract_volta_barlines(content, staff))
    tie_bars, tie_bar_skip, tie_bar_frags = _extract_tie_merged_barlines(content, comp_heads, all_holes, split_acc_ids, staff)
    bars.extend(tie_bars)
    frags.extend(tie_bar_frags)
    # Upper-staff tick barlines (Mensurstriche) used in unbarred/mensural hymnals when a staff has
    # no (or at most one) interior single full-staff barline.
    interior_single_bars = [
        b for b in bars
        if header_end + 2.0 * sp < b.x0 < staff.x1 - 2.0 * sp
        and not any(x0 - 0.2 * sp <= b.cx <= x1 + 0.2 * sp for x0, x1 in double_bars)
    ]
    tick_bar_ids: set[int] = set()
    if len(interior_single_bars) <= 1:
        for c in content:
            if (c.id not in split_acc_ids and not comp_heads[c.id]
                    and c.x0 > header_end + 1.5 * sp
                    and _is_tick_barline(c, staff)
                    and not any(abs(h.cx - c.cx) <= 1.2 * sp and abs(h.cy - c.y1) <= 0.8 * sp for h in all_holes)):
                bars.append(c)
                tick_bar_ids.add(c.id)
    bar_items, repeat_dot_ids = _detect_repeat_bars(bars, content, header_end, staff)
    mid_time_ids: set[int] = set()
    mid_time_boxes: list[tuple[int, int, int, int]] = []
    for bi in bar_items:
        bx1 = bi.bbox[2]
        t_idx = next(
            (k for k, c in enumerate(content)
             if c.x0 >= bx1 - 0.2 * sp and staff.top - 0.6 * sp <= c.cy <= staff.bottom + 0.6 * sp),
            None,
        )
        if t_idx is not None and content[t_idx].x0 - bx1 <= 1.8 * sp:
            mread = _read_time_block(content, t_idx, float(bx1), staff)
            if mread is not None:
                text, conf, label, tbbox, _tx1, used_cnt = mread
                primary = text.split("+")[0]
                in_tbbox = [
                    c for c in content
                    if tbbox[0] - 1 <= c.x0 and c.x1 <= tbbox[2] + 1
                    and tbbox[1] - 1 <= c.y0 and c.y1 <= tbbox[3] + 1
                ]
                has_stemmed_note = len(in_tbbox) == 1 and any(
                    not h.hollow and _find_stem(in_tbbox[0], h, sp)[0] is not None
                    for h in comp_heads.get(in_tbbox[0].id, [])
                )
                if not has_stemmed_note and not primary.endswith("/1") and conf >= 0.65:
                    for c in in_tbbox:
                        mid_time_ids.add(c.id)
                    mid_time_boxes.append(tbbox)
                    res.items.append(Item("time_change", float(tbbox[0]), tbbox, conf, content[t_idx].id, meter=primary))
                    _mark(res, "time", tbbox, label, conf)
            elif (staff.x1 - bx1 <= 3.5 * sp
                  and not any(comp_heads.get(o.id) for o in content if o.x0 >= bx1 - 0.2 * sp)
                  and not any(h.cx >= bx1 - 0.2 * sp for h in all_holes)):
                # Cautionary time signature printed after the final barline of a system (no notes follow it).
                caut = _time_cluster(content, t_idx, float(bx1), staff)
                if caut:
                    for c in caut:
                        mid_time_ids.add(c.id)
                    cbbox = (min(c.x0 for c in caut), min(c.y0 for c in caut), max(c.x1 for c in caut), max(c.y1 for c in caut))
                    mid_time_boxes.append(cbbox)
                    _mark(res, "time", cbbox, "cautionary time")
    fermatas, fermata_ids = _detect_fermatas(content, staff)
    volta_brackets, volta_ids = _detect_voltas(content, bar_items, staff)
    segnos, segno_ids = _detect_segno(content, staff)
    skip_ids = repeat_dot_ids | fermata_ids | volta_ids | segno_ids | mid_time_ids | tick_bar_ids | tie_bar_skip
    mid_clefs, mid_clef_ids = _detect_mid_clefs(content, bar_items, skip_ids, comp_heads, staff, res)
    skip_ids |= mid_clef_ids
    mid_keys, mid_key_ids = _detect_mid_key_changes(content, bar_items, double_bars, skip_ids, heads_of, staff, res)
    skip_ids |= mid_key_ids
    res.items.extend(mid_clefs)
    res.items.extend(mid_keys)

    c_idx = 0
    note_tips: dict[int, tuple[float, float]] = {}
    while c_idx < len(content):
        c = content[c_idx]
        if c.id in skip_ids:
            c_idx += 1
            continue
        heads = comp_heads[c.id]
        if heads:
            for h in heads:
                col_peers = [o for o in heads if abs(o.cx - h.cx) <= 1.1 * sp]
                it = _make_note(staff, c, h, base, ledgers, res, src, tip_out=note_tips, col_heads=col_peers, voice=voice)
                if it is not None:
                    if (beams is not None and not it.hollow and it.stem is not None
                            and it.flags == 0 and id(it) in note_tips):
                        tx, ty = note_tips[id(it)]
                        pad = max(2, int(round(0.45 * sp)))
                        by0 = max(0, int(round(ty)) - pad)
                        by1 = min(beams.shape[0], int(round(ty)) + pad + 1)
                        bx0 = max(0, int(round(tx)) - pad)
                        bx1 = min(beams.shape[1], int(round(tx)) + pad + 1)
                        if (beams[by0:by1, bx0:bx1] > 0).any():
                            it.flags = 1
                            it.duration = Fraction(1, 8)
                    notes.append(it)
            c_idx += 1
            continue
        if any(hh.x0 - 0.2 * sp <= c.x0 and c.x1 <= hh.x1 + 0.2 * sp and hh.y0 - 0.2 * sp <= c.y0 and c.y1 <= hh.y1 + 0.2 * sp
               for hh in standalone):
            c_idx += 1
            continue  # a fragment of a hollow head's broken ring
        if (0.25 * sp <= c.w <= 1.0 * sp and 0.8 * sp <= c.h <= 2.4 * sp
                and classify_accidental(c, sp) is None and not _is_dot(c, sp)):
            flag_owner = None
            for n in reversed(notes):
                if c.x0 - n.x > 2.5 * sp:
                    break
                if n.stem is None or n.hollow or n.flags != 0 or id(n) not in note_tips:
                    continue
                tx, ty = note_tips[id(n)]
                if not (tx - 0.2 * sp <= c.x0 <= tx + 1.0 * sp):
                    continue
                if n.stem == "up" and (
                    ty - 0.35 * sp <= c.y0 <= ty + 1.5 * sp
                    and c.y1 >= ty + 0.75 * sp
                    and c.y1 <= n.bbox[3]
                    and not (c.y1 <= staff.top - 0.35 * sp and (n.pos is not None and n.pos <= 6))
                ):
                    flag_owner = n
                    break
                if n.stem == "down" and (
                    ty - 1.5 * sp <= c.y1 <= ty + 0.35 * sp
                    and c.y0 <= ty - 0.75 * sp
                    and c.y0 >= n.bbox[1]
                ):
                    flag_owner = n
                    break
            if flag_owner is not None:
                flag_owner.flags = 1
                flag_owner.duration = Fraction(1, 8)
                _mark(res, "flag", c.bbox, "flag", 0.9)
                c_idx += 1
                continue
        if _is_three(c, staff):
            tri_digits.append(c)  # maybe the 3 of a triplet: decided once the notes are known
            c_idx += 1
            continue
        if _is_straight_stroke(c, sp):
            tri_brackets.append(c)  # maybe a triplet bracket (a tie is curved)
            c_idx += 1
            continue
        c_next = next(
            (content[k] for k in range(c_idx + 1, len(content))
             if content[k].id not in skip_ids and not comp_heads[content[k].id]
             and staff.top - 2.5 * sp <= content[k].cy <= staff.bottom + 2.5 * sp
             and content[k].x0 - c.x1 <= 0.6 * sp),
            None,
        )
        if other(c, c_next) and c_next is not None:
            skip_ids.add(c_next.id)
        c_idx += 1
    for h in standalone:
        if any(tb[0] - 0.3 * sp <= h.cx <= tb[2] + 0.3 * sp and tb[1] - 0.3 * sp <= h.cy <= tb[3] + 0.3 * sp for tb in mid_time_boxes):
            continue
        if any(a.x0 - 0.4 * sp <= h.cx <= a.x1 + 0.4 * sp and a.y0 - 0.4 * sp <= h.cy <= a.y1 + 0.4 * sp for _, a in accs):
            continue
        if any(it.kind == "rest" and it.bbox[0] - 0.4 * sp <= h.cx <= it.bbox[2] + 0.4 * sp and it.bbox[1] - 0.4 * sp <= h.cy <= it.bbox[3] + 0.4 * sp for it in res.items):
            continue
        it = _make_note(staff, None, h, base, ledgers, res, src)
        if it is not None:
            notes.append(it)

    # Recover beams that sit directly on a staff line (where line removal thinned them below _count_flags's
    # 0.15*sp run threshold): two solid same-stem notes in one wide component with ink bridging their stem tips.
    comp_by_id = {c.id: c for c in content}
    for nb in notes:
        if nb.hollow or nb.flags != 0 or nb.stem not in ("up", "down") or id(nb) not in note_tips:
            continue
        cb = comp_by_id.get(nb.comp)
        if cb is None or cb.w < 2.0 * sp:
            continue
        tx1, ty1 = note_tips[id(nb)]
        for na in notes:
            if na is nb or na.comp != nb.comp or na.hollow or na.stem != nb.stem or id(na) not in note_tips:
                continue
            if abs(na.x - nb.x) < 1.2 * sp:
                continue
            tx2, ty2 = note_tips[id(na)]
            x_lo = max(0, int(round(min(tx1, tx2))) - cb.x0)
            x_hi = min(cb.w - 1, int(round(max(tx1, tx2))) - cb.x0)
            if x_hi - x_lo < max(4, int(0.8 * sp)):
                continue
            band_r = max(2, int(round(0.45 * sp)))
            hit = 0
            total = x_hi - x_lo + 1
            for rx in range(x_lo, x_hi + 1):
                t_frac = (rx - x_lo) / max(1, x_hi - x_lo)
                y_line = (ty1 + t_frac * (ty2 - ty1)) if tx1 <= tx2 else (ty2 + t_frac * (ty1 - ty2))
                ry0 = max(0, int(round(y_line)) - cb.y0 - band_r)
                ry1 = min(cb.h, int(round(y_line)) - cb.y0 + band_r + 1)
                if ry1 > ry0 and cb.mask[ry0:ry1, rx].any():
                    hit += 1
            if hit >= 0.78 * total:
                nb.flags = max(1, na.flags)
                nb.duration = Fraction(1, 4 * 2**nb.flags)
                break

    # Reattach notes whose stem tip was severed by staff-line removal from an adjacent beamed component.
    beamed_notes = [n for n in notes if not n.hollow and n.flags >= 1 and n.stem in ("up", "down") and n.comp in comp_by_id and comp_by_id[n.comp].w >= 2.2 * sp]
    if beamed_notes:
        for nb in notes:
            if nb.hollow or nb.flags != 0 or nb.stem not in ("up", "down") or id(nb) not in note_tips:
                continue
            tx, ty = note_tips[id(nb)]
            for na in beamed_notes:
                if na.stem != nb.stem or na.comp == nb.comp:
                    continue
                ca = comp_by_id[na.comp]
                if not (ca.x0 - 0.65 * sp <= tx <= ca.x1 + 0.65 * sp):
                    continue
                # Must actually reach over nb's horizontal span (beam extends across the neighbour note)
                if not (ca.x1 >= nb.bbox[0] - 0.2 * sp and ca.x0 <= nb.bbox[2] + 0.2 * sp):
                    continue
                # Check ink of ca near nb's stem tip (tx, ty)
                rx0 = max(0, int(np.floor(tx - 0.65 * sp)) - ca.x0)
                rx1 = min(ca.w, int(np.ceil(tx + 0.65 * sp)) - ca.x0 + 1)
                ry0 = max(0, int(np.floor(ty - 0.8 * sp)) - ca.y0)
                ry1 = min(ca.h, int(np.ceil(ty + 0.8 * sp)) - ca.y0 + 1)
                if rx1 > rx0 and ry1 > ry0 and ca.mask[ry0:ry1, rx0:rx1].any():
                    nb.flags = na.flags
                    nb.duration = Fraction(1, 4 * 2**nb.flags)
                    break

    tri_groups = _triplet_groups(
        notes + [i for i in res.items if i.kind == "rest"],
        tri_digits, tri_brackets, sp, other, res, bars, content=content, comp_heads=comp_heads,
    )

    for kind, c in accs:
        above_staff = c.y1 <= staff.top + 0.1 * sp
        if above_staff:
            # Chord symbols (Bb, Eb, F#, H) sit above the staff in a text line; reject if a text
            # character stands immediately adjacent on the same baseline or no high note follows closely.
            in_chord_text = any(
                o.id != c.id
                and not comp_heads.get(o.id)
                and 0.45 * sp <= o.h <= 2.6 * sp
                and 0.15 * sp <= o.w <= 2.4 * sp
                and min(o.y1, c.y1) - max(o.y0, c.y0) >= 0.35 * min(o.h, c.h)
                and -0.15 * sp <= max(c.x0 - o.x1, o.x0 - c.x1) <= 0.65 * sp
                for o in content
            )
            if in_chord_text:
                continue
        target = _nearest_note(notes, c, sp, kind=kind)
        if above_staff and target is not None:
            ny = (target.bbox[1] + target.bbox[3]) / 2.0
            if ny > staff.top + 0.2 * sp or abs(ny - c.cy) > 0.9 * sp:
                target = None
        if target is None:
            if above_staff:
                continue
            diag("ORPHAN_ACCIDENTAL", "warning", f"accidental {kind!r} with no note to its right", c)
            _mark(res, "accidental", c.bbox, kind + "?", 0.0)
        else:
            target.accidental = kind
            _mark(res, "accidental", c.bbox, kind, 1.0)
    note_dots: dict[int, list[Comp]] = {}
    for c in dots:
        target = _note_for_dot(notes, c, sp)
        if target is not None and target.duration is not None:
            prev_dots = note_dots.setdefault(id(target), [])
            # A single dot split across a staff line yields two vertically stacked halves at the same x;
            # genuine double dots stand side by side horizontally (> 0.4 sp apart).
            if any(abs(c.cx - p.cx) <= 0.4 * sp for p in prev_dots):
                continue
            prev_dots.append(c)
            target.dots += 1
            _mark(res, "dot", c.bbox, ".", 1.0)
    for it in notes:
        if it.duration is not None:
            it.duration = _dotted(it.duration, it.dots)
    ties.extend(_merge_arc_fragments(frags, sp))
    unmatched = [c for c in ties if not _apply_tie(res, notes, c, sp, diag, staff=staff)]
    _tie_from_halves(
        res,
        notes,
        bars,
        [c for c in frags if c.w >= 0.35 * sp] + unmatched,
        staff,
        sp,
    )
    _detect_touching_arcs(res, notes, bars, {c.id: c for c in comps}, frags + unmatched, staff, sp)

    # several heads in one column: two voices on one staff (or a chord); keep the voice that was asked for, warn once
    notes.sort(key=lambda i: i.x)
    cols: list[list[Item]] = []
    for it in notes:
        if cols:
            prev = cols[-1][-1]
            dx = abs(cols[-1][0].x - it.x)
            is_same_col = dx <= 0.8 * sp
            # Two voices a harmonic second, side-by-side unison, or displaced opposing-stem third apart
            # are offset horizontally by ~1 notehead width (~1.0-1.45 sp).
            is_offset_pair = (
                not is_same_col
                and dx <= 1.45 * sp
                and it.pos is not None
                and prev.pos is not None
                and (
                    (
                        abs(it.pos - prev.pos) <= 1
                        and (
                            (it.comp >= 0 and it.comp == prev.comp)
                            or (it.stem is not None and prev.stem is not None and it.stem != prev.stem)
                        )
                    )
                    or (
                        abs(it.pos - prev.pos) <= 2
                        and it.stem is not None
                        and prev.stem is not None
                        and it.stem != prev.stem
                        and ((it.stem == "up" and it.pos > prev.pos) or (prev.stem == "up" and prev.pos > it.pos))
                    )
                )
            )
            if is_same_col or is_offset_pair:
                cols[-1].append(it)
                continue
        cols.append([it])

    # Detect opposing-stem two-voice polyphony (e.g. SATB: soprano/tenor stems up, alto/bass stems down).
    opp_cols = 0
    ordered_opp = 0
    for col in cols:
        if len(col) < 2:
            continue
        ups = [n for n in col if n.stem == "up" and n.pos is not None]
        dns = [n for n in col if n.stem == "down" and n.pos is not None]
        if ups and dns:
            opp_cols += 1
            if max(n.pos for n in ups) >= min(n.pos for n in dns):
                ordered_opp += 1
    bar_xs = sorted(b.x for b in bar_items)

    def _bar_idx(x: float) -> int:
        bi = 0
        for bx in bar_xs:
            if x > bx:
                bi += 1
            else:
                break
        return bi

    # Also detect staggered opposing-stem bars where an upper voice (stem up) and a lower voice (stem down)
    # are horizontally offset within the same measure (inverted relative to monophonic stem direction rules).
    staggered_opp = 0
    for i_c, col_a in enumerate(cols):
        if len(col_a) != 1:
            continue
        na = col_a[0]
        if na.stem not in ("up", "down") or na.pos is None:
            continue
        ba = _bar_idx(na.x)
        for col_b in cols[i_c + 1 :]:
            nb = col_b[0]
            if nb.x - na.x > 2.8 * sp or _bar_idx(nb.x) != ba:
                break
            if len(col_b) != 1 or nb.stem not in ("up", "down") or nb.stem == na.stem or nb.pos is None:
                continue
            up_n, dn_n = (na, nb) if na.stem == "up" else (nb, na)
            if up_n.pos >= dn_n.pos + 1 and (up_n.pos >= 4 or dn_n.pos <= 3):
                staggered_opp += 1
                break
    multi_cols = sum(1 for col in cols if len(col) > 1)
    # In monophonic notation, notes well below the middle line (pos <= 2) take upward stems and
    # notes well above it (pos >= 6) take downward stems; inverted stems indicate opposing-voice SATB.
    inverted_stems = sum(
        1 for col in cols if len(col) == 1 and col[0].pos is not None
        and ((col[0].stem == "down" and col[0].pos <= 2) or (col[0].stem == "up" and col[0].pos >= 6))
    )
    opposing_voices = (
        (opp_cols >= 2 and ordered_opp >= 0.75 * opp_cols)
        or (opp_cols + staggered_opp >= 2 and (opp_cols == 0 or ordered_opp >= 0.75 * opp_cols))
        or (multi_cols >= 2 and staggered_opp >= 1 and (opp_cols == 0 or ordered_opp >= 0.75 * opp_cols))
        or (opp_cols >= 1 and ordered_opp == opp_cols and inverted_stems >= 2)
        or (multi_cols >= 2 and opp_cols >= 1 and ordered_opp == opp_cols and inverted_stems >= 1)
    )

    want_stem = "up" if voice == "top" else "down"
    other_stem = "down" if voice == "top" else "up"
    want_notes_by_bar: dict[int, list[tuple[int, Fraction]]] = {}
    if opposing_voices:
        for col in cols:
            for n in col:
                if n.stem == want_stem and not n.both_stems and n.pos is not None:
                    want_notes_by_bar.setdefault(_bar_idx(n.x), []).append((n.pos, n.duration or Fraction(0)))
    merged: list[Item] = []
    columns = 0
    last_kept_bar = -1
    last_kept_dur = Fraction(0)
    last_kept_pos: Optional[int] = None
    last_kept_from_multi = False
    for col in cols:
        if len(col) > 1:
            columns += 1
            if opposing_voices:
                matching = [n for n in col if n.stem == want_stem or n.both_stems]
                pool = matching if matching else col
            else:
                pool = col
            keep = max(pool, key=lambda n: n.pos if n.pos is not None else -99) if voice == "top" else min(pool, key=lambda n: n.pos if n.pos is not None else 99)
            for drop in col:
                if drop is not keep:
                    keep.notes.append(f"dropped {'lower' if voice == 'top' else 'upper'} note pos {drop.pos}")
            merged.append(keep)
            last_kept_bar = _bar_idx(keep.x)
            last_kept_dur = keep.duration or Fraction(0)
            last_kept_pos = keep.pos
            last_kept_from_multi = True
        else:
            it = col[0]
            b_idx = _bar_idx(it.x)
            if opposing_voices and it.stem is None and it.duration is not None and it.duration >= Fraction(1) and it.pos is not None:
                # A stemless whole note sitting in the other voice's register while our voice has
                # active stemmed notes in the same measure belongs to the other voice (e.g. Soprano/Tenor
                # holds a whole note while Alto/Bass moves below it).
                bar_wants = want_notes_by_bar.get(b_idx, [])
                if bar_wants:
                    w_pos = [p for p, _ in bar_wants]
                    w_dur = sum((d for _, d in bar_wants), Fraction(0))
                    if voice == "bottom" and (max(w_pos) <= it.pos - 3 or (max(w_pos) <= it.pos - 1 and w_dur >= Fraction(1, 2))):
                        continue
                    if voice == "top" and (min(w_pos) >= it.pos + 3 or (min(w_pos) >= it.pos + 1 and w_dur >= Fraction(1, 2))):
                        continue
            if not it.both_stems and it.stem == other_stem:
                if opposing_voices:
                    # On an opposing-stem polyphonic staff, a lone opposite-stem note belongs to the other
                    # voice when our voice is already sustaining a longer note in the same measure, OR when
                    # its pitch sits on the other voice's side of the staff (not a natural solo-stem flip).
                    sustaining_same_bar = (
                        b_idx == last_kept_bar
                        and (last_kept_dur >= Fraction(3, 8) or (it.duration is not None and last_kept_dur > it.duration))
                    )
                    natural_solo_flip = (
                        (voice == "top" and it.pos is not None and it.pos >= 6)
                        or (voice == "bottom" and it.pos is not None and it.pos <= 2)
                    )
                    if sustaining_same_bar or not natural_solo_flip:
                        continue
                elif (
                    last_kept_from_multi
                    and b_idx == last_kept_bar
                    and last_kept_dur >= Fraction(1)
                    and last_kept_pos is not None
                    and it.pos is not None
                    and ((voice == "top" and it.pos <= last_kept_pos - 2) or (voice == "bottom" and it.pos >= last_kept_pos + 2))
                ):
                    # Sustaining whole note in a split measure (e.g. tenor holds whole note while bass moves underneath)
                    continue
            merged.append(it)
            last_kept_bar = b_idx
            last_kept_dur = it.duration or Fraction(0)
            last_kept_pos = it.pos
            last_kept_from_multi = False
    if columns:
        which = "highest" if voice == "top" else "lowest"
        diag("CHORD_OR_POLYPHONY", "warning",
             f"{columns} column(s) with several note heads (two voices on one staff?); the {which} note is taken as the melody "
             f"(--voice {'bottom' if voice == 'top' else 'top'} reads the other voice)", None)
    elif not opposing_voices:
        # On a single-voice staff, an eighth-rest shape standing at the exact same x column directly
        # under/over a notehead is a curved slur end or ornament fragment, never a simultaneous rest.
        res.items = [
            it for it in res.items
            if not (
                it.kind == "rest"
                and it.duration == Fraction(1, 8)
                and any(abs(n.x - it.x) <= 0.65 * sp for n in merged)
            )
        ]
    for group in tri_groups:  # three columns sound as two: every duration is two thirds of what is written
        for col in group:
            for it in col:
                if it.duration is not None:
                    it.duration = it.duration * Fraction(2, 3)
                    it.tuplet = (3, 2)
    following = sorted(merged + [i for i in res.items if i.kind == "rest"], key=lambda i: i.x)
    for g in sorted(graces, key=lambda i: i.x):
        nxt = next((i for i in following if i.x > g.x + 0.3 * sp), None)
        if nxt is not None and nxt.kind == "note" and nxt.x - g.x <= 5.0 * sp:
            nxt.graces.append(g)
        else:
            diag("GRACE_NOTE_ORPHAN", "info", "grace note with no note after it; ignored")
    res.items.extend(merged)
    note_rest = sorted(merged + [i for i in res.items if i.kind == "rest"], key=lambda i: i.x)
    for arc, dot in fermatas:
        target = min((it for it in note_rest if abs(it.x - dot.cx) <= 1.2 * sp),
                     key=lambda it: abs(it.x - dot.cx), default=None)
        if target is not None:
            target.fermata = True
            fb = (min(arc.x0, dot.x0), min(arc.y0, dot.y0), max(arc.x1, dot.x1), max(arc.y1, dot.y1))
            _mark(res, "fermata", fb, "fermata")
    for vx0, vy0, vx1, vy1, vnum in volta_brackets:
        b_match = min((b for b in bar_items if abs(b.x - vx0) <= 2.0 * sp),
                      key=lambda b: abs(b.x - vx0), default=None)
        if b_match is not None:
            b_match.volta = vnum
            left_x = b_match.x
        else:
            it_match = next((it for it in note_rest if it.x >= vx0 - 0.5 * sp), None)
            if it_match is not None:
                it_match.volta = vnum
            left_x = float(vx0)
        for b in bar_items:
            if left_x + 2.0 * sp < b.x < vx1 - 2.0 * sp:
                b.volta = vnum
        _mark(res, "volta", (vx0, vy0, vx1, vy1), f"{vnum}.")
    for sx, sbbox in segnos:
        b_match = min((b for b in bar_items if abs(b.x - sx) <= 2.0 * sp),
                      key=lambda b: abs(b.x - sx), default=None)
        if b_match is not None:
            b_match.segno = True
        else:
            it_match = next((it for it in note_rest if it.x >= sx - 0.5 * sp), None)
            if it_match is not None:
                it_match.segno = True
        _mark(res, "segno", sbbox, "segno")
    for it in bar_items:
        res.items.append(it)
        _mark(res, "bar", it.bbox, it.bar_kind)
    res.items.sort(key=lambda i: i.x)
    return res


def _detect_repeat_bars(bars: list[Comp], content: list[Comp], header_end: float, staff: Staff) -> tuple[list[Item], set[int]]:
    """Group adjacent barlines into single/double bars and classify repeat signs (:|, |:, :|:) by their dots."""
    sp = staff.spacing
    valid = sorted((c for c in bars if c.x0 >= header_end - 0.5 * sp), key=lambda c: c.x0)
    clusters: list[list[Comp]] = []
    for c in valid:
        if clusters and c.cx - clusters[-1][-1].cx <= 1.5 * sp:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    y_top = (staff.lines[1] + staff.lines[2]) / 2
    y_bot = (staff.lines[2] + staff.lines[3]) / 2
    dots = [c for c in content if 0.15 * sp <= c.w <= 0.7 * sp and 0.15 * sp <= c.h <= 0.7 * sp
            and (abs(c.cy - y_top) <= 0.45 * sp or abs(c.cy - y_bot) <= 0.45 * sp)]

    def _dot_pair(xa: float, xb: float) -> list[Comp]:
        cands = [d for d in dots if xa <= d.cx <= xb]
        tops = [d for d in cands if abs(d.cy - y_top) <= 0.45 * sp]
        bots = [d for d in cands if abs(d.cy - y_bot) <= 0.45 * sp]
        for t in tops:
            for b in bots:
                if abs(t.cx - b.cx) <= 0.4 * sp:
                    return [t, b]
        return []

    items: list[Item] = []
    used_dots: set[int] = set()
    for grp in clusters:
        bx0 = min(c.x0 for c in grp)
        bx1 = max(c.x1 for c in grp)
        by0 = min(c.y0 for c in grp)
        by1 = max(c.y1 for c in grp)
        kind = "|"
        if len(grp) >= 2 or bx1 - bx0 >= 0.40 * sp:
            left = _dot_pair(bx0 - 1.5 * sp, bx0)
            right = _dot_pair(bx1, bx1 + 1.5 * sp)
            if left and right:
                kind = ":|:"
            elif left:
                kind = ":|"
            elif right:
                kind = "|:"
            for d in left + right:
                used_dots.add(d.id)
        items.append(Item("bar", (bx0 + bx1) / 2, (bx0, by0, bx1, by1), 1.0, grp[0].id, bar_kind=kind))
    return items, used_dots


def _detect_fermatas(content: list[Comp], staff: Staff) -> tuple[list[tuple[Comp, Comp]], set[int]]:
    """Detect fermatas (curved arc + centered dot) above or below the staff."""
    sp = staff.spacing
    arcs = [c for c in content
            if 1.0 * sp <= c.w <= 2.8 * sp and 0.35 * sp <= c.h <= 1.4 * sp and c.w >= 1.3 * c.h
            and c.area / (c.w * c.h) <= 0.65
            and ((staff.top - 5.0 * sp <= c.cy <= staff.top - 0.2 * sp)
                 or (staff.bottom + 0.2 * sp <= c.cy <= staff.bottom + 5.0 * sp))]
    dots = [c for c in content
            if 0.15 * sp <= c.w <= 0.65 * sp and 0.15 * sp <= c.h <= 0.65 * sp
            and c.area / (c.w * c.h) >= 0.40]
    found: list[tuple[Comp, Comp]] = []
    used: set[int] = set()
    for arc in arcs:
        h, w = arc.mask.shape
        if h < 3 or w < 5:
            continue
        top_mid = float(arc.mask[: max(1, h // 3), w // 3 : 2 * w // 3].mean())
        bot_mid = float(arc.mask[2 * h // 3 :, w // 3 : 2 * w // 3].mean())
        upright_shape = top_mid >= 0.30 and bot_mid <= 0.25
        inverted_shape = bot_mid >= 0.30 and top_mid <= 0.25
        if not (upright_shape or inverted_shape):
            continue
        for dot in dots:
            if dot.id in used or abs(arc.cx - dot.cx) > 0.45 * sp:
                continue
            if upright_shape and arc.y0 <= dot.y0 and dot.y1 <= arc.y1 + 0.5 * sp and dot.cy >= arc.y0 + 0.35 * arc.h:
                found.append((arc, dot))
                used.update((arc.id, dot.id))
                break
            if inverted_shape and arc.y1 >= dot.y1 and dot.y0 >= arc.y0 - 0.5 * sp and dot.cy <= arc.y1 - 0.35 * arc.h:
                found.append((arc, dot))
                used.update((arc.id, dot.id))
                break
    return found, used


def _read_volta_digit(c: Comp, sp: float) -> Optional[int]:
    """Match a small component inside a volta bracket against digits 1..4."""
    if not (0.6 * sp <= c.h <= 2.5 * sp and 0.2 * sp <= c.w <= 2.0 * sp):
        return None
    ranked = cvdigits.classify_digit(c.mask)
    if ranked and ranked[0][1] >= 0.65 and ranked[0][0] in ("1", "2", "3", "4"):
        return int(ranked[0][0])
    return None


def _extract_volta_barlines(content: list[Comp], staff: Staff) -> list[Comp]:
    """Recover staff barlines that merged into the left/right vertical drop of a volta bracket."""
    sp = staff.spacing
    out: list[Comp] = []
    next_id = -1
    top_rows = max(2, int(round(0.35 * sp)))
    left_cols = max(2, int(round(0.35 * sp)))
    strip_w = max(2, int(round(0.6 * sp)))
    for c in content:
        if not (staff.top - 7.5 * sp <= c.y0 <= staff.top - 0.8 * sp):
            continue
        if not (staff.bottom - 0.35 * sp <= c.y1 <= staff.bottom + 0.5 * sp):
            continue
        if c.w < 3.0 * sp or c.area / (c.w * c.h) > 0.22:
            continue
        top_cov = float(c.mask[:top_rows, :].any(axis=0).mean())
        hook_rows = min(c.h, max(top_rows + 1, int(round(2.0 * sp))))
        left_cov = float(c.mask[:hook_rows, :left_cols].any(axis=1).mean())
        interior = c.mask[top_rows:hook_rows, left_cols : max(left_cols + 1, c.w - left_cols)]
        if top_cov < 0.75 or left_cov < 0.60 or (interior.size > 0 and float(interior.mean()) > 0.05):
            continue
        ys0 = max(0, int(round(staff.top)) - c.y0)
        ys1 = min(c.h, int(round(staff.bottom)) - c.y0 + 1)
        if ys1 - ys0 < 0.85 * staff.height:
            continue
        for x_off in (0, max(0, c.w - strip_w)):
            sub = c.mask[ys0:ys1, x_off : min(c.w, x_off + strip_w)]
            cols = np.where(sub.any(axis=0))[0]
            if not len(cols):
                continue
            ca, cb = int(cols[0]), int(cols[-1]) + 1
            sub_trim = sub[:, ca:cb]
            if sub_trim.shape[1] > 0.8 * sp:
                continue
            if max(longest_run(sub_trim[:, x]) for x in range(sub_trim.shape[1])) < 0.9 * sub_trim.shape[0]:
                continue
            bx0 = c.x0 + x_off + ca
            bx1 = c.x0 + x_off + cb
            by0 = c.y0 + ys0
            by1 = c.y0 + ys1
            out.append(Comp(next_id, bx0, by0, bx1, by1, int(sub_trim.sum()), sub_trim))
            next_id -= 1
    return out


def _extract_tie_merged_barlines(
    content: list[Comp],
    comp_heads: dict[int, list[Head]],
    all_holes: list[Head],
    split_acc_ids: set[int],
    staff: Staff,
) -> tuple[list[Comp], set[int], list[Comp]]:
    """Recover full-staff barlines that merged with a thin horizontal tie/slur arc crossing them.

    Returns (recovered_bars, skipped_comp_ids, leftover_arc_fragments).
    """
    sp = staff.spacing
    bars_out: list[Comp] = []
    skip_out: set[int] = set()
    frags_out: list[Comp] = []
    next_id = -1001
    for c in content:
        if c.id in split_acc_ids or comp_heads.get(c.id):
            continue
        if c.w <= 1.0 * sp or c.w > 12.0 * sp:
            continue
        if not (c.y0 <= staff.top + 0.35 * sp and c.y1 >= staff.bottom - 0.35 * sp):
            continue
        ys0 = max(0, int(round(staff.top)) - c.y0)
        ys1 = min(c.h, int(round(staff.bottom)) - c.y0 + 1)
        if ys1 - ys0 < 0.85 * staff.height:
            continue
        sub = c.mask[ys0:ys1, :]
        runs = [longest_run(sub[:, x]) for x in range(c.w)]
        tall_cols = [x for x, r in enumerate(runs) if r >= 0.9 * sub.shape[0]]
        if not tall_cols:
            continue
        # Group contiguous tall columns into barline stripe(s)
        stripes: list[tuple[int, int]] = []
        s0 = s1 = tall_cols[0]
        for x in tall_cols[1:]:
            if x <= s1 + 1:
                s1 = x
            else:
                stripes.append((s0, s1 + 1))
                s0 = s1 = x
        stripes.append((s0, s1 + 1))
        if len(stripes) != 1:
            continue
        ca, cb = stripes[0]
        if cb - ca > max(3, int(round(0.45 * sp))):
            continue
        bx_mid = c.x0 + (ca + cb) / 2.0
        # Barline must not extend far outside the staff (rejects volta brackets / clefs)
        col_ys = np.nonzero(c.mask[:, ca:cb].any(axis=1))[0]
        if not len(col_ys):
            continue
        if c.y0 + int(col_ys[0]) < staff.top - 0.7 * sp or c.y0 + int(col_ys[-1]) > staff.bottom + 0.7 * sp:
            continue
        # Must not sit next to a hollow notehead (which would mean it is a half-note stem)
        if any(abs(h.cx - bx_mid) <= 1.2 * sp for h in all_holes):
            continue
        # Everything outside the barline stripe must be thin horizontal arc ink (a tie/slur), not a stem/rest
        outside_max_run = 0
        pad_c = max(2, int(round(0.2 * sp)))
        for x in range(c.w):
            if ca - pad_c <= x < cb + pad_c:
                continue
            r = longest_run(c.mask[:, x])
            if r > outside_max_run:
                outside_max_run = r
        if outside_max_run > 0.65 * sp:
            continue
        bar_mask = sub[:, ca:cb].copy()
        bars_out.append(Comp(next_id, c.x0 + ca, c.y0 + ys0, c.x0 + cb, c.y0 + ys1, int(bar_mask.sum()), bar_mask))
        next_id -= 1
        skip_out.add(c.id)
        # Preserve the horizontal tie/slur pieces on either side of the barline
        arc_mask = c.mask.copy()
        arc_mask[:, max(0, ca - 1) : min(c.w, cb + 1)] = False
        n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(arc_mask.astype(np.uint8) * 255, connectivity=8)
        for ci in range(1, n_cc):
            fx, fy, fw, fh, fa = (int(v) for v in stats[ci])
            if fw >= 0.3 * sp and fh <= 1.3 * sp and fa >= 4:
                frags_out.append(Comp(next_id, c.x0 + fx, c.y0 + fy, c.x0 + fx + fw, c.y0 + fy + fh, fa, lab[fy : fy + fh, fx : fx + fw] == ci))
                next_id -= 1
    return bars_out, skip_out, frags_out


def _detect_voltas(content: list[Comp], bar_items: list[Item], staff: Staff) -> tuple[list[tuple[int, int, int, int, int]], set[int]]:
    """Detect volta ending brackets (1., 2., ...) above the staff."""
    sp = staff.spacing
    brackets: list[Comp] = []
    for c in content:
        if not (staff.top - 7.5 * sp <= c.y0 <= staff.top - 0.8 * sp):
            continue
        if c.w < 3.0 * sp or c.h < 0.8 * sp:
            continue
        if c.area / (c.w * c.h) > 0.22:
            continue
        top_rows = max(2, int(round(0.35 * sp)))
        left_cols = max(2, int(round(0.35 * sp)))
        top_cov = float(c.mask[:top_rows, :].any(axis=0).mean())
        if c.y1 > staff.top + 0.2 * sp or c.h > 2.5 * sp:
            # Allow a volta bracket whose right vertical drop merges with a staff barline.
            if c.y1 > staff.bottom + 0.5 * sp:
                continue
            hook_rows = min(c.h, max(top_rows + 1, int(round(2.0 * sp))))
            left_cov = float(c.mask[:hook_rows, :left_cols].any(axis=1).mean())
            interior = c.mask[top_rows:hook_rows, left_cols : max(left_cols + 1, c.w - left_cols)]
            if top_cov >= 0.75 and left_cov >= 0.60 and (interior.size == 0 or float(interior.mean()) <= 0.05):
                brackets.append(c)
            continue
        left_cov = float(c.mask[:, :left_cols].any(axis=1).mean())
        if top_cov >= 0.75 and left_cov >= 0.60:
            brackets.append(c)
    brackets.sort(key=lambda c: c.x0)
    used: set[int] = set(b.id for b in brackets)
    out: list[tuple[int, int, int, int, int]] = []
    repeat_ends = [b for b in bar_items if b.bar_kind in (":|", ":|:")]
    next_num = 1
    for br in brackets:
        digit = None
        for c in content:
            if c.id in used:
                continue
            if br.x0 <= c.cx <= br.x0 + 3.5 * sp and br.y0 <= c.cy <= min(br.y0 + 3.5 * sp, staff.top - 0.3 * sp):
                if c.h <= 2.5 * sp and c.w <= 2.0 * sp:
                    used.add(c.id)
                if digit is None:
                    d = _read_volta_digit(c, sp)
                    if d is not None:
                        digit = d
        if digit is None:
            if any(abs(b.x - br.x1) <= 2.0 * sp for b in repeat_ends):
                digit = 1
            elif any(abs(b.x - br.x0) <= 2.0 * sp for b in repeat_ends):
                digit = 2
            else:
                digit = next_num
        next_num = digit + 1
        out.append((br.x0, br.y0, br.x1, br.y1, digit))
    return out, used


def _detect_segno(content: list[Comp], staff: Staff) -> tuple[list[tuple[float, tuple[int, int, int, int]]], set[int]]:
    """Detect segno glyphs above the staff (S-shape flanked by two small dots)."""
    sp = staff.spacing
    dots = [c for c in content
            if 0.15 * sp <= c.w <= 0.45 * sp and 0.15 * sp <= c.h <= 0.45 * sp
            and c.area / (c.w * c.h) >= 0.40]
    found: list[tuple[float, tuple[int, int, int, int]]] = []
    used: set[int] = set()
    for c in content:
        if not (staff.top - 4.5 * sp <= c.cy <= staff.top - 0.5 * sp):
            continue
        if not (1.2 * sp <= c.h <= 2.8 * sp and 0.7 * sp <= c.w <= 2.0 * sp):
            continue
        left_d = next((d for d in dots if d.id not in used and c.x0 - 0.6 * sp <= d.cx <= c.x0 + 0.3 * sp and abs(d.cy - c.cy) <= 0.5 * sp), None)
        right_d = next((d for d in dots if d.id not in used and c.x1 - 0.3 * sp <= d.cx <= c.x1 + 0.6 * sp and abs(d.cy - c.cy) <= 0.5 * sp), None)
        if left_d is not None and right_d is not None:
            bbox = (min(c.x0, left_d.x0), min(c.y0, left_d.y0, right_d.y0),
                    max(c.x1, right_d.x1), max(c.y1, left_d.y1, right_d.y1))
            found.append((c.cx, bbox))
            used.update((c.id, left_d.id, right_d.id))
    return found, used


def _detect_mid_clefs(
    content: list[Comp],
    bar_items: list[Item],
    skip_ids: set[int],
    comp_heads: dict[int, list[Head]],
    staff: Staff,
    res: StaffResult,
) -> tuple[list[Item], set[int]]:
    """Detect mid-system treble or bass clef changes."""
    sp = staff.spacing
    items: list[Item] = []
    used: set[int] = set()
    for c in content:
        if c.id in skip_ids or c.id in used:
            continue
        near_bar_after = next((b for b in bar_items if 0 < c.x0 - b.bbox[2] <= 2.8 * sp), None)
        near_bar_before = next((b for b in bar_items if 0 < b.bbox[0] - c.x1 <= 2.2 * sp), None)

        # Mid-system treble clef: tall glyph extending both above and below the staff with a central vertical spine
        if (5.0 * sp <= c.h <= 8.5 * sp and 0.9 * sp <= c.w <= 3.5 * sp
                and c.y0 <= staff.top - 0.4 * sp and c.y1 >= staff.bottom + 0.2 * sp
                and not comp_heads.get(c.id, [])):
            mid_st = [x for x, _r in strokes(c, 0.50) if 0.25 * c.w <= x <= 0.75 * c.w]
            if mid_st:
                emit_x = (near_bar_before.x + 0.01) if near_bar_before is not None else c.cx
                items.append(Item("clef_change", emit_x, c.bbox, 0.9, c.id, clef="treble"))
                used.add(c.id)
                comp_heads[c.id] = []
                _mark(res, "clef", c.bbox, "treble (mid)", 0.9)
                continue

        # Mid-system bass clef: upper-staff curved body + two dots (or top-heavy next to barline)
        if (2.0 * sp <= c.h <= 4.3 * sp and 0.8 * sp <= c.w <= 3.0 * sp
                and staff.top - 0.6 * sp <= c.y0 <= staff.lines[1] + 0.5 * sp
                and c.y1 <= staff.bottom + 0.6 * sp
                and not strokes(c, 0.70)
                and not any(h.hollow for h in comp_heads.get(c.id, []))):
            dots_r = [
                d for d in content
                if d.id != c.id and d.id not in skip_ids and d.id not in used
                and 0 < d.x0 - c.x1 <= 1.0 * sp
                and 0.12 * sp <= d.w <= 0.65 * sp and 0.12 * sp <= d.h <= 0.65 * sp
            ]
            top_d = [d for d in dots_r if staff.lines[0] - 0.3 * sp <= d.cy <= staff.lines[1] + 0.1 * sp]
            bot_d = [d for d in dots_r if staff.lines[1] - 0.1 * sp <= d.cy <= staff.lines[2] + 0.3 * sp]
            dot_pair = next(((td, bd) for td in top_d for bd in bot_d if abs(td.cx - bd.cx) <= 0.5 * sp), None)
            top_ink = int(c.mask[: max(1, c.h // 2), :].sum())
            bot_ink = int(c.mask[c.h // 2 :, :].sum())
            top_heavy = (
                top_ink >= 1.35 * max(1, bot_ink)
                and c.cy < staff.lines[2] + 0.1 * sp
                and c.w >= 1.35 * sp
                and c.y0 <= staff.top + 0.35 * sp
                and c.y1 <= staff.lines[3] + 0.5 * sp
                and _classify_rest(c, staff) is None
            )
            if dot_pair is not None or (not comp_heads.get(c.id, []) and (near_bar_after is not None or near_bar_before is not None) and top_heavy):
                emit_x = (near_bar_before.x + 0.01) if near_bar_before is not None else c.cx
                items.append(Item("clef_change", emit_x, c.bbox, 0.85, c.id, clef="bass"))
                used.add(c.id)
                comp_heads[c.id] = []
                if dot_pair is not None:
                    used.add(dot_pair[0].id)
                    used.add(dot_pair[1].id)
                    comp_heads[dot_pair[0].id] = []
                    comp_heads[dot_pair[1].id] = []
                _mark(res, "clef", c.bbox, "bass (mid)", 0.85)
    return items, used


def _detect_mid_key_changes(
    content: list[Comp],
    bar_items: list[Item],
    double_bars: list[tuple[int, int]],
    skip_ids: set[int],
    heads_of,
    staff: Staff,
    res: StaffResult,
) -> tuple[list[Item], set[int]]:
    """Detect mid-system key-signature changes following a barline or double barline."""
    sp = staff.spacing
    items: list[Item] = []
    used: set[int] = set()
    for bi in bar_items:
        is_double = any(x0 - 0.2 * sp <= bi.x <= x1 + 0.2 * sp for x0, x1 in double_bars)
        last_x1 = float(bi.bbox[2])
        start_idx = next((k for k, c in enumerate(content) if c.x0 >= last_x1 - 0.2 * sp), None)
        if start_idx is None:
            continue
        accs_seq: list[tuple[str, Comp, list[int]]] = []
        idx = start_idx
        while idx < len(content):
            c = content[idx]
            if c.id in skip_ids or c.id in used:
                # A mid-system clef right after the barline precedes the new key signature
                if not accs_seq and c.x0 - last_x1 <= 3.0 * sp and c.y1 >= staff.top and c.y0 <= staff.bottom:
                    last_x1 = max(last_x1, float(c.x1))
                idx += 1
                continue
            if c.cy < staff.top - 1.2 * sp or c.cy > staff.bottom + 1.2 * sp:
                idx += 1
                continue
            if c.x0 - last_x1 > 2.5 * sp:
                break
            kind = classify_accidental(c, sp)
            advance = 1
            orig_ids = [c.id]
            if kind is None and idx + 1 < len(content) and content[idx + 1].id not in skip_ids:
                m = _try_merge_accidental(c, content[idx + 1], sp)
                if m is not None:
                    kind, c = m
                    advance = 2
                    orig_ids = [content[idx].id, content[idx + 1].id]
            if kind in ("#", "b", "n"):
                nxt = next(
                    (content[k] for k in range(idx + advance, len(content))
                     if content[k].id not in skip_ids and staff.top - 1.5 * sp <= content[k].cy <= staff.bottom + 1.5 * sp),
                    None,
                )
                if not accs_seq and not is_double and nxt is not None and heads_of(nxt) and nxt.x0 - c.x1 <= 1.5 * sp:
                    break  # single accidental on the first note after a single barline
                accs_seq.append((kind, c, orig_ids))
                last_x1 = float(c.x1)
                idx += advance
                continue
            break
        if not accs_seq:
            continue
        if len(accs_seq) == 1 and not is_double:
            continue
        sharps = [a for a in accs_seq if a[0] == "#"]
        flats = [a for a in accs_seq if a[0] == "b"]
        nats = [a for a in accs_seq if a[0] == "n"]
        if sharps and not flats:
            new_fifths = len(sharps)
        elif flats and not sharps:
            new_fifths = -len(flats)
        elif nats and not sharps and not flats:
            new_fifths = 0
        else:
            continue
        bx0 = min(a[1].x0 for a in accs_seq)
        by0 = min(a[1].y0 for a in accs_seq)
        bx1 = max(a[1].x1 for a in accs_seq)
        by1 = max(a[1].y1 for a in accs_seq)
        for _, _, oids in accs_seq:
            used.update(oids)
        items.append(Item("key_change", float(bx0), (bx0, by0, bx1, by1), 0.9, accs_seq[0][1].id, key_fifths=new_fifths))
        _mark(res, "key", (bx0, by0, bx1, by1), f"key {new_fifths:+d}")
    return items, used



TRIPLET_MIN_SCORE = 0.6  # the digit reader's similarity for a "3" to count as a triplet number
TIME_MIN_SCORE = 0.65  # mean digit similarity below which a reading is not trusted
TIME_MIN_MARGIN = 0.003  # lead over the next valid reading


def _time_cluster(tail: list[Comp], idx: int, header_end: float, staff: Staff) -> list[Comp]:
    """Components that may make up a time signature: the next ones after the key signature that stand close together
    inside the staff, as tall together as two digits."""
    sp = staff.spacing
    lo, hi = staff.top - 0.6 * sp, staff.bottom + 0.6 * sp

    def fits(c):
        return c.y0 >= lo and c.y1 <= hi and c.w <= 3.2 * sp and c.h <= 4.6 * sp

    while idx < len(tail) and (tail[idx].cy < lo or tail[idx].cy > hi):
        idx += 1
    if idx >= len(tail) or tail[idx].x0 - header_end > 3.0 * sp or not fits(tail[idx]):
        return []
    cluster = [tail[idx]]
    k = idx + 1
    while k < len(tail):
        c = tail[k]
        if c.cy < lo or c.cy > hi:
            k += 1
            continue
        prev_c = cluster[-1]
        after_plus = (
            prev_c.w <= 0.9 * sp and prev_c.h <= 1.6 * sp
            and abs(prev_c.cy - staff.lines[2]) <= 0.5 * sp
        )
        max_gap = 0.85 * sp if after_plus else 0.5 * sp
        if fits(c) and c.x0 - max(x.x1 for x in cluster) <= max_gap:
            cluster.append(c)
            k += 1
        else:
            break
    # drop trailing components (a note after the time signature) until the rest is as tall as two digits, around the middle line
    while cluster:
        y0, y1 = min(c.y0 for c in cluster), max(c.y1 for c in cluster)
        if 3.0 * sp <= y1 - y0 <= 4.6 * sp and abs((y0 + y1) / 2 - staff.lines[2]) <= 0.7 * sp:
            return cluster
        cluster.pop()
    return []


def _read_time_block(tail: list[Comp], idx: int, header_end: float, staff: Staff):
    """Recognise a common-time, cut-time or stacked-digit time signature starting at tail[idx].

    Returns (meter text, confidence, label, bbox, x of its right edge, components used) or None."""
    sp = staff.spacing
    cluster = _time_cluster(tail, idx, header_end, staff)
    first = tail[idx] if idx < len(tail) else None
    if first is not None and first.x0 - header_end <= 3.0 * sp:
        if _is_common_time(first, staff):
            return "4/4", 0.8, "common time 4/4", first.bbox, first.x1, 1
        # A common-time C or cut-time C| can be split by staff-line removal into spine/slash + right tips
        c_grp = [first]
        for k in range(idx + 1, min(len(tail), idx + 12)):
            nxt = tail[k]
            if nxt.cy < staff.top - 1.2 * sp or nxt.cy > staff.bottom + 1.2 * sp:
                continue  # skip off-staff lyrics/chords interleaved by x0
            if nxt.y0 >= staff.top - 0.8 * sp and nxt.y1 <= staff.bottom + 0.8 * sp and nxt.x0 - max(c.x1 for c in c_grp) <= 0.5 * sp:
                c_grp.append(nxt)
                cx0, cy0 = min(c.x0 for c in c_grp), min(c.y0 for c in c_grp)
                cx1, cy1 = max(c.x1 for c in c_grp), max(c.y1 for c in c_grp)
                if cx1 - cx0 <= 3.5 * sp and cy1 - cy0 <= 4.4 * sp:
                    cm = np.zeros((cy1 - cy0, cx1 - cx0), bool)
                    for c in c_grp:
                        cm[c.y0 - cy0 : c.y1 - cy0, c.x0 - cx0 : c.x1 - cx0] |= c.mask
                    mc = Comp(-1, cx0, cy0, cx1, cy1, int(cm.sum()), cm)
                    if cy1 - cy0 <= 3.6 * sp and _is_common_time(mc, staff):
                        return "4/4", 0.8, "common time 4/4", mc.bbox, mc.x1, k - idx + 1
                    if (abs(mc.cy - staff.lines[2]) <= 0.7 * sp and _is_cut_time(mc, sp)
                            and cvdigits.hole_count(mc.mask, max(2.0, 0.004 * mc.h * mc.h)) <= 2):
                        return "2/2", 0.8, "cut time 2/2", mc.bbox, mc.x1, k - idx + 1
                if len(c_grp) >= 5:
                    break
            else:
                break
        if len(cluster) == 1 and _is_cut_time(first, sp):
            if first.w <= 0.6 * sp or first.h <= 3.6 * sp or cvdigits.hole_count(first.mask, max(2.0, 0.004 * first.h * first.h)) <= 2:
                return "2/2", 0.8, "cut time 2/2", first.bbox, first.x1, 1
    if not cluster:
        return None
    if len(cluster) == 1:
        c0 = cluster[0]
        if classify_accidental(c0, sp) in ("#", "b", "n"):
            return None
        # A quarter rest sits strictly inside the staff (h <= 3.35 sp, w <= 1.2 sp); stacked time
        # signatures span from top line to bottom line (h >= 3.5 sp).
        if (c0.h <= 3.35 * sp and c0.w <= 1.2 * sp
                and c0.y0 >= staff.top + 0.25 * sp and c0.y1 <= staff.bottom - 0.25 * sp
                and _classify_rest(c0, staff) is not None):
            return None
    x0, y0 = min(c.x0 for c in cluster), min(c.y0 for c in cluster)
    x1, y1 = max(c.x1 for c in cluster), max(c.y1 for c in cluster)
    canvas = np.zeros((y1 - y0, x1 - x0), bool)
    for c in cluster:
        canvas[c.y0 - y0 : c.y1 - y0, c.x0 - x0 : c.x1 - x0] |= c.mask
    raw_canvas = canvas.copy()
    t = int(np.ceil(staff.thickness)) + 1
    bands = [(int(round(y)) - y0 - t // 2, int(round(y)) - y0 + t // 2) for y in staff.lines]
    mid0 = int(round(staff.lines[2])) - y0
    raw_ink = raw_canvas.sum(axis=1)
    # If numerator and denominator are already separated by an empty row near the middle line,
    # skip bridging the middle line band so it cannot glue the two stacked digits together.
    raw_gaps = [r for r in range(max(1, int(mid0 - 0.35 * sp)), min(raw_canvas.shape[0] - 1, int(mid0 + 0.35 * sp)) + 1) if raw_ink[r] == 0]
    bridge_bands = [b for k, b in enumerate(bands) if not (raw_gaps and k == 2)]
    _bridge_bands(canvas, bridge_bands)  # the flat stroke of a 2, 5 or 6 lying on a staff line went with the line
    # Try unbridged residual cut at the exact middle staff line first: _normalise already zeros out staff-line
    # bands and _fit_rows extends digit edges to bands[2], whereas shifting mid above bands[2] drops bands[2]
    # from the numerator and bridging across bands can close the open sides of bold '3'/'2' into '8'.
    # Keep bridged canvas as fallback for eroded scans where staff-line removal broke a digit apart.
    def _split_mid(mat: np.ndarray, prefer_mid0: bool = False) -> int | None:
        ink_r = mat.sum(axis=1)
        if prefer_mid0 and 1 <= mid0 < mat.shape[0] - 1 and mat[:mid0].any() and mat[mid0:].any():
            if ink_r[mid0] == 0 or (mid0 > 0 and ink_r[mid0 - 1] == 0) or (mid0 + 1 < mat.shape[0] and ink_r[mid0 + 1] == 0):
                return mid0
        g_rows = [r for r in range(max(1, int(mid0 - 0.6 * sp)), min(mat.shape[0] - 1, int(mid0 + 0.6 * sp)) + 1) if ink_r[r] == 0]
        if g_rows:
            return min(g_rows, key=lambda r: abs(r - mid0))
        near_r = range(max(1, int(mid0 - 0.3 * sp)), min(mat.shape[0] - 1, int(mid0 + 0.3 * sp)) + 1)
        if not near_r:
            return None
        return int(min(near_r, key=lambda r: (ink_r[r] + 1.5 * abs(r - mid0), abs(r - mid0))))

    raw_mid = _split_mid(raw_canvas, prefer_mid0=True)
    raw_reading = None
    if raw_mid is not None:
        r_up = tuple((b0, min(b1, raw_mid - 1)) for b0, b1 in bands if b0 < raw_mid)
        r_down = tuple((max(b0, raw_mid) - raw_mid, b1 - raw_mid) for b0, b1 in bands if b1 >= raw_mid)
        raw_reading = cvdigits.read_time_signature(raw_canvas[:raw_mid], raw_canvas[raw_mid:], r_up, r_down)

    mid = _split_mid(canvas, prefer_mid0=True)
    if mid is None:
        return None
    gaps = [r for r in range(max(1, int(mid0 - 0.6 * sp)), min(canvas.shape[0] - 1, int(mid0 + 0.6 * sp)) + 1) if canvas.sum(axis=1)[r] == 0]
    up = tuple((b0, min(b1, mid - 1)) for b0, b1 in bands if b0 < mid)
    down = tuple((max(b0, mid) - mid, b1 - mid) for b0, b1 in bands if b1 >= mid)
    br_reading = cvdigits.read_time_signature(canvas[:mid], canvas[mid:], up, down)

    raw_ok = raw_reading is not None and raw_reading.score >= TIME_MIN_SCORE and raw_reading.margin >= TIME_MIN_MARGIN
    br_ok = br_reading is not None and br_reading.score >= TIME_MIN_SCORE and br_reading.margin >= TIME_MIN_MARGIN
    # Prefer unbridged raw_reading when bridging artificially closed an open digit (3/2/5/6) into an 8.
    br_closed_to_8 = (
        raw_ok and br_ok and raw_reading.score >= br_reading.score - 0.025
        and (
            (br_reading.numerator == 8 and raw_reading.numerator in (2, 3, 5, 6))
            or (br_reading.denominator == 8 and raw_reading.denominator == 2)
        )
    )
    if raw_ok and (not br_ok or raw_reading.score >= br_reading.score or br_closed_to_8):
        reading = raw_reading
    elif br_ok:
        reading = br_reading
    else:
        reading = raw_reading if (raw_reading is not None and (br_reading is None or raw_reading.score >= br_reading.score)) else br_reading
    single_ok = reading is not None and reading.score >= TIME_MIN_SCORE and reading.margin >= TIME_MIN_MARGIN
    # Dual/alternating printed time signature side-by-side (e.g. 2/2 3/2, 2/4 3/4, 3/4 2/2 in hymnals)
    cw = raw_canvas.shape[1]
    if cw >= 2.0 * sp and not any(c.h >= 2.5 * sp and classify_accidental(c, sp) is not None for c in cluster):
        def _try_dual(mat: np.ndarray, b_list: list[tuple[int, int]], use_mid0: bool):
            col_ink = mat.sum(axis=0)
            lo_c, hi_c = int(0.30 * cw), int(0.70 * cw)
            zero_cols = [col for col in range(lo_c, hi_c + 1) if col_ink[col] == 0]
            if not zero_cols:
                return None
            cut = zero_cols[len(zero_cols) // 2]
            if not (cut >= 0.8 * sp and cw - cut - 1 >= 0.8 * sp):
                return None
            m_cut = mid0 if (use_mid0 and 1 <= mid0 < mat.shape[0] - 1) else (mid if gaps else min(max(1, mid0), mat.shape[0] - 2))
            up_d = tuple((b0, min(b1, m_cut - 1)) for b0, b1 in b_list if b0 < m_cut)
            down_d = tuple((max(b0, m_cut) - m_cut, b1 - m_cut) for b0, b1 in b_list if b1 >= m_cut)
            r1 = cvdigits.read_time_signature(mat[:m_cut, :cut], mat[m_cut:, :cut], up_d, down_d)
            r2 = cvdigits.read_time_signature(mat[:m_cut, cut + 1 :], mat[m_cut:, cut + 1 :], up_d, down_d)
            if (r1 is not None and r2 is not None and r1.text != r2.text
                    and r1.denominator in (2, 4, 8) and r2.denominator in (2, 4, 8)
                    and r1.score >= TIME_MIN_SCORE and r1.margin >= TIME_MIN_MARGIN
                    and r2.score >= TIME_MIN_SCORE and r2.margin >= TIME_MIN_MARGIN):
                return r1, r2, (r1.score + r2.score) / 2
            return None

        dual_raw = _try_dual(raw_canvas, bands, use_mid0=True)
        half = max(1, int(round(staff.thickness / 2.0)))
        bands_d = [(int(round(y)) - y0 - half, int(round(y)) - y0 + half) for y in staff.lines]
        canvas_d = raw_canvas.copy()
        _bridge_bands(canvas_d, bands_d, reach=1)
        dual_br = _try_dual(canvas_d, bands_d, use_mid0=False)
        best_dual = None
        if dual_raw is not None and (dual_br is None or dual_raw[2] >= dual_br[2] - 0.015):
            best_dual = dual_raw
        elif dual_br is not None:
            best_dual = dual_br
        if best_dual is not None:
            r1, r2, dual_score = best_dual
            if not single_ok or dual_score > reading.score + 0.08:
                return f"{r1.text}+{r2.text}", round(min(1.0, dual_score), 2), f"time signature {r1.text} {r2.text}", (x0, y0, x1, y1), x1, len(cluster)
    if single_ok:
        return reading.text, round(min(1.0, reading.score), 2), f"time signature {reading.text}", (x0, y0, x1, y1), x1, len(cluster)
    return None


def _bridge_bands(canvas: np.ndarray, bands: list[tuple[int, int]], reach: int = 2) -> None:
    """Redraw the rows of each staff-line band: ink only where there is ink on both sides of the band (within ``reach``
    rows). That gives back a stroke thicker than the line that was erased with it (the foot of a 6, the bar of a 2) and
    clears the stubs of the line itself that the line removal left beside a stroke. In place."""
    h = canvas.shape[0]
    for b0, b1 in bands:
        if b0 < 1 or b1 > h - 2 or b0 > b1:
            continue
        above = canvas[max(0, b0 - reach) : b0].any(axis=0)
        below = canvas[b1 + 1 : min(h, b1 + 1 + reach)].any(axis=0)
        canvas[b0 : b1 + 1] = (above & below)[None, :]


def _is_common_time(c: Comp, staff: Staff) -> bool:
    """The C sign: one open curve, a long left spine, no ink in the middle of its right side, no hole, no cut stroke."""
    sp = staff.spacing
    if not (2.0 * sp <= c.h <= 3.6 * sp and 0.7 * c.h <= c.w <= 1.5 * c.h and abs(c.cy - staff.lines[2]) <= 0.7 * sp):
        return False
    m = c.mask
    h, w = m.shape
    if cvdigits.hole_count(m, min_area=max(2.0, 0.004 * h * h)) > 0:
        return False
    left = max((longest_run(m[:, x]) for x in range(max(1, int(0.3 * w)))), default=0)
    mid_right_open = (
        not m[int(0.35 * h) : int(0.75 * h), int(0.75 * w) :].any(axis=1).all()
        or not m[int(0.4 * h) : int(0.6 * h), int(0.35 * w) : int(0.7 * w)].any()
        or float(m[int(0.56 * h) : int(0.80 * h), int(0.35 * w) : int(0.75 * w)].mean()) <= 0.08
    )
    top_right = m[: int(0.35 * h), int(0.5 * w) :]
    bottom_right = m[int(0.65 * h) :, int(0.30 * w) :]
    left_col_cov = float(m[:, :max(1, int(0.3 * w))].any(axis=1).mean())
    return bool((left >= 0.5 * h or left_col_cov >= 0.65) and mid_right_open and top_right.any() and bottom_right.any()
                and not _is_cut_time(c, sp))


def _is_cut_time(c: Comp, sp: float) -> bool:
    """Recognize a C-like alla breve glyph crossed by a near-vertical stroke.

    Staff-line removal can leave either the complete glyph or only its slash as
    a connected component, so test those shapes separately.
    """
    h, w = c.mask.shape
    if not (2.55 * sp <= c.h <= 4.8 * sp):
        return False

    # A disconnected slash is tall and narrow. Check it before applying the
    # wider bounds and body-shape checks used for a complete C| glyph.
    if c.w <= 1.5 * sp:
        central_run = 0
        max_drift = max(2, int(round(0.18 * h)))
        for drift in range(-max_drift, max_drift + 1):
            for origin in range(w):
                run = 0
                for y in range(h):
                    x = round(origin + drift * y / max(1, h - 1))
                    if 0 <= x < w and c.mask[y, x]:
                        run += 1
                        central_run = max(central_run, run)
                    else:
                        run = 0
        # A disconnected slash is a narrow component with a continuous
        # near-vertical path. Per-column edge runs are unreliable for a
        # slanted stroke: its ink can move between columns over its height.
        if central_run >= 0.8 * h and c.w <= 0.8 * sp:
            return True

    # Full glyph: require the C's left spine and a distinct slash through the
    # middle. Keep the central search away from the left spine, or an ordinary
    # common-time C would satisfy the slash test by itself.
    if not (0.65 * sp <= c.w <= 2.2 * sp):
        return False
    x0 = max(1, int(0.35 * w))
    x1 = max(x0 + 1, int(0.78 * w))
    central_run = 0
    max_drift = max(2, int(round(0.18 * h)))
    for drift in range(-max_drift, max_drift + 1):
        for origin in range(x0, x1):
            run = 0
            for y in range(h):
                x = round(origin + drift * y / max(1, h - 1))
                if x0 <= x < x1 and c.mask[y, x]:
                    run += 1
                    central_run = max(central_run, run)
                else:
                    run = 0

    left = c.mask[:, :max(1, int(0.3 * w))]
    right = c.mask[:, min(w - 1, int(0.78 * w)):]
    left_run = max((longest_run(left[:, x]) for x in range(left.shape[1])), default=0)
    right_run = max((longest_run(right[:, x]) for x in range(right.shape[1])), default=0)
    return (central_run >= 0.9 * h and left_run >= 0.3 * h
            and right_run < 0.72 * h)


def _is_barline(c: Comp, staff: Staff) -> bool:
    sp = staff.spacing
    if c.w > 1.0 * sp or c.h < 0.85 * staff.height:
        return False
    # a barline spans the whole staff (stems end somewhere inside or outside it)...
    if not (c.y0 <= staff.top + 0.35 * sp and c.y1 >= staff.bottom - 0.35 * sp):
        return False
    # ...and is one straight vertical stroke (a zigzag quarter rest is as tall but not straight)
    if max(longest_run(c.mask[:, x]) for x in range(c.w)) < 0.9 * c.h:
        return False
    # Reject stems with an attached broken-ring hollow head cap or flag: they are wider than a single
    # barline, not solidly filled like a thick final barline, and bulge in at least one row.
    if c.w > 0.35 * sp:
        fill = c.area / (c.w * c.h)
        if fill < 0.50:
            return False
        if fill < 0.70 and int(c.mask.sum(axis=1).max()) > 0.35 * sp:
            return False
    return True


def _is_tick_barline(c: Comp, staff: Staff) -> bool:
    """Short vertical barline (Mensurstrich) straddling the top staff line in unbarred hymnals."""
    sp = staff.spacing
    if c.w > 0.35 * sp or not (1.1 * sp <= c.h <= 2.4 * sp):
        return False
    if not (staff.top - 1.3 * sp <= c.y0 <= staff.top - 0.3 * sp and staff.top + 0.4 * sp <= c.y1 <= staff.top + 1.5 * sp):
        return False
    fill = c.area / (c.w * c.h)
    if max(longest_run(c.mask[:, x]) for x in range(c.w)) >= 0.9 * c.h and fill >= 0.50:
        return True
    # A razor-thin tick barline with a 1px horizontal drift from deskew spans 2-3 columns with ~0.35 fill.
    return bool(float(c.mask.any(axis=1).mean()) >= 0.90 and fill >= 0.30 and int(c.mask.sum(axis=1).max()) <= max(2, int(round(0.25 * sp))))


def _staff_pos(staff: Staff, h: Head, ledgers, res: StaffResult):
    """(rounded staff position, exact position) of a head; None when it sits off the staff without the ledger lines it needs."""
    sp = staff.spacing
    pos_f = staff.position(h.cy)
    pos = int(round(pos_f))
    max_pos = 2 * (len(staff.lines) - 1) + 1
    if pos < -1 or pos > max_pos:  # outside the staff: needs ledger lines (rejects lyrics / text)
        need = pos if pos % 2 == 0 else (pos + 1 if pos < 0 else pos - 1)
        ok = all(
            any(abs(l.y - staff.y_of(p)) <= 0.35 * sp and l.x0 - 0.6 * sp <= h.cx <= l.x1 + 0.6 * sp and l.staff == staff.uid for l in ledgers)
            for p in (range(-2, need - 1, -2) if pos < 0 else range(max_pos + 1, need + 1, 2))
        )
        if not ok:
            _mark(res, "rejected", (h.x0, h.y0, h.x1, h.y1), "no ledger", 0.0)
            return None
    return pos, pos_f


def _dotted(d: Fraction, dots: int) -> Fraction:
    return d * (2 - Fraction(1, 2**dots))


def find_grace_head(c: Comp, sp: float) -> Optional[Head]:
    """The small filled head of a grace note: a short stem (with a flag and a slash) and a head about two thirds the size
    of an ordinary one. Stem, flag and slash are thinner than the head and vanish in an opening; what remains is the head."""
    if not (1.5 * sp <= c.h <= 3.8 * sp and c.w <= 2.6 * sp):
        return None
    pad = 3
    m = np.pad(c.mask.astype(np.uint8) * 255, pad)
    d = max(3, int(round(0.38 * sp)))
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if not (0.5 * sp <= w <= 1.2 * sp and 0.3 * sp <= h <= 0.85 * sp and w >= 0.9 * h):
            continue
        if a < 0.55 * w * h or not _head_like_orientation((lab == i).astype(np.uint8)):
            continue
        if best is None or a > best[0]:
            best = (a, Head(c.x0 + cents[i][0] - pad, c.y0 + cents[i][1] - pad, c.x0 + x - pad, c.y0 + y - pad,
                            c.x0 + x + w - pad, c.y0 + y + h - pad, 1.0))
    if best is None:
        return None
    head = best[1]
    # a grace note has a stem: ink of the component reaching well beyond the head
    reach = max(head.y0 - c.y0, c.y1 - head.y1)
    return head if reach >= 1.0 * sp else None


def _grace_item(staff: Staff, c: Comp, h: Head, base: int, ledgers, res: StaffResult) -> Optional[Item]:
    found = _staff_pos(staff, h, ledgers, res)
    if found is None:
        return None
    pos, pos_f = found
    it = Item("grace", h.cx, (int(h.x0), int(h.y0), int(h.x1), int(h.y1)), max(0.0, 0.8 - 2.0 * abs(pos_f - pos)), c.id, pos=pos)
    _mark(res, "grace", c.bbox, "grace", it.conf)
    return it


def _is_three(c: Comp, staff: Staff) -> bool:
    """A "3" of digit size (the number of a triplet), judged with the digit reader; the staff lines that cross it are bridged."""
    sp = staff.spacing
    if not (0.9 * sp <= c.h <= 2.1 * sp and 0.45 * sp <= c.w <= 1.5 * sp):
        return False
    canvas = c.mask.copy()
    t = int(np.ceil(staff.thickness)) + 1
    bands = [(int(round(y)) - c.y0 - t // 2, int(round(y)) - c.y0 + t // 2) for y in staff.lines if c.y0 - t <= y <= c.y1 + t]
    bands = [(max(0, b0), min(c.h - 1, b1)) for b0, b1 in bands if b1 >= 0 and b0 <= c.h - 1]
    _bridge_bands(canvas, bands)
    ranked = cvdigits.classify_digit(canvas, tuple(bands))
    return len(ranked) > 1 and ranked[0][0] == "3" and ranked[0][1] >= TRIPLET_MIN_SCORE and ranked[0][1] - ranked[1][1] >= 0.03


def _is_straight_stroke(c: Comp, sp: float) -> bool:
    """A long thin level stroke (the middle of a triplet bracket); a tie or slur is an arc and bends more."""
    if not (1.0 * sp <= c.w <= 40 * sp and c.h <= 1.2 * sp and c.w >= 2.5 * c.h):
        return False
    lo, hi = int(0.2 * c.w), max(int(0.2 * c.w) + 1, int(0.8 * c.w))
    centres = []
    for x in range(lo, hi):
        ys = np.nonzero(c.mask[:, x])[0]
        if len(ys) == 0:
            return False
        centres.append(ys.mean())
    return max(centres) - min(centres) <= max(1.5, 0.15 * sp)


def _triplet_groups(items: list[Item], digits: list[Comp], brackets: list[Comp], sp: float, other, res: StaffResult,
                    bars: Optional[list[Comp]] = None, content: Optional[list[Comp]] = None,
                    comp_heads: Optional[dict[int, list[Head]]] = None):
    """Find the three columns each "3" belongs to. A digit that does not sit beyond the stems of three neighbouring
    columns is handed back to ``other`` (and read as whatever else it may be); so is a stroke that is no bracket."""
    columns: list[list[Item]] = []
    for it in sorted(items, key=lambda i: i.x):
        if columns and abs(columns[-1][0].x - it.x) <= 0.8 * sp:
            columns[-1].append(it)
        else:
            columns.append([it])

    def _in_text_line(d: Comp) -> bool:
        if not content:
            return False
        for o in content:
            if o.id == d.id:
                continue
            if comp_heads is not None and comp_heads.get(o.id):
                continue
            if not (0.45 * sp <= o.h <= 2.4 * sp and 0.2 * sp <= o.w <= 2.2 * sp):
                continue
            if _is_straight_stroke(o, sp):
                continue
            ov_y = min(o.y1, d.y1) - max(o.y0, d.y0)
            if ov_y < 0.4 * min(o.h, d.h) or abs(o.cy - d.cy) > 0.7 * sp:
                continue
            gap_x = max(o.x0 - d.x1, d.x0 - o.x1)
            if -0.2 * sp <= gap_x <= 0.7 * sp:
                return True
        return False

    groups, used, taken = [], set(), []
    for d in sorted(digits, key=lambda c: c.x0):
        if _in_text_line(d):
            other(d)
            continue
        best = None
        for i in range(len(columns) - 2):
            if used & {i, i + 1, i + 2}:
                continue
            xa, xb = columns[i][0].x, columns[i + 2][0].x
            if bars and any(xa < b.cx < xb for b in bars):
                continue
            flagged_items = [it for k in range(i, i + 3) for it in columns[k] if it.flags > 0]
            same_beam = len({it.comp for it in flagged_items}) == 1
            beamed = (
                all(any(it.flags > 0 or it.kind == "rest" for it in columns[k]) for k in range(i, i + 3))
                and len(flagged_items) >= 2
                and same_beam
            )
            has_bracket = any(
                abs(b.cy - d.cy) <= 1.3 * sp and xa - 1.5 * sp <= b.cx <= xb + 1.5 * sp
                for b in brackets
            )
            # Also accept un-bracketed equal-duration quarter/half triplets (e.g. slurred quarter triplets)
            # when the '3' sits cleanly centered over/under three evenly spaced equal-duration notes.
            equal_unbeamed = (
                all(len(columns[k]) == 1 and columns[k][0].kind == "note" and columns[k][0].duration in (Fraction(1, 4), Fraction(1, 2)) for k in range(i, i + 3))
                and len({columns[k][0].duration for k in range(i, i + 3)}) == 1
                and abs(d.cx - columns[i + 1][0].x) <= 0.85 * sp
                and (xb - xa) <= 8.0 * sp
                and max(columns[i + 1][0].x - xa, xb - columns[i + 1][0].x) <= 1.5 * max(1.0, min(columns[i + 1][0].x - xa, xb - columns[i + 1][0].x))
            )
            if not beamed and not has_bracket and not equal_unbeamed:
                continue
            off = abs(d.cx - (xa + xb) / 2)
            if off > max(1.2 * sp, 0.35 * (xb - xa)):
                continue
            boxes = [it.bbox for k in range(i, i + 3) for it in columns[k]]
            top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
            gap = (top - d.cy) if d.cy < top else (d.cy - bottom) if d.cy > bottom else None
            if gap is None or gap < 0.3 * sp or gap > 6.5 * sp:
                continue
            if best is None or off < best[0]:
                best = (off, i)
        if best is None:
            other(d)
            continue
        i = best[1]
        used |= {i, i + 1, i + 2}
        groups.append([columns[k] for k in range(i, i + 3)])
        taken.append((d, columns[i][0].x, columns[i + 2][0].x))
        _mark(res, "tuplet", d.bbox, "3", 1.0)
    for b in brackets:
        if any(abs(b.cy - d.cy) <= 1.3 * sp and xa - 1.5 * sp <= b.cx <= xb + 1.5 * sp for d, xa, xb in taken):
            _mark(res, "tuplet", b.bbox, "bracket", 1.0)
        else:
            other(b)
    return groups


def _make_note(staff: Staff, c: Optional[Comp], h: Head, base: int, ledgers, res: StaffResult, src,
               tip_out: Optional[dict[int, tuple[float, float]]] = None,
               col_heads: Optional[list[Head]] = None,
               voice: str = "top") -> Optional[Item]:
    sp = staff.spacing
    found = _staff_pos(staff, h, ledgers, res)
    if found is None:
        return None
    pos, pos_f = found
    conf = max(0.0, 1.0 - 2.0 * abs(pos_f - pos))
    if conf < 0.20:
        return None
    hollow = h.hollow
    stem, tip_len, tip_pt = _find_stem(c, h, sp, col_heads=col_heads) if c is not None else (None, 0, None)
    # A shared unison head only has both stems when there is no vertically stacked peer head in the same component.
    has_vertical_peer = bool(col_heads and any(o is not h and abs(o.cy - h.cy) >= 0.7 * sp for o in col_heads))
    both_stems = _has_both_stems(c, h, sp) if (c is not None and stem is not None and not has_vertical_peer) else False
    if both_stems and c is not None and voice in ("top", "bottom"):
        want_dir = "up" if voice == "top" else "down"
        d_stem, d_len, d_tip = _find_stem_for_dir(c, h, sp, want_dir)
        if d_stem is not None:
            stem, tip_len, tip_pt = d_stem, d_len, d_tip
    flags = _count_flags(c, h, stem, tip_pt, sp, col_heads=col_heads) if stem else 0
    # A chord symbol printed above the staff (e.g. "Em", "Hm", "D") can touch the top of a
    # single-note upward stem, stretching the stem above 4.0*sp into the chord band where letter
    # strokes mimic 8th/16th flags. Verify no flag exists near a normal stem tip before keeping flags.
    if (
        flags > 0
        and stem == "up"
        and c is not None
        and tip_pt is not None
        and not both_stems
        and not has_vertical_peer
        and c.w <= 3.2 * sp
        and (h.cy - tip_pt[1]) >= 3.6 * sp
        and tip_pt[1] <= staff.top - 1.0 * sp
    ):
        sx = tip_pt[0]
        y_norm_tip = max(float(c.y0), h.cy - 3.0 * sp)
        norm_flags = _count_flags(c, h, "up", (sx, y_norm_tip), sp, col_heads=col_heads)
        if norm_flags == 0:
            flags = 0
    if stem is None:
        # On upscaled or slightly bold scores, a whole note sitting on a staff line can have its inner
        # oval partially closed (ink >= 0.80), but its wide oval aspect ratio (w >= 1.40 sp, w >= 1.35*h)
        # distinguishes it cleanly from a stemless filled quarter notehead.
        if (not hollow and c is not None and 1.40 * sp <= c.w <= 2.2 * sp
                and 0.65 * sp <= c.h <= 1.30 * sp and c.w >= 1.35 * c.h):
            hollow = True
        dur = Fraction(1) if hollow else Fraction(1, 4)
        if not hollow:
            if conf < 0.25:
                return None
            conf = min(conf, 0.2)
            res.diagnostics.append(Diagnostic("STEMLESS_FILLED_HEAD", "warning", "filled note head without a stem; read as a quarter note", src(c)))
    elif hollow:
        dur = Fraction(1, 2)
    else:
        dur = Fraction(1, 4 * 2**flags)
    it = Item("note", h.cx, (int(h.x0), int(h.y0), int(h.x1), int(h.y1)), conf, c.id if c is not None else -1, pos=pos, duration=dur,
              hollow=hollow, stem=stem, both_stems=both_stems, flags=flags)
    if tip_pt is not None and tip_out is not None:
        tip_out[id(it)] = (float(tip_pt[0]), float(tip_pt[1]))
    it.notes.append(f"pos_f={pos_f:.2f}")
    it.diatonic = base + pos  # type: ignore[attr-defined]
    _mark(res, "note", it.bbox, "", conf)
    return it


def _runs(col: np.ndarray):
    """(start, end) of each ink run in a boolean column, end inclusive."""
    d = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def _find_stem(c: Comp, h: Head, sp: float, col_heads: Optional[list[Head]] = None):
    """Return (direction, length, (x, tip_y)) in page coordinates, or (None, 0, None).

    A stem is a vertical ink run in a column just beside the head that reaches the head and
    extends well beyond it. When two opposing-stem SATB heads touch vertically in the same
    component (upper voice stem-up + lower voice stem-down forming one continuous line), the
    upper head takes the upward stem and the lower head takes the downward stem.
    """
    m = c.mask
    cy = h.cy - c.y0
    ya, yb = h.y0 - c.y0 - 0.3 * sp, h.y1 - c.y0 + 0.3 * sp
    half = (h.y1 - h.y0) / 2
    best_up = (0.0, 0, 0)    # (ext, x, tip_r0)
    best_dn = (0.0, 0, 0)    # (ext, x, tip_r1)
    x_pad = 0.25 * sp
    xa, xb = int(h.x0 - x_pad - c.x0), int(h.x1 + x_pad - c.x0)
    for x in range(max(0, xa), min(c.w, xb + 1)):
        for r0, r1 in _runs(m[:, x]):
            if r1 < ya or r0 > yb:
                continue  # does not touch the head
            up, down = cy - r0, r1 - cy
            if up > best_up[0]:
                best_up = (up, x, r0)
            if down > best_dn[0]:
                best_dn = (down, x, r1)

    if col_heads and len(col_heads) >= 2:
        top_cy = min(o.cy for o in col_heads)
        bot_cy = max(o.cy for o in col_heads)
        if bot_cy - top_cy >= 0.25 * sp:
            # Measure true stem extension beyond the outermost heads in the vertical stack so a stem
            # connecting two chord heads (e.g. a 5th/6th on one shared stem) isn't misread as opposing,
            # and two touching stacked whole notes aren't mistaken for half notes.
            top_up_ext = (top_cy - c.y0) - best_up[2] - half if best_up[0] > 0 else 0.0
            bot_dn_ext = best_dn[2] - (bot_cy - c.y0) - half if best_dn[0] > 0 else 0.0
            if top_up_ext >= 1.25 * sp and bot_dn_ext >= 1.25 * sp:
                mid_cy = (top_cy + bot_cy) / 2.0
                if h.cy <= mid_cy:
                    return "up", best_up[0] - half, (c.x0 + best_up[1], c.y0 + best_up[2])
                return "down", best_dn[0] - half, (c.x0 + best_dn[1], c.y0 + best_dn[2])
            if top_up_ext >= 1.25 * sp and bot_dn_ext < 1.0 * sp:
                return "up", best_up[0] - half, (c.x0 + best_up[1], c.y0 + best_up[2])
            if bot_dn_ext >= 1.25 * sp and top_up_ext < 1.0 * sp:
                return "down", best_dn[0] - half, (c.x0 + best_dn[1], c.y0 + best_dn[2])
            if h.hollow and top_up_ext < 1.0 * sp and bot_dn_ext < 1.0 * sp:
                return None, 0, None

    if best_up[0] >= best_dn[0]:
        ext, direction, x, tip = best_up[0], ("up" if best_up[0] > 0 else None), best_up[1], best_up[2]
    else:
        ext, direction, x, tip = best_dn[0], "down", best_dn[1], best_dn[2]
    if direction is None or ext - half < 1.5 * sp:
        return None, 0, None
    return direction, ext - half, (c.x0 + x, c.y0 + tip)


def _find_stem_for_dir(c: Comp, h: Head, sp: float, want_dir: str):
    """Find specifically the upward or downward stem on a dual-stemmed shared unison notehead."""
    m = c.mask
    cy = h.cy - c.y0
    ya, yb = h.y0 - c.y0 - 0.3 * sp, h.y1 - c.y0 + 0.3 * sp
    half = (h.y1 - h.y0) / 2
    best = (0.0, 0, 0)
    xa, xb = int(h.x0 - 0.25 * sp - c.x0), int(h.x1 + 0.25 * sp - c.x0)
    for x in range(max(0, xa), min(c.w, xb + 1)):
        for r0, r1 in _runs(m[:, x]):
            if r1 < ya or r0 > yb:
                continue
            ext = (cy - r0) if want_dir == "up" else (r1 - cy)
            tip = r0 if want_dir == "up" else r1
            if ext > best[0]:
                best = (ext, x, tip)
    if best[0] - half < 1.5 * sp:
        return None, 0, None
    return want_dir, best[0] - half, (c.x0 + best[1], c.y0 + best[2])


def _has_both_stems(c: Comp, h: Head, sp: float) -> bool:
    """Return True when a single notehead carries both an upward stem (right) and a downward stem (left) — a shared unison."""
    m = c.mask
    cy = h.cy - c.y0
    ya, yb = h.y0 - c.y0 - 0.3 * sp, h.y1 - c.y0 + 0.3 * sp
    half = (h.y1 - h.y0) / 2
    max_up, max_down = 0.0, 0.0
    xa, xb = int(h.x0 - 0.25 * sp - c.x0), int(h.x1 + 0.25 * sp - c.x0)
    for x in range(max(0, xa), min(c.w, xb + 1)):
        for r0, r1 in _runs(m[:, x]):
            if r1 < ya or r0 > yb:
                continue
            max_up = max(max_up, cy - r0)
            max_down = max(max_down, r1 - cy)
    return (max_up - half) >= 1.5 * sp and (max_down - half) >= 1.5 * sp


def _count_flags(c: Comp, h: Head, direction: str, tip, sp: float,
                 col_heads: Optional[list[Head]] = None) -> int:
    """Count flag/beam strokes beside the stem near its tip.

    A beam is half a spacing thick and the next one starts a quarter spacing further in; on a coarse or blurred scan
    the gap closes and two beams look like one run twice as thick, so a run counts as one stroke per 0.75 spacing."""
    sx, tip_y = tip
    m = c.mask
    head_bands = [(o.y0 - 0.25 * sp, o.y1 + 0.25 * sp) for o in (col_heads or [h])]
    max_gap = max(2, int(round(0.70 * sp)))

    def _scan_offset(offset_sp: float, max_k: int) -> int:
        side_info: dict[int, tuple[int, list[tuple[int, int]]]] = {}
        for side in (-1, 1):
            x = int(round(sx + side * offset_sp * sp - c.x0))
            if not 0 <= x < c.w:
                continue
            y_tip = int(tip_y - c.y0)
            step = 1 if direction == "up" else -1  # walk from the tip toward the head
            n_runs, inrun, run_len, run_k0, gap_len = 0, False, 0, 0, 0
            raw_runs: list[tuple[int, int]] = []

            def close(rlen, rk0):
                cnt = max(1, int(round((rlen / sp + 0.25) / 0.75))) if rlen >= 0.15 * sp else 0
                if cnt > 0:
                    raw_runs.append((rk0, rlen))
                return cnt

            for k in range(max_k):
                y = y_tip + step * k
                if not 0 <= y < c.h:
                    break
                py = c.y0 + y
                if any(ya <= py <= yb for ya, yb in head_bands):
                    if inrun:
                        n_runs += close(run_len, run_k0)
                    inrun, run_len = False, 0
                    break
                if m[y, x]:
                    if not inrun:
                        run_k0 = k
                    run_len += 1
                    inrun = True
                    gap_len = 0
                else:
                    if inrun:
                        n_runs += close(run_len, run_k0)
                        inrun, run_len = False, 0
                    if n_runs > 0:
                        gap_len += 1
                        if gap_len > max_gap:
                            break
            if inrun:
                n_runs += close(run_len, run_k0)
            side_info[side] = (n_runs, raw_runs)
        if not side_info:
            return 0
        # A thin slur arch crossing over the top of a beamed stem creates a <=0.34*sp run near k=0 on BOTH
        # sides of the stem while the real beam sits lower on only one side; do not count the slur as a 2nd beam.
        if -1 in side_info and 1 in side_info:
            (nl, rl), (nr, rr) = side_info[-1], side_info[1]
            for main_s, other_s in ((-1, 1), (1, -1)):
                nm, rm = side_info[main_s]
                no, ro = side_info[other_s]
                if (nm >= 2 and no == 1 and len(rm) >= 2 and len(ro) == 1
                        and rm[0][0] <= 0.45 * sp and rm[0][1] <= 0.34 * sp
                        and ro[0][0] <= 0.45 * sp and ro[0][1] <= 0.34 * sp
                        and rm[1][1] >= 0.40 * sp):
                    side_info[main_s] = (nm - 1, rm[1:])
        return max(n for n, _ in side_info.values())

    best = _scan_offset(0.55, int(2.2 * sp))
    if best == 0:
        # Flags whose inner curve is grazed by a removed staff line still show their outer hook at ~0.70 sp.
        best = _scan_offset(0.70, int(1.8 * sp))
    return min(best, 3)


def _nearest_note(notes: list[Item], c: Comp, sp: float, kind: Optional[str] = None) -> Optional[Item]:
    # For flats ('b'), the belly aligns with the notehead (~68% down from top of bbox);
    # for sharps ('#') and naturals ('n'), the vertical center aligns directly with the notehead.
    acc_y = (c.y0 + 0.68 * c.h) if kind == "b" else c.cy
    best, best_cost = None, 1e9
    for n in notes:
        gap = n.bbox[0] - c.x1
        if not (-0.3 * sp <= gap <= 2.4 * sp):
            continue
        ny = (n.bbox[1] + n.bbox[3]) / 2.0
        dy = abs(ny - acc_y)
        max_dy = 0.65 * sp if gap > 1.5 * sp else 1.8 * sp
        if dy > max_dy:
            continue
        # Score vertical alignment primarily so in a stacked 2-voice chord an accidental attaches
        # to the notehead on its own staff line/space rather than the other voice above/below it.
        cost = dy + 0.25 * max(0.0, gap)
        if cost < best_cost:
            best, best_cost = n, cost
    return best


def _is_dot(c: Comp, sp: float) -> bool:
    return (0.12 * sp <= c.w <= 0.65 * sp and 0.12 * sp <= c.h <= 0.65 * sp
            and max(c.w, c.h) <= 1.85 * min(c.w, c.h) and c.area / (c.w * c.h) >= 0.5)


def _note_for_dot(notes: list[Item], c: Comp, sp: float) -> Optional[Item]:
    best, best_cost = None, 1e9
    for n in notes:
        gap = c.x0 - n.bbox[2]
        ny = (n.bbox[1] + n.bbox[3]) / 2.0
        if not (0.2 * sp <= gap <= 2.4 * sp):
            continue
        dy = abs(ny - c.cy)
        if dy > 0.75 * sp:
            continue
        # Slight preference when dot sits in the space at or just above the notehead (standard engraving)
        above_bonus = 0.12 * sp if -0.15 * sp <= ny - c.cy <= 0.65 * sp else 0.0
        cost = dy - above_bonus + 0.25 * max(0.0, gap)
        if cost < best_cost:
            best, best_cost = n, cost
    return best


def _is_tie(c: Comp, sp: float) -> bool:
    return c.w >= 1.5 * sp and c.h <= 1.4 * sp and c.w / c.h >= 2.0 and c.area / (c.w * c.h) <= 0.45


def _merge_arc_fragments(frags: list[Comp], sp: float) -> list[Comp]:
    """Join horizontally adjacent curved pieces into whole arcs; keep those long enough to be ties/slurs."""
    out, cluster = [], []

    def flush():
        if cluster:
            x0, y0 = min(c.x0 for c in cluster), min(c.y0 for c in cluster)
            x1, y1 = max(c.x1 for c in cluster), max(c.y1 for c in cluster)
            if x1 - x0 >= 1.5 * sp and y1 - y0 <= 1.6 * sp:
                out.append(Comp(-1, x0, y0, x1, y1, sum(c.area for c in cluster), None))
        cluster.clear()

    for c in sorted(frags, key=lambda c: c.x0):
        if cluster and (c.x0 - max(k.x1 for k in cluster) > 1.2 * sp or abs(c.cy - cluster[-1].cy) > 1.0 * sp):
            flush()
        cluster.append(c)
    flush()
    return out


def _apply_tie(res: StaffResult, notes: list[Item], c: Comp, sp: float, diag, staff: Optional[Staff] = None) -> bool:
    """Connect the two notes at the ends of an arc (tie for same pitch, slur for different pitches)."""
    if staff is not None and not (staff.top - 2.3 * sp <= c.cy <= staff.bottom + 2.3 * sp):
        return False

    def near(x, tol=1.0 * sp):
        cand = [n for n in notes if abs(n.x - x) <= tol]
        return min(cand, key=lambda n: abs(n.x - x)) if cand else None

    a, b = near(c.x0 + 0.2 * sp), near(c.x1 - 0.2 * sp)
    # When a slur crosses a staff line near its higher endpoint (e.g. G4->E4 crossing line 1),
    # staff-line removal trims that end inward by up to ~0.4*sp; look slightly outward for the note.
    if a is None:
        left_cands = [n for n in notes if c.x0 - 1.45 * sp <= n.x <= c.x0 + 0.4 * sp]
        if left_cands:
            a = min(left_cands, key=lambda n: abs(c.x0 - n.x))
    if b is None:
        right_cands = [n for n in notes if c.x1 - 0.4 * sp <= n.x <= c.x1 + 1.45 * sp]
        if right_cands:
            b = min(right_cands, key=lambda n: abs(n.x - c.x1))
    if a is None or b is None or a is b:
        return False
    if a.pos != b.pos and abs(b.x - a.x) > 7.5 * sp:
        return False
    ny_a = 0.5 * (a.bbox[1] + a.bbox[3])
    ny_b = 0.5 * (b.bbox[1] + b.bbox[3])
    if min(abs(c.cy - ny_a), abs(c.cy - ny_b)) > 2.3 * sp:
        return False
    if a.pos == b.pos:
        a.tie_start = True
        _mark(res, "tie", c.bbox, "tie")
    else:
        if a.x > b.x:
            a, b = b, a
        a.slur_start = True
        b.slur_stop = True
        _mark(res, "slur", c.bbox, "slur")
    return True


def _detect_touching_arcs(
    res: StaffResult,
    notes: list[Item],
    bars: list[Comp],
    comp_by_id: dict[int, Comp],
    extra_arcs: list[Comp],
    staff: Staff,
    sp: float,
) -> None:
    """Detect slurs (and ties) whose endpoints touch/merge with the connected notehead components."""
    ordered = sorted((n for n in notes if n.kind == "note" and n.pos is not None), key=lambda n: n.x)
    if len(ordered) < 2:
        return
    bar_xs = sorted(b.cx for b in bars)

    def _has_bar_between(x0: float, x1: float) -> bool:
        return any(x0 + 0.3 * sp < bx < x1 - 0.3 * sp for bx in bar_xs)

    for idx, a in enumerate(ordered[:-1]):
        if a.tie_start or a.slur_start:
            continue
        # Match against the next note in reading order (skipping simultaneous chord heads at the same x)
        b = None
        for cand in ordered[idx + 1 :]:
            dx = cand.x - a.x
            if dx < 1.15 * sp:
                continue
            if dx > 7.5 * sp:
                break
            b = cand
            break
        if b is None:
            continue
        if a.pos != b.pos and _has_bar_between(a.x, b.x):
            continue

        xL = int(round(max(a.x + 0.35 * sp, a.bbox[2] - 0.15 * sp)))
        xR = int(round(min(b.x - 0.35 * sp, b.bbox[0] + 0.15 * sp)))
        if xR - xL < max(4, int(round(0.75 * sp))):
            xL = int(round(a.x + 0.40 * sp))
            xR = int(round(b.x - 0.40 * sp))
        if xR - xL < max(4, int(round(0.65 * sp))):
            continue

        # Gather candidate masks (the two note components + any non-barline component overlapping the gap)
        bar_ids = {bc.id for bc in bars}
        src_comps: list[Comp] = []
        seen_ids: set[int] = set()
        for cid in (a.comp, b.comp):
            c_obj = comp_by_id.get(cid)
            if c_obj is not None and c_obj.mask is not None and cid not in seen_ids:
                src_comps.append(c_obj)
                seen_ids.add(cid)
        for fc in comp_by_id.values():
            if fc.id not in seen_ids and fc.id not in bar_ids and fc.mask is not None and fc.x1 > xL and fc.x0 < xR:
                src_comps.append(fc)
                seen_ids.add(fc.id)
        for fc in extra_arcs:
            if fc.mask is not None and fc.x1 > xL and fc.x0 < xR and fc.id not in seen_ids:
                src_comps.append(fc)
                seen_ids.add(fc.id)
        if not src_comps:
            continue

        found_bbox = None
        for side in (1, -1):  # +1: smile arc below heads, -1: frown arc above heads
            if side == 1:
                y_lo = int(round(min(a.bbox[3], b.bbox[3]) - 0.35 * sp))
                y_hi = int(round(min(max(a.bbox[3], b.bbox[3]) + 1.65 * sp, staff.bottom + 2.2 * sp)))
            else:
                y_lo = int(round(max(min(a.bbox[1], b.bbox[1]) - 1.65 * sp, staff.top - 2.2 * sp)))
                y_hi = int(round(max(a.bbox[1], b.bbox[1]) + 0.35 * sp))
            if y_hi - y_lo < max(4, int(round(0.45 * sp))):
                continue

            strip = np.zeros((y_hi - y_lo, xR - xL), dtype=bool)
            for sc in src_comps:
                ox0 = max(xL, sc.x0)
                ox1 = min(xR, sc.x1)
                oy0 = max(y_lo, sc.y0)
                oy1 = min(y_hi, sc.y1)
                if ox1 > ox0 and oy1 > oy0:
                    strip[oy0 - y_lo : oy1 - y_lo, ox0 - xL : ox1 - xL] |= sc.mask[
                        oy0 - sc.y0 : oy1 - sc.y0, ox0 - sc.x0 : ox1 - sc.x0
                    ]

            W = xR - xL
            if strip.sum() < 0.5 * W:
                continue

            # Extract the outermost thin horizontal stroke per column, ignoring vertical stems/barlines
            xs_hit: list[int] = []
            ys_hit: list[float] = []
            ths_hit: list[int] = []
            max_thick = max(2, int(round(0.50 * sp)))
            stem_run = max(4, int(round(0.75 * sp)))
            for col in range(W):
                col_mask = strip[:, col]
                if not col_mask.any():
                    continue
                runs = _runs(col_mask)
                if any(rb - ra + 1 >= stem_run for ra, rb in runs):
                    continue
                thin = [(ra, rb) for ra, rb in runs if rb - ra + 1 <= max_thick]
                if not thin:
                    continue
                ra, rb = thin[-1] if side == 1 else thin[0]
                xs_hit.append(col)
                ys_hit.append(0.5 * (ra + rb))
                ths_hit.append(rb - ra + 1)

            sloped = abs(a.pos - b.pos) >= 2
            min_cov = 0.48 if sloped else 0.58
            if len(xs_hit) < max(4, int(min_cov * W)):
                continue
            # Must span across the middle of the gap (sloped slurs crossing a staff line can lose
            # a short segment at the crossing, so allow slightly wider start/end margin on them).
            max_start = 0.44 if sloped else 0.36
            min_end = 0.56 if sloped else 0.64
            if xs_hit[0] > max_start * W or xs_hit[-1] < min_end * W:
                continue
            # Reject dashed optional ties (3+ separated horizontal dash segments across the gap,
            # e.g. hymnal multi-stanza optional ties under "i-ha-na" / "toi-vi-o-"); a solid slur
            # or tie has 1 run (or at most 2 if cut once by a staff line).
            n_runs = 1 + sum(1 for k in range(1, len(xs_hit)) if xs_hit[k] - xs_hit[k - 1] >= 2)
            if n_runs >= 3:
                continue
            # Reject thick beams (beams are thicker and straight; slurs/ties are thin and bowed)
            if float(np.median(ths_hit)) > max(2.4, 0.38 * sp):
                continue

            ys_arr = np.asarray(ys_hit, dtype=float)
            n_pts = len(ys_arr)
            k_end = max(2, n_pts // 5)
            y_left = float(np.median(ys_arr[:k_end]))
            y_right = float(np.median(ys_arr[-k_end:]))
            mid_a = n_pts // 3
            mid_b = max(mid_a + 1, (2 * n_pts) // 3)
            y_mid = float(np.median(ys_arr[mid_a:mid_b]))
            y_end = 0.5 * (y_left + y_right)

            # Check genuine bow in the expected direction (smile for below, frown for above).
            # On a sloped slur (e.g. descending 3rd A4->F#4), the lower endpoint may sit nearly
            # level with the apex while the midpoint bows strongly away from the chord line.
            bow = (y_mid - y_end) if side == 1 else (y_end - y_mid)
            bow_l = (y_mid - y_left) if side == 1 else (y_left - y_mid)
            bow_r = (y_mid - y_right) if side == 1 else (y_right - y_mid)
            min_side = 0.0 if abs(a.pos - b.pos) >= 2 else max(0.5, 0.05 * sp)
            if bow < max(1.0, 0.12 * sp) or min(bow_l, bow_r) < min_side or max(bow_l, bow_r) < max(1.0, 0.10 * sp):
                continue
            # Smooth curve check (not jumping wildly between unrelated ink fragments)
            if n_pts >= 4 and float(np.median(np.abs(np.diff(ys_arr)))) > max(1.5, 0.25 * sp):
                continue

            found_bbox = (
                xL + xs_hit[0],
                int(round(y_lo + float(ys_arr.min()) - 1)),
                xL + xs_hit[-1],
                int(round(y_lo + float(ys_arr.max()) + 1)),
            )
            break

        if found_bbox is not None:
            if a.pos == b.pos:
                a.tie_start = True
                _mark(res, "tie", found_bbox, "tie")
            else:
                a.slur_start = True
                b.slur_stop = True
                _mark(res, "slur", found_bbox, "slur")


def _tie_from_halves(
    res: StaffResult,
    notes: list[Item],
    bars: list[Comp],
    arcs: list[Comp],
    staff: Staff,
    sp: float,
) -> None:
    """A tie or slur lying on a staff line is cut in the middle when the line is removed:
    its two halves still start at one note and end at the next note."""
    ordered = sorted((n for n in notes if n.kind == "note" and n.pos is not None), key=lambda n: n.x)
    bar_xs = sorted(b.cx for b in bars)
    in_band = [c for c in arcs if staff.top - 2.3 * sp <= c.cy <= staff.bottom + 2.3 * sp]
    for a, b in zip(ordered, ordered[1:]):
        if a.tie_start or a.slur_start:
            continue
        same_pitch = a.pos == b.pos
        max_span = 22.0 * sp if same_pitch else 7.5 * sp
        if b.x - a.x > max_span or b.x - a.x < 1.15 * sp:
            continue
        if not same_pitch and any(a.x + 0.3 * sp < bx < b.x - 0.3 * sp for bx in bar_xs):
            continue
        ny_a = 0.5 * (a.bbox[1] + a.bbox[3])
        ny_b = 0.5 * (b.bbox[1] + b.bbox[3])
        near_ab = [c for c in in_band if min(abs(c.cy - ny_a), abs(c.cy - ny_b)) <= 2.2 * sp]
        left = [c for c in near_ab if a.x - 0.5 * sp <= c.x0 <= a.x + 1.3 * sp and c.x1 < b.x - 0.4 * sp]
        right = [c for c in near_ab if b.x - 1.3 * sp <= c.x1 <= b.x + 0.5 * sp and c.x0 > a.x + 0.4 * sp]
        matched = False
        for l in left:
            for r in right:
                if (
                    l is not r
                    and l.x1 <= r.x0 + 0.2 * sp
                    and abs(l.cy - r.cy) <= 0.8 * sp
                    and max(l.w, r.w) >= 0.85 * sp
                    and (l.w + r.w) >= 1.2 * sp
                ):
                    bbox = (l.x0, min(l.y0, r.y0), r.x1, max(l.y1, r.y1))
                    if same_pitch:
                        a.tie_start = True
                        _mark(res, "tie", bbox, "tie (halves)")
                    else:
                        a.slur_start = True
                        b.slur_stop = True
                        _mark(res, "slur", bbox, "slur (halves)")
                    matched = True
                    break
            if matched:
                break
        if matched or b.x - a.x > 5.5 * sp or abs(a.pos - b.pos) > 4:
            continue
        # Fallback when one side of a staff-line-cut arc is completely erased (< min_area),
        # leaving a single unmistakable thin curved horn diving straight into a staff line.
        for l in left:
            if (
                l.mask is None
                or not (0.85 * sp <= l.w <= 2.2 * sp and 0.45 * sp <= l.h <= 1.25 * sp)
                or l.area / (l.w * l.h) > 0.36
                or not (a.x - 0.3 * sp <= l.x0 <= a.x + 0.8 * sp and l.x1 < b.x - 0.8 * sp)
            ):
                continue
            ys_l, xs_l = np.nonzero(l.mask)
            if len(xs_l) < 6:
                continue
            q = max(1, l.w // 3)
            y_start = float(np.median(ys_l[xs_l < q])) if (xs_l < q).any() else None
            y_end = float(np.median(ys_l[xs_l >= l.w - q])) if (xs_l >= l.w - q).any() else None
            if y_start is None or y_end is None:
                continue
            below_horn = (
                a.bbox[3] - 0.2 * sp <= l.y0 <= a.bbox[3] + 0.9 * sp
                and any(abs(l.y1 - ly) <= 0.25 * sp for ly in staff.lines)
                and (y_end - y_start) >= 0.25 * sp
            )
            above_horn = (
                a.bbox[1] - 0.9 * sp <= l.y1 <= a.bbox[1] + 0.2 * sp
                and any(abs(l.y0 - ly) <= 0.25 * sp for ly in staff.lines)
                and (y_start - y_end) >= 0.25 * sp
            )
            if below_horn or above_horn:
                bbox = (l.x0, l.y0, int(round(b.x)), l.y1)
                if same_pitch:
                    a.tie_start = True
                    _mark(res, "tie", bbox, "tie (line-cut)")
                else:
                    a.slur_start = True
                    b.slur_stop = True
                    _mark(res, "slur", bbox, "slur (line-cut)")
                break


def _classify_rest(c: Comp, staff: Staff):
    sp = staff.spacing
    if not (staff.top - 0.3 * sp <= c.cy <= staff.bottom + 0.3 * sp):
        return None
    solid = c.area / (c.w * c.h)
    if 0.9 * sp <= c.w <= 1.8 * sp and 0.25 * sp <= c.h <= 0.8 * sp and solid >= 0.8:
        top_gap = abs(c.y0 - staff.lines[1])
        bottom_gap = abs(c.y1 - staff.lines[2])
        if (staff.lines[1] - 0.35 * sp <= c.y0 and c.y1 <= staff.lines[2] + 0.35 * sp
                and min(top_gap, bottom_gap) <= 0.35 * sp):
            return ("whole rest", Fraction(1)) if top_gap < bottom_gap else ("half rest", Fraction(1, 2))
    if c.w <= 1.6 * sp:
        if (2.4 * sp <= c.h <= 4.2 * sp and c.y0 >= staff.top - 0.6 * sp and c.y1 <= staff.bottom + 0.6 * sp
                and not strokes(c, 0.75)):
            return "quarter rest", Fraction(1, 4)
        if 1.2 * sp <= c.h < 2.4 * sp and not strokes(c, 0.55):
            return "eighth rest", Fraction(1, 8)
    return None
