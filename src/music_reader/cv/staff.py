"""Page normalisation and staff geometry.

Everything downstream is expressed in units of the staff spacing (distance between two
adjacent staff lines), so the pipeline does not depend on render resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Staff:
    lines: list[float]  # y of the line centres, top to bottom
    x0: int
    x1: int
    spacing: float
    thickness: float
    system: int = 0
    index: int = 0  # position inside its system, top to bottom
    uid: int = 0  # position on the page, top to bottom
    n_lines: int = 5

    def __post_init__(self):
        if isinstance(self.lines, (list, tuple)):
            self.n_lines = len(self.lines)

    @property
    def top(self) -> float:
        return self.lines[0]

    @property
    def bottom(self) -> float:
        return self.lines[-1]

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def position(self, y: float) -> float:
        """Vertical position in half-spaces above the bottom line (0 = bottom line, 8 = top line).

        Interpolates piecewise between adjacent detected staff lines inside the staff so slightly
        uneven line spacing (e.g. upscaled low-resolution images or scans) does not skew pitches
        or confidence; extrapolates linearly using ``self.spacing / 2`` outside the staff.
        """
        lines = self.lines
        n = len(lines)
        if n >= 2:
            if y <= lines[0]:
                return 2.0 * (n - 1) + (lines[0] - y) / (self.spacing / 2.0)
            if y >= lines[-1]:
                return (lines[-1] - y) / (self.spacing / 2.0)
            for i in range(n - 1):
                if lines[i] <= y <= lines[i + 1]:
                    span = lines[i + 1] - lines[i]
                    if span > 0:
                        return 2.0 * (n - 1 - i) - 2.0 * (y - lines[i]) / span
                    return 2.0 * (n - 1 - i)
        return (self.bottom - y) / (self.spacing / 2.0)

    def y_of(self, position: int) -> float:
        lines = self.lines
        n = len(lines)
        max_pos = 2 * (n - 1)
        if n >= 2 and 0 <= position <= max_pos:
            idx_from_top = (max_pos - position) / 2.0
            lo = int(np.floor(idx_from_top))
            hi = int(np.ceil(idx_from_top))
            if lo == hi:
                return float(lines[lo])
            return float(lines[lo] + (idx_from_top - lo) * (lines[hi] - lines[lo]))
        if n >= 2 and position > max_pos:
            return float(lines[0] - (position - max_pos) * self.spacing / 2.0)
        return float(self.bottom - position * self.spacing / 2.0)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255, paper = 0."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def estimate_skew(bw: np.ndarray, max_deg: float = 3.0, step: float = 0.1) -> float:
    """Angle (degrees, counter-clockwise positive) to rotate the page by to level the staff lines."""
    scale = 1200.0 / max(bw.shape)
    small = cv2.resize(bw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bw
    h, w = small.shape
    centre = (w / 2, h / 2)
    best, best_score = 0.0, -1.0
    for a in np.arange(-max_deg, max_deg + step / 2, step):
        m = cv2.getRotationMatrix2D(centre, float(a), 1.0)
        rot = cv2.warpAffine(small, m, (w, h), flags=cv2.INTER_LINEAR)
        score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
        if score > best_score:
            best, best_score = float(a), score
    return best


def rotate(img: np.ndarray, degrees: float, border: int = 0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def _drop_beams(line_mask: np.ndarray) -> np.ndarray:
    """Remove from the horizontal-stroke mask what is much thicker than a staff line: a long beam (or a beam lying on a
    staff line) survives the opening and would thicken or shift that line's row. The line is only lost over the beam."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
    if n <= 1:
        return line_mask
    t = float(np.median(stats[1:, cv2.CC_STAT_HEIGHT]))
    k = int(np.ceil(2.5 * t)) + 1
    thick = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    if not thick.any():
        return line_mask
    grown = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))  # anti-aliased edges
    return cv2.bitwise_and(line_mask, cv2.bitwise_not(grown))


def detect_staves(bw: np.ndarray, line_count: int | None = None) -> tuple[list[Staff], np.ndarray]:
    """Find 5-line or 4-line staves. Returns (staves sorted top to bottom, staff-line mask)."""
    h, w = bw.shape
    klen = max(30, int((0.05 if line_count == 4 else 0.12) * w))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
    line_mask = _drop_beams(cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel))
    rows = line_mask.sum(axis=1, dtype=np.float64) / 255.0
    if rows.max() <= 0:
        return [], line_mask
    thresh = 0.15 * rows.max()  # staves of very different widths share a page (a full-width rule must not hide a short one)
    centres, thicks, strengths = [], [], []
    y = 0
    while y < h:
        if rows[y] >= thresh:
            y0 = y
            while y < h and rows[y] >= thresh:
                y += 1
            seg = rows[y0:y]
            centres.append(float((np.arange(y0, y) * seg).sum() / seg.sum()))
            thicks.append(y - y0)
            strengths.append(float(seg.max()))
        else:
            y += 1

    def _valid_group(idx: int, n: int) -> bool:
        if idx + n - 1 >= len(centres):
            return False
        d = np.diff(centres[idx : idx + n])
        if not (d.min() >= 4 and d.max() <= 1.35 * d.min() + 2 and abs(d.max() - d.min()) <= 0.30 * d.mean()):
            return False
        sn = strengths[idx : idx + n]
        return min(sn) >= 0.25 * max(sn)

    def _emit(idx: int, n: int) -> Staff:
        c = centres[idx : idx + n]
        sp = float(np.diff(c).mean())
        mid = int(round(c[n // 2]))
        band = line_mask[max(0, mid - 1) : mid + 2].any(axis=0)
        xs = np.nonzero(band)[0]
        x0, x1 = int(xs.min()), int(xs.max())
        if n == 4:
            # Segmented or slightly curved 4-line chant staves often have whiteout gaps around
            # divisiones/neumes or a 1-3px vertical drift near the left/right edges that breaks
            # the long horizontal opening. Recover full horizontal extent where >=3 of the 4
            # staff lines carry horizontal ink runs (>= 0.55*sp), walking outward from [x0, x1]
            # only across small gaps (<= 2.5*sp) so a rubric/drop-cap ("F", "8.", "Psalmus.")
            # or vertical page-gutter bar cannot pull x0 leftward.
            vtol = max(1, int(round(0.14 * sp)))
            k_short = max(6, int(round(0.55 * sp)))
            y_lo = max(0, int(round(c[0])) - vtol - 1)
            y_hi = min(h, int(round(c[-1])) + vtol + 2)
            band_h = cv2.morphologyEx(
                bw[y_lo:y_hi, :], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_short, 1))
            )
            hits = np.zeros(w, dtype=np.int32)
            for yc in c:
                yi = int(round(yc)) - y_lo
                hits += band_h[max(0, yi - vtol) : min(band_h.shape[0], yi + vtol + 1)].any(axis=0).astype(np.int32)
            seg_ok = (hits >= n - 1).astype(np.uint8) * 255
            seg_opened = cv2.morphologyEx(
                seg_ok[None, :], cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_short, 1))
            )[0]
            sxs = np.nonzero(seg_opened)[0]
            if len(sxs):
                max_gap = max(8, int(round(2.5 * sp)))
                left_xs = sxs[sxs <= x0]
                if len(left_xs):
                    cur = x0
                    for col_x in left_xs[::-1]:
                        if cur - int(col_x) <= max_gap:
                            cur = int(col_x)
                        else:
                            break
                    x0 = cur
                right_xs = sxs[sxs >= x1]
                if len(right_xs):
                    cur = x1
                    for col_x in right_xs:
                        if int(col_x) - cur <= max_gap:
                            cur = int(col_x)
                        else:
                            break
                    x1 = cur
        return Staff(c, x0, x1, sp, float(np.mean(thicks[idx : idx + n])), n_lines=n)

    staves: list[Staff] = []
    i = 0
    min_lines = line_count if line_count is not None else 4
    while i + min_lines - 1 < len(centres):
        if line_count in (4, 5):
            if line_count == 4 and _valid_group(i, 5):
                i += 5
                continue
            n = line_count
            if _valid_group(i, n):
                if _valid_group(i + 1, n) and sum(strengths[i + 1 : i + 1 + n]) > sum(strengths[i : i + n]):
                    i += 1
                    continue
                staves.append(_emit(i, n))
                i += n
            else:
                i += 1
        else:
            # Auto mode: prefer 5-line groups whenever a valid 5th line exists
            if _valid_group(i, 5):
                if _valid_group(i + 1, 5) and sum(strengths[i + 1 : i + 6]) > sum(strengths[i : i + 5]):
                    i += 1
                    continue
                staves.append(_emit(i, 5))
                i += 5
            elif _valid_group(i, 4):
                if _valid_group(i + 1, 5):
                    i += 1
                    continue
                if _valid_group(i + 1, 4) and sum(strengths[i + 1 : i + 5]) > sum(strengths[i : i + 4]):
                    i += 1
                    continue
                staves.append(_emit(i, 4))
                i += 4
            else:
                i += 1
    if line_count is None:
        # Segmented or narrow 4-line Gregorian chant staves (e.g. psalm tones with whiteout gaps)
        # can fail the 0.12*w horizontal opening used for full-width 5-line staves. Run a short-kernel
        # 4-line pass for any non-overlapping 4-line staves spanning at least 0.20*w.
        klen4 = max(30, int(0.05 * w))
        if klen4 < klen:
            staves4, mask4 = detect_staves(bw, line_count=4)
            added = False
            for s4 in staves4:
                if s4.x1 - s4.x0 < 0.20 * w or s4.thickness > 0.35 * s4.spacing:
                    continue
                if any(not (s4.bottom < s.top - s.spacing or s4.top > s.bottom + s.spacing) for s in staves):
                    continue
                staves.append(s4)
                added = True
            if added:
                staves.sort(key=lambda s: s.top)
                line_mask = cv2.bitwise_or(line_mask, mask4)
    if line_count is None and any(s.n_lines == 5 for s in staves) and any(s.n_lines == 4 for s in staves):
        sp5 = float(np.median([s.spacing for s in staves if s.n_lines == 5]))
        for k, s in enumerate(staves):
            if s.n_lines != 4 or abs(s.spacing - sp5) > 0.25 * sp5:
                continue
            sp = s.spacing
            ref_strength = float(max(rows[max(0, min(h - 1, int(round(y))))] for y in s.lines))
            if ref_strength <= 0:
                continue
            win = max(3, int(round(0.28 * sp)))

            def _find_line_near(y_est: float) -> float | None:
                ya = max(0, int(round(y_est)) - win)
                yb = min(h, int(round(y_est)) + win + 1)
                if yb <= ya:
                    return None
                seg = rows[ya:yb]
                if seg.max() < 0.45 * ref_strength:
                    return None
                pk = ya + int(np.argmax(seg))
                p0, p1 = max(ya, pk - 2), min(yb, pk + 3)
                sub = rows[p0:p1]
                return float((np.arange(p0, p1) * sub).sum() / max(1e-6, sub.sum()))

            ya_c = _find_line_near(s.top - sp5)
            yb_c = _find_line_near(s.bottom + sp5)
            if ya_c is not None:
                new_lines = [ya_c] + list(s.lines)
                staves[k] = Staff(new_lines, s.x0, s.x1, float(np.diff(new_lines).mean()), s.thickness, n_lines=5)
            elif yb_c is not None:
                new_lines = list(s.lines) + [yb_c]
                staves[k] = Staff(new_lines, s.x0, s.x1, float(np.diff(new_lines).mean()), s.thickness, n_lines=5)
    for k, s in enumerate(staves):
        s.index = s.uid = k
    return staves, line_mask


def group_systems(staves: list[Staff], bw: np.ndarray) -> list[list[Staff]]:
    """Group staves into systems: staves joined by a vertical line at the left edge."""
    systems: list[list[Staff]] = []
    for s in staves:
        if systems and _joined(systems[-1][-1], s, bw):
            systems[-1].append(s)
        else:
            systems.append([s])
    for si, group in enumerate(systems):
        for k, s in enumerate(group):
            s.system, s.index = si, k
    return systems


def _joined(a: Staff, b: Staff, bw: np.ndarray) -> bool:
    if a.n_lines == 4 or b.n_lines == 4:
        return False  # 4-line Gregorian chant staves are monophonic single-staff systems
    sp = a.spacing
    x0 = int(min(a.x0, b.x0))
    xa, xb = max(0, int(x0 - 0.6 * sp)), int(x0 + 0.5 * sp) + 1
    ya, yb = int(a.bottom) + 1, int(b.top)
    if yb - ya < 2:
        return False
    gap = bw[ya:yb, xa:xb].any(axis=1)
    if gap.mean() >= 0.95:
        return True
    # Choral/piano system bracket or brace standing to the left of staff.x0: must span
    # continuously from a.top through b.bottom (not just short verse numbers in the margin).
    bl_xa = max(0, int(x0 - 2.8 * sp))
    bl_xb = max(bl_xa, int(x0 - 0.3 * sp))
    if bl_xb > bl_xa:
        full_ya, full_yb = max(0, int(a.top)), min(bw.shape[0], int(b.bottom) + 1)
        if full_yb > full_ya + 4:
            band = bw[full_ya:full_yb, bl_xa:bl_xb] > 0
            win = max(2, int(round(0.9 * sp)))
            for x in range(0, max(1, band.shape[1] - win + 1)):
                if band[:, x : x + win].any(axis=1).mean() >= 0.95:
                    return True
    return False


def remove_staff_lines(bw: np.ndarray, staves: list[Staff], line_mask: np.ndarray) -> np.ndarray:
    """Erase staff lines, but give back pixels where a symbol crosses the line (ink above and below)."""
    res = bw.copy()
    for s in staves:
        for yc in s.lines:
            a, b = int(np.floor(yc - s.thickness / 2 - 0.5)), int(np.ceil(yc + s.thickness / 2 + 0.5))
            res = _erase_strip(res, bw, a, b, s.x0 - 2, s.x1 + 3, thickness=s.thickness,
                               min_beam_w=max(6, int(round(0.8 * s.spacing))), sp=s.spacing)
    return res


def _erase_strip(res: np.ndarray, orig: np.ndarray, a: int, b: int, xa: int, xb: int, tol: int = 1,
                 thickness: float = 1.5, min_beam_w: int = 8, sp: float = 0.0) -> np.ndarray:
    """Erase rows a..b between columns xa..xb, except in columns where ink continues beyond the strip.

    A column that is only a line is exactly strip-high, so it is erased. If more than ``tol`` extra ink
    pixels touch the strip (a stem crossing it, the cap of a hollow head, an arc lying on the line) or
    a wide horizontal beam lies on the line, the column belongs to a symbol and is kept.
    """
    h, w = res.shape
    a, b = max(1, a), min(h - 2, b)
    xa, xb = max(0, xa), min(w, xb)
    ink = orig[:, xa:xb] > 0
    n = xb - xa
    extra = np.zeros(n, dtype=np.int32)
    for rows in (range(a - 1, max(-1, a - 2 - tol), -1), range(b + 1, min(h, b + 2 + tol))):
        alive = np.ones(n, dtype=bool)
        for y in rows:
            alive &= ink[y]
            extra += alive
    y0, y1 = max(0, a - 1 - tol), min(h, b + 2 + tol)
    cur_run = np.zeros(n, dtype=np.int32)
    max_run = np.zeros(n, dtype=np.int32)
    for y in range(y0, y1):
        row = ink[y]
        cur_run = np.where(row, cur_run + 1, 0)
        max_run = np.maximum(max_run, cur_run)
    beam_col = np.zeros(n, dtype=bool)
    beam_thresh = max(3, int(np.ceil(thickness + 1.5)))
    if sp > 0:
        beam_thresh = min(beam_thresh, max(3, int(round(0.32 * sp))))
    thick_col = max_run > beam_thresh
    if thick_col.any():
        d = np.diff(np.concatenate(([0], thick_col.astype(np.int8), [0])))
        for s0, s1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if s1 - s0 >= min_beam_w:
                beam_col[s0:s1] = True
    very_thick = max_run > max(4, int(np.ceil(thickness + 2.5)))
    erase = (extra <= tol) & (~beam_col) & (~very_thick)
    res[a : b + 1, xa:xb][:, erase] = 0
    return res


@dataclass
class Ledger:
    x0: int
    x1: int
    y: float
    staff: int


def remove_ledger_lines(res: np.ndarray, staves: list[Staff]) -> tuple[np.ndarray, list[Ledger]]:
    """Detect short thin horizontal strokes above/below each staff (ledger lines) and erase them."""
    ledgers: list[Ledger] = []
    orig = res.copy()
    # Precompute connected components on `orig` so we never mistake the flat apex of a
    # wide thin slur/tie arc below/above the staff for a ledger line.
    _n_oc, orig_lab, orig_stats, _ = cv2.connectedComponentsWithStats((orig > 0).astype(np.uint8), connectivity=8)
    for idx_s, s in enumerate(staves):
        sp = s.spacing
        ya, yb = int(max(0, s.top - 5 * sp)), int(min(res.shape[0] - 1, s.bottom + 5 * sp))
        # Clamp to vertical midpoints between neighboring staves so an upper staff
        # cannot steal and erase high ledger lines belonging to the staff below.
        if idx_s > 0:
            ya = max(ya, int((staves[idx_s - 1].bottom + s.top) / 2.0))
        if idx_s + 1 < len(staves):
            yb = min(yb, int((s.bottom + staves[idx_s + 1].top) / 2.0))
        xa, xb = max(0, s.x0), min(res.shape[1], s.x1 + 1)
        # Two passes: standard 1.45*sp first (peels ledger lines cleanly from noteheads sitting on them),
        # then a 1.15*sp pass for shorter bare ledger lines (e.g. above bass staff under tenor D4/E4).
        # 4-line Gregorian chant staves use even shorter ledger lines (~0.95-1.10*sp).
        passes = ((1.45, 0.5), (1.15, 0.38), (0.85, 0.30)) if s.n_lines == 4 else ((1.45, 0.5), (1.15, 0.38))
        for klen_f, max_h_f in passes:
            roi = res[ya:yb, xa:xb].copy()
            # blank the staff itself: only look outside the five lines
            roi[int(s.top - ya - s.thickness) : int(s.bottom - ya + s.thickness) + 1, :] = 0
            klen = max(5, int(klen_f * sp))
            opened = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            for i in range(1, n):
                x, y, w, h, _a = stats[i]
                if h <= max(2.0, max_h_f * sp) and w <= 3.2 * sp:
                    yc = ya + y + h / 2.0
                    # must sit on the staff's half-space grid (even position) within tolerance
                    pos = s.position(yc)
                    if abs(pos - round(pos)) <= 0.45 and int(round(pos)) % 2 == 0:
                        if any(l.staff == s.uid and abs(l.y - yc) <= 0.35 * sp and min(l.x1, xa + x + w) >= max(l.x0, xa + x) for l in ledgers):
                            continue
                        # Guard against erasing the flat apex of a detached or touching slur/tie arc
                        # that happens to graze the +/-1*sp ledger grid in the empty gap between notes.
                        sub_lab = orig_lab[ya + y : ya + y + h, xa + x : xa + x + w]
                        nz_labs = sub_lab[sub_lab > 0]
                        orig_cw = 0
                        orig_ch = 0
                        if len(nz_labs):
                            cid = int(np.bincount(nz_labs).argmax())
                            _cx, _cy, orig_cw, orig_ch, carea = (int(v) for v in orig_stats[cid])
                            # A real isolated ledger line is flat (ch <= 0.35*sp, fill >= 0.65),
                            # and a hollow whole note on a ledger line has aspect ratio < 2.0;
                            # a curved slur/tie bows vertically (ch >= 0.42*sp) with wide aspect (>= 2.0)
                            # and low bounding-box fill (<= 0.46) near the +/-1*sp ledger grid.
                            if (
                                abs(int(round(pos))) <= 2
                                and orig_cw >= 1.7 * sp
                                and 0.42 * sp <= orig_ch <= 1.55 * sp
                                and orig_cw >= 2.0 * max(1, orig_ch)
                                and carea / max(1, orig_cw * orig_ch) <= 0.46
                            ):
                                continue
                            if (
                                orig_cw >= 2.2 * sp
                                and orig_ch <= 1.55 * sp
                                and orig_cw >= 2.0 * max(1, orig_ch)
                                and carea / max(1, orig_cw * orig_ch) <= 0.45
                            ):
                                continue
                        # Even if a slur touches a notehead, its parent component is wide (>=1.9*sp)
                        # and tall (ch >= 0.42*sp), and its flat apex sits in an empty gap with no
                        # notehead vertically inside the middle 60% of the candidate span (unlike a
                        # real isolated ledger line, which is flat ch <= 0.35*sp).
                        if (
                            s.n_lines == 5
                            and abs(int(round(pos))) <= 2
                            and orig_cw >= 1.9 * sp
                            and orig_ch >= 0.42 * sp
                            and w >= 1.0 * sp
                        ):
                            my0 = max(0, int(round(yc - 1.25 * sp)))
                            my1 = min(orig.shape[0], int(round(yc + 1.25 * sp)))
                            mx0 = max(0, int(round(xa + x + 0.2 * w)))
                            mx1 = min(orig.shape[1], int(round(xa + x + 0.8 * w)))
                            if mx1 > mx0 and my1 > my0:
                                col_ink = (orig[my0:my1, mx0:mx1] > 0).sum(axis=0)
                                if int(col_ink.max()) <= max(3, int(round(0.45 * sp))):
                                    continue
                        ledgers.append(Ledger(xa + x, xa + x + w, yc, s.uid))
                        res = _erase_strip(res, orig, ya + y - 1, ya + y + h, xa + x - 1, xa + x + w + 1)
    return res, ledgers
