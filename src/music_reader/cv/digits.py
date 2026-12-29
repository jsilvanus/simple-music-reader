"""Read the digits of a time signature from a binary crop.

No learned model: the glyph is compared with digits rendered at run time from Pillow's bundled scalable font and from
OpenCV's Hershey fonts, with the stroke width of the template matched to the glyph's own. A hole count (a 6 has one, an
8 two, a 7 none) corrects the shapes that stroke-weight differences confuse. Church scores use many engraving fonts, so
this is tolerant by design and reports a score; the caller decides whether to trust it. Verified on generated scores
only (see OMR.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SQUEEZES = (85, 100, 115)  # template widths (percent): fonts differ in how wide their digits are
BLUR = 0.9
CANVAS = 32  # normalised digit is fitted into a CANVAS x CANVAS box
_HOLES = {"0": (1,), "1": (0,), "2": (0,), "3": (0,), "4": (0, 1), "5": (0,), "6": (1,), "7": (0,), "8": (2,), "9": (1,)}
_HERSHEY = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX)
VALID_DENOMINATORS = (1, 2, 4, 8, 16)
VALID_NUMERATORS = (2, 3, 4, 5, 6, 7, 8, 9, 12, 15)  # no 1: a lone stem would read as one


@dataclass
class Reading:
    numerator: int
    denominator: int
    score: float  # mean digit similarity, 0..1
    margin: float  # lead over the best other valid reading, 0..1

    @property
    def text(self) -> str:
        return f"{self.numerator}/{self.denominator}"


def stroke_ratio(mask: np.ndarray) -> float:
    """Stroke width relative to the glyph height, from area and contour length (area ~ width * length, perimeter ~ 2 * length)."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    if perim <= 0:
        return 0.15
    return float(np.clip(2.0 * m.sum() / perim / max(1, m.shape[0]), 0.06, 0.45))


def hole_count(mask: np.ndarray, min_area: float) -> int:
    m = np.pad(mask.astype(np.uint8) * 255, 2)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    return sum(1 for i, c in enumerate(cnts) if hier[0][i][3] != -1 and cv2.contourArea(c) >= min_area)


def _normalise(mask: np.ndarray, bands: tuple[tuple[int, int], ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Fit the glyph into the canvas keeping its aspect ratio and blur it. Also returns the weight of each canvas pixel:
    0 on rows where ``bands`` (row ranges of the crop that a removed staff line made unreliable) fall, else 1."""
    weight = np.ones((CANVAS, CANVAS), np.float32)
    h, w = mask.shape
    if h == 0 or w == 0 or not mask.any():
        return np.zeros((CANVAS, CANVAS), np.float32), weight
    s = (CANVAS - 4) / max(h, w)
    nh, nw = max(3, int(round(h * s))), max(3, int(round(w * s)))
    g = cv2.resize(mask.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((CANVAS, CANVAS), np.float32)
    y0, x0 = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = g
    for b0, b1 in bands:
        r0, r1 = y0 + int(np.floor(b0 * nh / h)), y0 + int(np.ceil((b1 + 1) * nh / h))
        weight[max(0, r0) : max(0, r1)] = 0
    return cv2.GaussianBlur(out, (0, 0), BLUR), weight


def _correlation(f: np.ndarray, t: np.ndarray, weight: np.ndarray) -> float:
    """Normalised correlation over the pixels that have weight."""
    sw = weight.sum()
    if sw < 20:
        return 0.0
    fm, tm = (weight * f).sum() / sw, (weight * t).sum() / sw
    fc, tc = f - fm, t - tm
    den = np.sqrt((weight * fc * fc).sum() * (weight * tc * tc).sum())
    return float((weight * fc * tc).sum() / den) if den > 0 else 0.0


@lru_cache(maxsize=4096)
def _template(digit: str, font: int, ratio_bucket: int) -> np.ndarray:
    return _template_variant(digit, font, ratio_bucket, 100)


def _engraving_digit(digit: str) -> np.ndarray:
    """Render a deterministic bold music-engraving (serif/teardrop) digit template using OpenCV primitives."""
    img = np.zeros((160, 140), np.uint8)
    if digit == "0":
        cv2.ellipse(img, (70, 80), (42, 56), 0, 0, 360, 255, -1)
        cv2.ellipse(img, (70, 80), (18, 38), 0, 0, 360, 0, -1)
    elif digit == "1":
        cv2.rectangle(img, (58, 28), (82, 132), 255, -1)
        cv2.rectangle(img, (40, 122), (100, 136), 255, -1)
        cv2.line(img, (62, 34), (44, 48), 255, 12)
    elif digit == "2":
        # Top arch + left teardrop ball + descending stroke + thick flat base
        cv2.ellipse(img, (70, 54), (38, 28), 0, 180, 360, 255, 16)
        cv2.circle(img, (44, 52), 16, 255, -1)
        cv2.ellipse(img, (76, 58), (32, 26), 0, -60, 45, 255, 18)
        pts = np.array([[98, 68], [84, 66], [32, 122], [48, 126]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 255)
        cv2.rectangle(img, (28, 114), (112, 136), 255, -1)
        cv2.rectangle(img, (100, 102), (114, 136), 255, -1)
    elif digit == "3":
        # Upper arch + upper-left ball + waist + lower arch + lower-left ball
        cv2.ellipse(img, (68, 52), (34, 24), 0, 180, 415, 255, 18)
        cv2.circle(img, (44, 50), 13, 255, -1)
        cv2.ellipse(img, (70, 104), (38, 30), 0, -90, 180, 255, 20)
        cv2.circle(img, (42, 104), 15, 255, -1)
        cv2.rectangle(img, (54, 70), (88, 84), 255, -1)
    elif digit == "4":
        cv2.rectangle(img, (72, 24), (94, 134), 255, -1)
        cv2.rectangle(img, (26, 94), (114, 110), 255, -1)
        cv2.line(img, (76, 30), (34, 98), 255, 14)
        cv2.rectangle(img, (56, 124), (110, 136), 255, -1)
    elif digit == "5":
        # Wide flat top bar + left vertical + thick lower right bowl + lower-left ball
        cv2.rectangle(img, (34, 24), (104, 42), 255, -1)
        cv2.rectangle(img, (34, 24), (50, 82), 255, -1)
        cv2.ellipse(img, (70, 102), (38, 32), 0, -110, 180, 255, 20)
        cv2.circle(img, (44, 106), 14, 255, -1)
    elif digit == "6":
        # Thick left curved spine + upper-right ball + full lower bowl
        cv2.ellipse(img, (74, 80), (42, 54), 0, 95, 275, 255, 22)
        cv2.circle(img, (94, 46), 14, 255, -1)
        cv2.ellipse(img, (72, 104), (36, 30), 0, 0, 360, 255, -1)
        cv2.ellipse(img, (72, 104), (15, 14), 0, 0, 360, 0, -1)
    elif digit == "7":
        cv2.rectangle(img, (28, 24), (112, 44), 255, -1)
        pts = np.array([[110, 36], [90, 36], [52, 134], [74, 134]], dtype=np.int32)
        cv2.fillPoly(img, [pts], 255)
    elif digit == "8":
        cv2.ellipse(img, (70, 52), (32, 26), 0, 0, 360, 255, -1)
        cv2.ellipse(img, (70, 52), (14, 12), 0, 0, 360, 0, -1)
        cv2.ellipse(img, (70, 106), (38, 30), 0, 0, 360, 255, -1)
        cv2.ellipse(img, (70, 106), (17, 14), 0, 0, 360, 0, -1)
    elif digit == "9":
        cv2.ellipse(img, (66, 80), (42, 54), 0, -85, 95, 255, 22)
        cv2.circle(img, (46, 114), 14, 255, -1)
        cv2.ellipse(img, (68, 56), (36, 30), 0, 0, 360, 255, -1)
        cv2.ellipse(img, (68, 56), (15, 14), 0, 0, 360, 0, -1)
    return img


@lru_cache(maxsize=16384)
def _template_variant(digit: str, font: int, ratio_bucket: int, squeeze: int) -> np.ndarray:
    ratio = ratio_bucket / 100.0
    size = 120
    img = np.zeros((size * 2, size * 2), np.uint8)
    if font == -2:
        img = _engraving_digit(digit)
    elif font < 0:
        f = ImageFont.load_default(size)
        pil = Image.new("L", img.shape[::-1], 0)
        ImageDraw.Draw(pil).text((size // 2, size // 4), digit, fill=255, font=f, stroke_width=0)
        img = np.array(pil)
        # thicken (or thin) towards the target stroke width
        ys, xs = np.nonzero(img > 127)
        if len(ys):
            h = ys.max() - ys.min() + 1
            have = stroke_ratio((img > 127)[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
            delta = int(round((ratio - have) * h / 2))
            if delta > 0:
                img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * delta + 1,) * 2))
            elif delta < 0:
                img = cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * -delta + 1,) * 2))
    else:
        scale = 3.2
        cv2.putText(img, digit, (size // 2, size + size // 2), _HERSHEY[font], scale, 255, max(1, int(round(ratio * 38 * scale / 2))), cv2.LINE_AA)
    ink = img > 127
    if squeeze != 100:
        ys, xs = np.nonzero(ink)
        crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
        crop = cv2.resize(crop, (max(3, int(crop.shape[1] * squeeze / 100)), crop.shape[0]), interpolation=cv2.INTER_AREA)
        ink = crop > 127
    return _normalise(ink)[0]


def classify_digit(mask: np.ndarray, bands: tuple[tuple[int, int], ...] = ()) -> list[tuple[str, float]]:
    """All digits ranked by similarity (best first); scores are correlations in [-1, 1] after the hole-count adjustment.

    ``bands`` are row ranges of ``mask`` (a crop of the glyph) that are ignored: a staff line crossing a digit takes its
    flat strokes with it when the line is removed."""
    if mask.sum() == 0:
        return []
    ratio_bucket = int(round(stroke_ratio(mask) * 100 / 3) * 3)
    feat, weight = _normalise(mask, bands)
    holes = hole_count(mask, min_area=max(2.0, 0.012 * mask.shape[0] * mask.shape[0]))
    h, w = mask.shape
    # Identify rows not affected by removed staff-line bands so empty regions reflect true glyph shape.
    reliable = np.ones(h, dtype=bool)
    for b0, b1 in bands:
        reliable[max(0, b0) : min(h, b1 + 1)] = False

    def _band_density(r_lo: float, r_hi: float, c_lo: float, c_hi: float, use_rel: bool = True) -> float | None:
        ra, rb = int(round(r_lo * h)), max(int(round(r_lo * h)) + 1, int(round(r_hi * h)))
        ca, cb = int(round(c_lo * w)), max(int(round(c_lo * w)) + 1, int(round(c_hi * w)))
        sub = mask[ra:rb, ca:cb]
        if use_rel:
            rm = reliable[ra:rb]
            if not rm.any():
                return None
            sub = sub[rm]
        return float(sub.mean()) if sub.size else None

    # Geometric open-side and flat-bar cues (especially for bold music-engraving digits where
    # staff-line removal can cut open the inner loop of 6 or close a pinch in 5).
    # Upper-middle band (between 6's upper-right bulb and lower bowl): rows 37%..55%
    umid_l = _band_density(0.37, 0.55, 0.00, 0.36, use_rel=True)
    umid_r = _band_density(0.37, 0.55, 0.64, 1.00, use_rel=True)
    mid_l = _band_density(0.36, 0.62, 0.00, 0.36, use_rel=True)
    mid_r = _band_density(0.36, 0.62, 0.64, 1.00, use_rel=True)
    up_l_corner = _band_density(0.00, 0.22, 0.00, 0.28, use_rel=False)
    up_r = _band_density(0.18, 0.42, 0.64, 1.00, use_rel=True)
    low_r = _band_density(0.45, 0.70, 0.64, 1.00, use_rel=True)
    bot_span = float(mask[max(0, int(0.75 * h)) :, :].any(axis=0).mean()) if h >= 6 else 0.0
    top_span = float(mask[: max(1, int(0.22 * h)), :].any(axis=0).mean()) if h >= 6 else 0.0

    # Purely open on the upper-right middle while solid on the left middle -> 6 or 5 (never 8, 0, 3, 9)
    open_mid_right = (umid_l is not None and umid_r is not None and umid_l >= 0.42 and umid_r <= 0.10)
    # Open on the left middle while solid on the right middle -> 3, 2, 7, 9 (never 8, 0, 6)
    open_mid_left = (mid_l is not None and mid_r is not None and mid_r >= 0.42 and mid_l <= 0.15)
    # Flat horizontal top bar anchored at top-left + open upper-right -> strongly 5 (not 6)
    flat_top_5 = (
        up_l_corner is not None and up_r is not None
        and up_l_corner >= 0.45 and top_span >= 0.65 and up_r <= 0.12
    )
    # Rounded top-left (empty/curved corner) + open upper-middle right -> strongly 6 (not 5 or 8)
    round_top_6 = (
        open_mid_right and up_l_corner is not None and up_l_corner <= 0.36
    )
    # Wide flat bottom bar + open lower-middle right + solid top-right -> strongly 2 (not 8 or 0)
    bot_solid_row = float(mask[max(0, int(0.70 * h)) : max(1, int(0.92 * h)), :].mean(axis=1).max()) if h >= 8 else 0.0
    low_r_2 = _band_density(0.58, 0.76, 0.64, 1.00, use_rel=True)
    flat_bot_2 = (
        bot_span >= 0.75
        and up_r is not None and up_r >= 0.30
        and (
            (low_r is not None and low_r <= 0.12)
            or (bot_solid_row >= 0.85 and low_r_2 is not None and low_r_2 <= 0.35)
        )
    )

    ranked = []
    for d in "0123456789":
        best = max(_correlation(feat, _template_variant(d, f, ratio_bucket, q), weight)
                   for f in (-2, -1, *range(len(_HERSHEY))) for q in SQUEEZES)
        if holes > max(_HOLES[d]):
            # A bold engraving 5's curled lower-left ball or 2's serif base can pinch off a tiny pocket
            if (d == "5" and holes == 1 and flat_top_5) or (d == "2" and holes == 1 and flat_bot_2):
                best -= 0.04
            else:
                best -= 0.3  # a ring that is there cannot be a mistake...
        elif holes < min(_HOLES[d]):
            best -= 0.3 if not bands else 0.04 * (min(_HOLES[d]) - holes)  # ...but a removed staff line may have cut one open
        if open_mid_right and d in ("0", "3", "8", "9"):
            best -= 0.14
        if open_mid_left and d in ("0", "6", "8"):
            best -= 0.10
        if flat_top_5 and d == "6":
            best -= 0.10
        if round_top_6 and d in ("5", "8", "0"):
            best -= 0.10
        if flat_bot_2 and d in ("0", "8", "6", "9"):
            best -= 0.18 if holes == 0 else 0.12
        ranked.append((d, best))
    ranked.sort(key=lambda t: -t[1])
    return ranked


def split_digits(mask: np.ndarray) -> list[np.ndarray]:
    """Split a row of one or two touching digits at the emptiest column near the middle (a 1 is narrow)."""
    h, w = mask.shape
    if w <= 0.85 * h:  # one digit is about 0.5-0.8 of its height wide
        return [mask]
    col = mask.sum(axis=0).astype(np.float32)
    lo, hi = int(0.25 * w), int(0.75 * w) + 1
    cut = lo + int(np.argmin(col[lo:hi]))
    return [mask[:, :cut], mask[:, cut:]]


def _fit_rows(mask: np.ndarray, bands: tuple[tuple[int, int], ...]):
    """Crop to the ink; where an edge of the ink lies in or just beside a band, move it out to the band's edge (the line
    took the flat stroke there). Returns the crop and the bands relative to it."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask, ()
    ya, yb = int(ys.min()), int(ys.max())
    for b0, b1 in bands:
        if b0 < ya <= b1 + 2:
            ya = b0
        if b0 - 2 <= yb < b1:
            yb = b1
    ya, yb = max(0, ya), min(mask.shape[0] - 1, yb)
    rel = tuple((max(0, b0 - ya), min(yb - ya, b1 - ya)) for b0, b1 in bands if b1 >= ya and b0 <= yb)
    return mask[ya : yb + 1, xs.min() : xs.max() + 1], rel


def _candidates(row: np.ndarray, valid: tuple[int, ...], bands, n_best: int = 8) -> list[tuple[int, float]]:
    """Numbers a row of digits can be, with the mean digit score."""
    crop, rel = _fit_rows(row, bands)
    out_parts = []
    for part in split_digits(crop):
        pc, prel = _fit_rows(part, rel)
        out_parts.append(classify_digit(pc, prel))
    if any(not r for r in out_parts):
        return []
    out = []
    for combo in product(*[r[:n_best] for r in out_parts]):
        text = "".join(d for d, _ in combo)
        if text.startswith("0"):
            continue
        n = int(text)
        if n in valid:
            out.append((n, float(np.mean([s for _, s in combo]))))
    return out


def read_time_signature(num_mask: np.ndarray, den_mask: np.ndarray, num_bands=(), den_bands=()) -> Reading | None:
    """Numerator and denominator of a stacked time signature from the ink above and below the middle line.

    ``*_bands``: row ranges of each mask where a removed staff line makes the ink unreliable.
    Returns None when no valid meter is a convincing match."""
    nums = _candidates(num_mask, VALID_NUMERATORS, tuple(num_bands))
    dens = _candidates(den_mask, VALID_DENOMINATORS, tuple(den_bands))
    if not nums or not dens:
        return None
    combos = sorted(((n, d, (sn + sd) / 2) for n, sn in nums for d, sd in dens), key=lambda t: -t[2])
    n, d, score = combos[0]
    other = next((c[2] for c in combos[1:] if (c[0], c[1]) != (n, d)), -1.0)
    return Reading(n, d, score, max(0.0, score - other))
