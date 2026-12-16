"""Camera-photo OMR preprocessing: illumination normalization, perspective/keystone dewarp,
wide-angle deskew, and curved-page staff straightening.

All operations are deterministic (OpenCV + NumPy, no ML) and produce a clean grayscale
image and binary ink mask (ink = 255, paper = 0) ready for ``cv.staff.detect_staves``.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import staff as cvstaff


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Estimate smooth paper background via morphological closing and divide it out.

    Removes shadows, warm lighting gradients, and vignetting while preserving thin staff
    lines and hollow noteheads. On an already-clean white-background scan this is nearly
    an identity transform.
    """
    h, w = gray.shape[:2]
    scale = min(1.0, 600.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray
    sh, sw = small.shape[:2]
    k = max(15, min(35, int(round(0.03 * max(sh, sw))) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=4.0, sigmaY=4.0)
    if scale < 1.0:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = bg_small
    norm = (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


def binarize_camera(gray: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Shadow-tolerant binarization (ink = 255, paper = 0).

    Combines global Otsu on the illumination-normalized image with a high-offset
    Gaussian adaptive threshold (on a lightly smoothed copy to avoid sensor noise)
    so thin staff lines survive glare and sharp shadow edges.
    """
    norm = normalize_illumination(gray) if normalize else gray
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = norm.shape[:2]
    block_size = max(31, int(round(0.035 * min(h, w))) | 1)
    if block_size >= min(h, w):
        block_size = max(3, (min(h, w) - 1) | 1)
    blurred = cv2.GaussianBlur(norm, (3, 3), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 24
    )
    return cv2.bitwise_or(otsu, adaptive)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as (top-left, top-right, bottom-right, bottom-left)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(d))]
    bl = pts[int(np.argmax(d))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_page_quad(gray: np.ndarray) -> np.ndarray | None:
    """Detect a 4-corner sheet-of-paper boundary against a darker background.

    Returns ordered (tl, tr, br, bl) float32 corners in ``gray`` coordinates, or None
    if no clear non-trivial page quad is found.
    """
    h, w = gray.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    sh, sw = small.shape[:2]
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    img_area = float(sh * sw)
    if area < 0.15 * img_area or area > 0.96 * img_area:
        return None
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return None
    quad_s = _order_quad(approx)
    # Ignore nearly axis-aligned bounding boxes that don't need perspective warping.
    x, y, bw, bh = cv2.boundingRect(approx)
    rect = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)
    max_dev = float(np.max(np.linalg.norm(quad_s - rect, axis=1)))
    if max_dev < 0.015 * min(sh, sw):
        return None
    return quad_s / scale


def warp_page_quad(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-warp a detected 4-corner page quad into a flat rectangle."""
    tl, tr, br, bl = _order_quad(quad)
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    dst_w = max(16, int(round(max(w_top, w_bot))))
    dst_h = max(16, int(round(max(h_left, h_right))))
    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return cv2.warpPerspective(gray, mat, (dst_w, dst_h), flags=cv2.INTER_LINEAR, borderValue=255)


def estimate_skew_wide(bw: np.ndarray, max_deg: float = 20.0, step: float = 0.1) -> float:
    """Coarse-to-fine skew estimation up to ``±max_deg`` degrees (CCW positive)."""
    h, w = bw.shape[:2]
    coarse_scale = min(1.0, 600.0 / max(h, w))
    small_c = cv2.resize(bw, None, fx=coarse_scale, fy=coarse_scale, interpolation=cv2.INTER_AREA) if coarse_scale < 1.0 else bw
    hc, wc = small_c.shape[:2]
    cc = (wc / 2.0, hc / 2.0)
    best_c, best_score = 0.0, -1.0
    for a in np.arange(-max_deg, max_deg + 0.5, 1.0):
        m = cv2.getRotationMatrix2D(cc, float(a), 1.0)
        rot = cv2.warpAffine(small_c, m, (wc, hc), flags=cv2.INTER_LINEAR)
        score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
        if score > best_score:
            best_c, best_score = float(a), score

    fine_scale = min(1.0, 1200.0 / max(h, w))
    small_f = cv2.resize(bw, None, fx=fine_scale, fy=fine_scale, interpolation=cv2.INTER_AREA) if fine_scale < 1.0 else bw
    hf, wf = small_f.shape[:2]
    cf = (wf / 2.0, hf / 2.0)
    lo = max(-max_deg, best_c - 1.2)
    hi = min(max_deg, best_c + 1.2)
    best_f, best_score_f = best_c, -1.0
    for a in np.arange(lo, hi + step / 2.0, step):
        m = cv2.getRotationMatrix2D(cf, float(a), 1.0)
        rot = cv2.warpAffine(small_f, m, (wf, hf), flags=cv2.INTER_LINEAR)
        score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
        if score > best_score_f:
            best_f, best_score_f = float(a), score
    return best_f


def _band_angle(roi: np.ndarray, axis: int, max_deg: float = 12.0, step: float = 0.5) -> float:
    """Dominant stroke angle in ``roi`` (axis=1 for horizontal lines, axis=0 for vertical lines)."""
    h, w = roi.shape[:2]
    if h < 16 or w < 16 or not roi.any():
        return 0.0
    centre = (w / 2.0, h / 2.0)
    best, best_score = 0.0, -1.0
    for a in np.arange(-max_deg, max_deg + step / 2.0, step):
        m = cv2.getRotationMatrix2D(centre, float(a), 1.0)
        rot = cv2.warpAffine(roi, m, (w, h), flags=cv2.INTER_LINEAR)
        score = float(np.var(rot.sum(axis=axis, dtype=np.float64)))
        if score > best_score:
            best, best_score = float(a), score
    return best


def _intersect_lines(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> np.ndarray | None:
    det = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(det) < 1e-6:
        return None
    diff = p2 - p1
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / det
    return p1 + t * d1


def correct_keystone_from_content(gray: np.ndarray, bw: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect and unwarp perspective/keystone distortion from staff and stem convergence.

    Used when no outer page border is visible (e.g., tightly cropped photos or synthetic
    perspective warps on white paper). Measures horizontal-line angles in top vs bottom
    halves of the ink region and vertical-stroke angles in left vs right halves.
    """
    h, w = bw.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(bw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else bw
    ys, xs = np.nonzero(small > 0)
    if len(ys) < 100:
        return gray, False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    roi = small[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rh < 40 or rw < 40:
        return gray, False

    hk = max(11, int(0.03 * rw))
    vk = max(11, int(0.03 * rh))
    hmask = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 1)))
    vmask = cv2.morphologyEx(roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))

    # Horizontal-line convergence (top half vs bottom half of ink region)
    ht, hb = hmask[: rh // 2, :], hmask[rh // 2 :, :]
    ht_sum, hb_sum = float(ht.sum()), float(hb.sum())
    if min(ht_sum, hb_sum) >= 0.2 * max(ht_sum, hb_sum, 1.0):
        phi_t = _band_angle(ht, axis=1, max_deg=12.0, step=0.5)
        phi_b = _band_angle(hb, axis=1, max_deg=12.0, step=0.5)
        d_phi = phi_b - phi_t
    else:
        phi_t = phi_b = d_phi = 0.0

    # Vertical-stroke convergence (left half vs right half of ink region)
    vl, vr = vmask[:, : rw // 2], vmask[:, rw // 2 :]
    vl_sum, vr_sum = float(vl.sum()), float(vr.sum())
    if min(vl_sum, vr_sum) >= 0.2 * max(vl_sum, vr_sum, 1.0):
        theta_l = _band_angle(vl, axis=0, max_deg=12.0, step=0.5)
        theta_r = _band_angle(vr, axis=0, max_deg=12.0, step=0.5)
        d_theta = theta_r - theta_l
    else:
        theta_l = theta_r = d_theta = 0.0

    if abs(d_phi) < 2.0 and abs(d_theta) < 2.5:
        return gray, False

    # Extrapolate angles from band centres (0.25, 0.75) to page edges (0, 1).
    # Note: positive rotation angle in getRotationMatrix2D (CCW) means line slopes *up* to the right
    # in y-down image coords: dy/dx = -tan(radians(a)).
    phi_0 = phi_t - 0.5 * d_phi if abs(d_phi) >= 2.0 else 0.0
    phi_h = phi_b + 0.5 * d_phi if abs(d_phi) >= 2.0 else 0.0
    theta_0 = theta_l - 0.5 * d_theta if abs(d_theta) >= 2.5 else 0.0
    theta_w = theta_r + 0.5 * d_theta if abs(d_theta) >= 2.5 else 0.0

    d_top = np.array([1.0, -np.tan(np.radians(phi_0))], dtype=np.float64)
    d_bot = np.array([1.0, -np.tan(np.radians(phi_h))], dtype=np.float64)
    # For vertical strokes rotated CCW by theta, dx/dy = tan(radians(theta)).
    d_left = np.array([np.tan(np.radians(theta_0)), 1.0], dtype=np.float64)
    d_right = np.array([np.tan(np.radians(theta_w)), 1.0], dtype=np.float64)

    p_top = np.array([w / 2.0, 0.0], dtype=np.float64)
    p_bot = np.array([w / 2.0, float(h)], dtype=np.float64)
    p_left = np.array([0.0, h / 2.0], dtype=np.float64)
    p_right = np.array([float(w), h / 2.0], dtype=np.float64)

    tl = _intersect_lines(p_top, d_top, p_left, d_left)
    tr = _intersect_lines(p_top, d_top, p_right, d_right)
    br = _intersect_lines(p_bot, d_bot, p_right, d_right)
    bl = _intersect_lines(p_bot, d_bot, p_left, d_left)
    if any(pt is None for pt in (tl, tr, br, bl)):
        return gray, False

    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return warped, True


def straighten_curved_staves(gray: np.ndarray, bw: np.ndarray) -> tuple[np.ndarray, bool]:
    """Column-wise vertical alignment to flatten curved/bowed staff lines.

    Divides the ink region into vertical strips, measures the vertical offset of
    horizontal staff-line projections via 1D cross-correlation, fits a smooth quadratic
    bow curve, and remaps ``gray`` if significant curvature (>= 3 px) is present.
    """
    h, w = bw.shape[:2]
    klen = max(15, int(0.02 * w))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    col_sums = hmask.sum(axis=0)
    xs = np.nonzero(col_sums > 0)[0]
    if len(xs) < 0.25 * w:
        return gray, False
    x0, x1 = int(xs[0]), int(xs[-1])
    span = x1 - x0
    if span < 100:
        return gray, False

    n_strips = 16
    edges = np.linspace(x0, x1 + 1, n_strips + 1, dtype=int)
    projs = [hmask[:, edges[i] : edges[i + 1]].sum(axis=1, dtype=np.float64) for i in range(n_strips)]
    energies = np.array([p.sum() for p in projs])
    med_energy = float(np.median(energies))
    if med_energy <= 0:
        return gray, False

    valid = [i for i in range(n_strips) if energies[i] >= 0.2 * med_energy]
    if len(valid) < 6:
        return gray, False
    ref_idx = valid[len(valid) // 2]
    ref = projs[ref_idx]

    max_bow = max(10, int(0.04 * h))
    strip_x, strip_dy = [], []
    for i in valid:
        p = projs[i]
        best_s, best_corr = 0, -1.0
        for s in range(-max_bow, max_bow + 1):
            if s >= 0:
                corr = float(np.dot(p[s:], ref[: h - s]))
            else:
                corr = float(np.dot(p[: h + s], ref[-s:]))
            if corr > best_corr:
                best_corr = corr
                best_s = s
        strip_x.append(0.5 * (edges[i] + edges[i + 1]))
        strip_dy.append(float(best_s))

    coeff = np.polyfit(np.array(strip_x), np.array(strip_dy), deg=2)
    x_grid = np.arange(w, dtype=np.float32)
    dy_curve = np.polyval(coeff, x_grid).astype(np.float32)
    # Clamp outside [x0, x1] so margins don't extrapolate wildly
    dy_curve[:x0] = dy_curve[x0]
    dy_curve[x1:] = dy_curve[x1]
    dy_curve -= float(np.mean(dy_curve[x0 : x1 + 1]))
    if float(dy_curve.max() - dy_curve.min()) < 3.0:
        return gray, False

    map_x = np.broadcast_to(x_grid[None, :], (h, w)).astype(np.float32)
    y_grid = np.arange(h, dtype=np.float32)[:, None]
    map_y = (y_grid + dy_curve[None, :]).astype(np.float32)
    straightened = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)
    return straightened, True


def preprocess_camera(
    gray: np.ndarray,
    *,
    straighten_curves: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Full camera-photo preprocessing pipeline.

    Returns ``(clean_gray, bw, skew_degrees)`` where ``clean_gray`` is illumination-normalized,
    perspective/tilt/curve-corrected, and ``bw`` is its shadow-tolerant binary mask.
    """
    quad = detect_page_quad(gray)
    if quad is not None:
        gray = warp_page_quad(gray, quad)

    gray_norm = normalize_illumination(gray)
    bw = binarize_camera(gray_norm, normalize=False)

    skew = estimate_skew_wide(bw, max_deg=20.0, step=0.1)
    if abs(skew) >= 0.15:
        gray_norm = cvstaff.rotate(gray_norm, skew, border=255)
        bw = binarize_camera(gray_norm, normalize=False)

    if quad is None:
        gray_ks, ks_changed = correct_keystone_from_content(gray_norm, bw)
        if ks_changed:
            gray_norm = gray_ks
            bw = binarize_camera(gray_norm, normalize=False)
            fine_skew = estimate_skew_wide(bw, max_deg=3.0, step=0.1)
            if abs(fine_skew) >= 0.15:
                gray_norm = cvstaff.rotate(gray_norm, fine_skew, border=255)
                bw = binarize_camera(gray_norm, normalize=False)
                skew += fine_skew

    if straighten_curves:
        gray_bow, bow_changed = straighten_curved_staves(gray_norm, bw)
        if bow_changed:
            gray_norm = gray_bow
            bw = binarize_camera(gray_norm, normalize=False)

    return gray_norm, bw, skew


def detect_spread_gutter(gray: np.ndarray, bw: np.ndarray | None = None) -> tuple[int, int, bool] | None:
    """Detect a center vertical gutter splitting a 2-page book spread.

    Returns ``(gx0, gx1, has_dark_gutter)`` in ``gray`` x-coordinates where ``[:, :gx0]``
    is the left page and ``[:, gx1:]`` is the right page, or ``None`` for a single page.
    """
    h, w = gray.shape[:2]
    if h < 32 or w < 32 or w <= 1.05 * h:
        return None

    x_lo = int(round(0.40 * w))
    x_hi = int(round(0.60 * w))
    if x_hi <= x_lo + 4:
        return None

    # 1. Check for a dark center gutter shadow / crease line in [0.40*w, 0.60*w].
    y_lo, y_hi = int(round(0.05 * h)), int(round(0.95 * h))
    paper = float(np.percentile(gray[y_lo:y_hi, :], 80))
    dark_thresh = min(200.0, paper - 35.0)
    dark_frac = (gray[y_lo:y_hi, x_lo:x_hi] < dark_thresh).mean(axis=0)
    dark_cols = np.nonzero(dark_frac >= 0.50)[0]
    if len(dark_cols) > 0:
        runs: list[tuple[int, int]] = []
        r0 = r1 = int(dark_cols[0])
        for c in dark_cols[1:]:
            ci = int(c)
            if ci <= r1 + 2:
                r1 = ci
            else:
                runs.append((r0, r1))
                r0 = r1 = ci
        runs.append((r0, r1))
        best_r0, best_r1 = max(runs, key=lambda r: float(dark_frac[r[0] : r[1] + 1].sum()))
        gx0 = x_lo + best_r0
        gx1 = x_lo + best_r1

        # Expand outward slightly to strip soft spine-shadow aprons.
        apron_thresh = min(220.0, paper - 20.0)
        max_expand = max(4, int(round(0.03 * w)))
        left_lim = max(x_lo // 2, gx0 - max_expand)
        right_lim = min(w - 1 - (w - x_hi) // 2, gx1 + max_expand)
        while gx0 > left_lim and (gray[y_lo:y_hi, gx0 - 1] < apron_thresh).mean() >= 0.25:
            gx0 -= 1
        while gx1 < right_lim and (gray[y_lo:y_hi, gx1 + 1] < apron_thresh).mean() >= 0.25:
            gx1 += 1
        return gx0, gx1 + 1, True

    # 2. Flat 2-page spread without a dark center line: require landscape aspect ratio
    #    and a clean vertical whitespace gap between left and right staff columns.
    if w <= 1.15 * h:
        return None

    if bw is None:
        bw = cvstaff.binarize(gray)
    klen = max(15, int(0.04 * w))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    no_staff = hmask[:, x_lo:x_hi].sum(axis=0) == 0
    yb0, yb1 = int(round(0.08 * h)), int(round(0.92 * h))
    low_ink = (bw[yb0:yb1, x_lo:x_hi] > 0).mean(axis=0) < 0.015
    gutter_mask = no_staff & low_ink

    best_len = 0
    best_span: tuple[int, int] | None = None
    cur_start: int | None = None
    for i, ok in enumerate(gutter_mask):
        if ok:
            if cur_start is None:
                cur_start = i
        else:
            if cur_start is not None:
                if i - cur_start > best_len:
                    best_len = i - cur_start
                    best_span = (cur_start, i)
                cur_start = None
    if cur_start is not None and len(gutter_mask) - cur_start > best_len:
        best_len = len(gutter_mask) - cur_start
        best_span = (cur_start, len(gutter_mask))

    min_gap = max(8, int(round(0.012 * w)))
    if best_span is None or best_len < min_gap:
        return None

    mid = x_lo + (best_span[0] + best_span[1]) // 2
    left_h = float(hmask[:, :mid].sum())
    right_h = float(hmask[:, mid:].sum())
    if left_h <= 0 or right_h <= 0 or min(left_h, right_h) < 0.08 * max(left_h, right_h):
        return None
    return mid, mid, False


def split_two_page_spread(gray: np.ndarray, bw: np.ndarray | None = None) -> list[tuple[int, np.ndarray]]:
    """Split a 2-page spread into ``[(x_offset, half_gray), ...]`` in reading order (left, right).

    Returns ``[(0, gray)]`` when ``gray`` is a single page. Strips any detected dark
    center gutter band and normalizes illumination on both halves to remove spine shadow.
    """
    gutter = detect_spread_gutter(gray, bw)
    if gutter is None:
        return [(0, gray)]
    gx0, gx1, has_dark = gutter
    left = gray[:, :gx0].copy()
    right = gray[:, gx1:].copy()
    if has_dark:
        left = normalize_illumination(left)
        right = normalize_illumination(right)
    return [(0, left), (gx1, right)]
