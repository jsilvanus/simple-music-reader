"""Vector-first PDF backend using PyMuPDF (``pymupdf`` / ``fitz``).

Reads staff lines, system lines, barlines, music-font glyphs (SMuFL, Emmentaler,
legacy Opus/Maestro/Sonata), text digits, and vector path primitives directly
from PDF objects in exact PDF-point geometry. Falls back to
:class:`ClassicalBackend` for raster/image pages or when PyMuPDF is not
installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from ..cv import staff as cvstaff
from ..cv.staff import Staff
from ..cv.symbols import Item, StaffResult
from ..ir import Diagnostic, PageInfo, Score, Source, StaffInfo, SystemInfo
from ..lyrics import align_tokens_to_notes, group_spans_to_lyric_lines
from ..pdfinput import Document
from .base import PageDebug, RecognitionOptions
from .classical import TARGET_SPACING, ClassicalBackend, _lyric_ink_densities, _system_boxes
from .smufl import GlyphInfo, lookup_glyph

try:
    import pymupdf as _fitz
except ImportError:  # pragma: no cover - optional AGPL dependency
    try:
        import fitz as _fitz  # type: ignore
    except ImportError:
        _fitz = None  # type: ignore


@dataclass
class _VecSpan:
    """Single character extracted from ``page.get_text('rawdict')`` in PDF points."""

    char: str
    x0: float
    y0: float
    x1: float
    y1: float
    font: str
    size: float
    glyph: Optional[GlyphInfo] = None

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class _VecDraw:
    """Single path drawing extracted from ``page.get_drawings()`` in PDF points."""

    idx: int
    dtype: str  # "s" (stroke), "f" (fill), "fs" (fill+stroke)
    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    items: list  # PyMuPDF drawing items list

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def ops(self) -> set[str]:
        return {it[0] for it in self.items}


class VectorBackend(ClassicalBackend):
    """Vector-first recognition backend with automatic classical CV fallback."""

    name = "vector"

    def _page(self, doc: Document, pno: int, options: RecognitionOptions, score: Score):
        analysis = doc.analyze(pno - 1)
        if analysis.kind != "vector" or _fitz is None or doc.path.suffix.lower() != ".pdf":
            return super()._page(doc, pno, options, score)

        fitz_doc = _fitz.open(str(doc.path))
        try:
            page = fitz_doc[pno - 1]
            drawings = _extract_drawings(page)
            spans = _extract_spans(page)
        finally:
            fitz_doc.close()

        staves_pt, staff_draw_ids = _detect_vector_staves(drawings)
        if not staves_pt:
            # Render for PageDebug and report NO_STAVES
            dpi = options.dpi or 150.0
            gray, dpi = doc.render(pno - 1, dpi)
            info = PageInfo(pno, analysis.kind, gray.shape[1], gray.shape[0], dpi, music_fonts=analysis.music_fonts)
            dbg = PageDebug(pno, gray, [], dpi=dpi)
            score.diagnostics.append(Diagnostic("NO_STAVES", "warning", "no five-line staves found on this page", Source(pno)))
            return info, dbg, [], []

        sp_pt = float(np.median([s.spacing for s in staves_pt]))
        if options.dpi:
            dpi = float(options.dpi)
        else:
            dpi = float(min(600.0, max(72.0, 72.0 * TARGET_SPACING / sp_pt)))
        scale = dpi / 72.0

        gray, dpi = doc.render(pno - 1, dpi)
        bw = cvstaff.binarize(gray)
        groups_pt, sys_draw_ids = _group_vector_systems(staves_pt, drawings, staff_draw_ids)

        for a, b in zip(staves_pt, staves_pt[1:]):
            if a.system != b.system and (b.top - a.bottom) < 9 * a.spacing:
                score.diagnostics.append(Diagnostic(
                    "POSSIBLY_UNGROUPED_STAVES", "warning",
                    "two staves are close together but not joined by a system line; they are treated as separate systems",
                    Source(pno, None, b.system),
                ))

        used_ids = staff_draw_ids | sys_draw_ids
        rem_draws = [d for d in drawings if d.idx not in used_ids]
        draws_by_staff, spans_by_staff = _assign_vector_objects(rem_draws, spans, staves_pt)

        # Convert staves to pixel coordinates for PageDebug / StaffInfo
        staves_px: list[Staff] = []
        px_by_uid: dict[int, Staff] = {}
        for s in staves_pt:
            s_px = Staff(
                lines=[y * scale for y in s.lines],
                x0=int(round(s.x0 * scale)),
                x1=int(round(s.x1 * scale)),
                spacing=s.spacing * scale,
                thickness=s.thickness * scale,
                system=s.system,
                index=s.index,
                uid=s.uid,
            )
            staves_px.append(s_px)
            px_by_uid[s.uid] = s_px

        groups_px = [[px_by_uid[s.uid] for s in g] for g in groups_pt]
        info = PageInfo(pno, analysis.kind, gray.shape[1], gray.shape[0], dpi, music_fonts=analysis.music_fonts)
        dbg = PageDebug(pno, gray, staves_px, dpi=dpi)

        systems: list[list[StaffResult]] = []
        staves_sorted = sorted(staves_pt, key=lambda s: s.top)
        for si, group in enumerate(groups_pt):
            results: list[StaffResult] = []
            for s_pt in group:
                s_px = px_by_uid[s_pt.uid]
                next_top = next((o.top for o in staves_sorted if o.top > s_pt.bottom), None)
                r = _analyze_vector_staff(
                    s_pt, s_px,
                    draws_by_staff[s_pt.uid],
                    spans_by_staff[s_pt.uid],
                    pno, si, scale, options.voice,
                    next_staff_top_pt=next_top,
                    extract_lyrics=(options.lyrics_mode or "auto").lower() != "off",
                )
                results.append(r)
            systems.append(results)
            info.systems.append(SystemInfo(
                si,
                [StaffInfo(s.index, s.lines, s.x0, s.x1, s.spacing, r.clef, r.clef_confirmed)
                 for s, r in zip(groups_px[si], results)],
            ))

        dbg.system_boxes = _system_boxes(groups_px, gray.shape, bw)
        lyric_densities = [_lyric_ink_densities(bw, groups_px, si) for si in range(len(groups_px))]
        return info, dbg, systems, lyric_densities


# ---------------------------------------------------------------------------
# PyMuPDF extraction helpers
# ---------------------------------------------------------------------------
def _extract_drawings(page) -> list[_VecDraw]:
    out: list[_VecDraw] = []
    for idx, d in enumerate(page.get_drawings()):
        rect = d.get("rect")
        if rect is None:
            continue
        out.append(_VecDraw(
            idx=idx,
            dtype=d.get("type", "s"),
            x0=float(rect.x0),
            y0=float(rect.y0),
            x1=float(rect.x1),
            y1=float(rect.y1),
            width=float(d.get("width") or 0.0),
            items=list(d.get("items", ())),
        ))
    return out


def _extract_spans(page) -> list[_VecSpan]:
    out: list[_VecSpan] = []
    raw = page.get_text("rawdict")
    for blk in raw.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", ()):
            for sp in line.get("spans", ()):
                font = sp.get("font", "")
                size = float(sp.get("size", 0.0))
                for ch in sp.get("chars", ()):
                    c = ch.get("c", "")
                    if not c or c.isspace():
                        continue
                    bx0, by0, bx1, by1 = ch["bbox"]
                    out.append(_VecSpan(
                        char=c,
                        x0=float(bx0), y0=float(by0), x1=float(bx1), y1=float(by1),
                        font=font, size=size,
                        glyph=lookup_glyph(c, font),
                    ))
    return out


# ---------------------------------------------------------------------------
# Staff & system geometry in PDF points
# ---------------------------------------------------------------------------
def _is_horiz_staff_line(d: _VecDraw) -> bool:
    if d.w < 40.0:
        return False
    if d.dtype == "s" and d.ops <= {"l"} and d.h <= 0.35:
        return True
    if d.dtype in ("f", "fs") and d.h <= 0.6:
        return True
    return False


def _detect_vector_staves(drawings: list[_VecDraw]) -> tuple[list[Staff], set[int]]:
    hlines = [d for d in drawings if _is_horiz_staff_line(d)]
    if len(hlines) < 5:
        return [], set()

    # Cluster nearly identical y-positions with overlapping x-ranges
    hlines.sort(key=lambda d: d.cy)
    clusters: list[list[_VecDraw]] = []
    for d in hlines:
        placed = False
        for cl in clusters:
            ref = cl[0]
            ov = min(d.x1, ref.x1) - max(d.x0, ref.x0)
            if abs(d.cy - ref.cy) <= 0.4 and ov >= 0.7 * max(d.w, ref.w):
                cl.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    lines = [
        (float(np.mean([d.cy for d in cl])),
         min(d.x0 for d in cl),
         max(d.x1 for d in cl),
         float(np.mean([max(d.width, d.h, 0.2) for d in cl])),
         [d.idx for d in cl])
        for cl in clusters
    ]
    lines.sort(key=lambda t: t[0])

    staves: list[Staff] = []
    used_ids: set[int] = set()
    i = 0
    while i + 4 < len(lines):
        grp = lines[i : i + 5]
        ys = [g[0] for g in grp]
        gaps = [ys[k + 1] - ys[k] for k in range(4)]
        sp = float(np.median(gaps))
        ov = min(g[2] for g in grp) - max(g[1] for g in grp)
        max_w = max(g[2] - g[1] for g in grp)
        if 2.0 <= sp <= 30.0 and (max(gaps) - min(gaps)) <= 0.2 * sp and ov >= 0.7 * max_w:
            staves.append(Staff(
                lines=ys,
                x0=min(g[1] for g in grp),
                x1=max(g[2] for g in grp),
                spacing=sp,
                thickness=float(np.mean([g[3] for g in grp])),
                uid=len(staves),
            ))
            for g in grp:
                used_ids.update(g[4])
            i += 5
        else:
            i += 1
    return staves, used_ids


def _group_vector_systems(staves: list[Staff], drawings: list[_VecDraw], staff_ids: set[int]) -> tuple[list[list[Staff]], set[int]]:
    if not staves:
        return [], set()
    vlines = [
        d for d in drawings
        if d.idx not in staff_ids and d.w <= max(1.5, 0.5 * staves[0].spacing) and d.h >= 2.0 * staves[0].spacing
    ]
    sys_ids: set[int] = set()
    groups: list[list[Staff]] = [[staves[0]]]
    for s in staves[1:]:
        prev = groups[-1][-1]
        sp = prev.spacing
        joined = False
        for vl in vlines:
            if abs(vl.cx - prev.x0) <= 1.5 * sp and abs(vl.cx - s.x0) <= 1.5 * sp:
                if vl.y0 <= prev.top + 0.5 * sp and vl.y1 >= s.bottom - 0.5 * sp:
                    joined = True
                    sys_ids.add(vl.idx)
                    break
        if joined:
            groups[-1].append(s)
        else:
            groups.append([s])

    for si, g in enumerate(groups):
        for idx, s in enumerate(g):
            s.system = si
            s.index = idx
    return groups, sys_ids


def _assign_vector_objects(
    draws: list[_VecDraw], spans: list[_VecSpan], staves: list[Staff]
) -> tuple[dict[int, list[_VecDraw]], dict[int, list[_VecSpan]]]:
    d_out: dict[int, list[_VecDraw]] = {s.uid: [] for s in staves}
    s_out: dict[int, list[_VecSpan]] = {s.uid: [] for s in staves}

    for d in draws:
        placed = False
        for s in staves:
            ov = min(d.y1, s.bottom) - max(d.y0, s.top)
            if ov >= 0.7 * s.height and d.w <= 1.0 * s.spacing and s.x0 - s.spacing <= d.cx <= s.x1 + 2.0 * s.spacing:
                d_out[s.uid].append(d)
                placed = True
        if placed:
            continue
        best = min(staves, key=lambda s: abs(d.cy - (s.top + s.bottom) / 2.0))
        sp = best.spacing
        if best.top - 5.0 * sp <= d.cy <= best.bottom + 5.0 * sp and best.x0 - 2.0 * sp <= d.cx <= best.x1 + 2.0 * sp:
            d_out[best.uid].append(d)

    staves_sorted = sorted(staves, key=lambda s: s.top)
    for spn in spans:
        placed = False
        if spn.glyph is None:
            for idx, s in enumerate(staves_sorted):
                sp = s.spacing
                next_top = staves_sorted[idx + 1].top if idx + 1 < len(staves_sorted) else None
                y_max = s.bottom + 8.5 * sp
                if next_top is not None:
                    y_max = min(y_max, next_top - 1.2 * sp)
                if s.bottom + 1.2 * sp <= spn.cy <= y_max and s.x0 - 2.0 * sp <= spn.cx <= s.x1 + 2.0 * sp:
                    s_out[s.uid].append(spn)
                    placed = True
                    break
        if placed:
            continue
        best = min(staves, key=lambda s: abs(spn.cy - (s.top + s.bottom) / 2.0))
        sp = best.spacing
        if best.top - 5.0 * sp <= spn.cy <= best.bottom + 5.0 * sp and best.x0 - 2.0 * sp <= spn.cx <= best.x1 + 2.0 * sp:
            s_out[best.uid].append(spn)

    return d_out, s_out


# ---------------------------------------------------------------------------
# Per-staff vector recognition
# ---------------------------------------------------------------------------
def _scale_bbox(bbox: tuple[float, float, float, float], scale: float) -> tuple[int, int, int, int]:
    return (
        int(round(bbox[0] * scale)),
        int(round(bbox[1] * scale)),
        int(round(bbox[2] * scale)),
        int(round(bbox[3] * scale)),
    )


def _is_barline_draw(d: _VecDraw, staff: Staff) -> bool:
    sp = staff.spacing
    if d.w > 0.7 * sp or d.h < 0.8 * staff.height:
        return False
    if d.y0 > staff.top + 0.4 * sp or d.y1 < staff.bottom - 0.4 * sp:
        return False
    # Clef lives at the left edge (within ~3.5*sp of staff.x0); no barline appears there
    if d.cx < staff.x0 + 3.5 * sp:
        return False
    return d.ops <= {"l", "re"} or (d.dtype in ("f", "fs") and d.w <= 0.65 * sp)


def _is_ledger_line(d: _VecDraw, staff: Staff) -> bool:
    sp = staff.spacing
    if d.dtype != "s" or not (d.ops <= {"l"}):
        return False
    if not (0.9 * sp <= d.w <= 3.2 * sp) or d.h > 0.25 * sp:
        return False
    pos = staff.position(d.cy)
    if -1.5 < pos < 9.5:
        return False
    nearest_even = round(pos / 2.0) * 2
    return abs(pos - nearest_even) <= 0.4


def _is_beam_draw(d: _VecDraw, sp: float) -> bool:
    if d.dtype not in ("f", "fs"):
        return False
    if "c" in d.ops or d.w < 0.75 * sp:
        return False
    return True


def _is_stem_draw(d: _VecDraw, sp: float) -> bool:
    if d.w > 0.35 * sp or d.h < 1.6 * sp or d.h > 7.5 * sp:
        return False
    return d.ops <= {"l", "re"}


def _is_notehead_draw(d: _VecDraw, sp: float) -> tuple[bool, bool, bool]:
    """Return (is_notehead, hollow, is_grace)."""
    if "c" not in d.ops:
        return False, False, False
    if not (0.65 * sp <= d.w <= 1.95 * sp and 0.45 * sp <= d.h <= 1.45 * sp):
        return False, False, False
    hollow = d.dtype == "s"
    is_grace = (not hollow) and d.w < 1.0 * sp
    return True, hollow, is_grace


def _is_tie_draw(d: _VecDraw, sp: float) -> bool:
    if d.dtype != "s" or "c" not in d.ops:
        return False
    return d.w >= 1.2 * sp and d.h <= 1.8 * sp


def _detect_time_sig_spans(
    spans: list[_VecSpan], staff: Staff, header_end: float, first_note_x: float
) -> tuple[Optional[str], bool, float, set[int]]:
    """Detect stacked digit or SMuFL time signature in the header.

    Returns (time_sig, seen, max_x, used_span_indices).
    """
    sp = staff.spacing
    limit_x = min(first_note_x, staff.x0 + 18.0 * sp)
    candidates: list[tuple[int, _VecSpan]] = []
    for idx, s in enumerate(spans):
        if s.cx < header_end - 0.5 * sp or s.cx > limit_x:
            continue
        if s.y0 < staff.top - 1.2 * sp or s.y1 > staff.bottom + 1.2 * sp:
            continue
        if s.glyph and s.glyph.kind == "time_sig":
            candidates.append((idx, s))
        elif s.char.isdigit() and 1.2 * sp <= s.size <= 4.5 * sp:
            candidates.append((idx, s))

    if not candidates:
        return None, False, header_end, set()

    # Check single-glyph common/cut time first
    for idx, s in candidates:
        if s.glyph and s.glyph.value in ("C", "C|"):
            ts = "4/4" if s.glyph.value == "C" else "2/2"
            return ts, True, s.x1, {idx}

    mid_y = (staff.top + staff.bottom) / 2.0
    top_digits = [(idx, s) for idx, s in candidates if s.cy < mid_y]
    bot_digits = [(idx, s) for idx, s in candidates if s.cy >= mid_y]
    if not top_digits or not bot_digits:
        return None, False, header_end, set()

    top_digits.sort(key=lambda t: t[1].cx)
    bot_digits.sort(key=lambda t: t[1].cx)
    num_str = "".join(s.glyph.value if s.glyph else s.char for _, s in top_digits)
    den_str = "".join(s.glyph.value if s.glyph else s.char for _, s in bot_digits)
    used = {idx for idx, _ in top_digits} | {idx for idx, _ in bot_digits}
    max_x = max(s.x1 for _, s in candidates if idx in used) if used else header_end
    if num_str.isdigit() and den_str.isdigit() and int(den_str) in (1, 2, 4, 8, 16):
        return f"{int(num_str)}/{int(den_str)}", True, max_x, used
    return None, True, max_x, used


def _classify_accidental_cluster(cluster: list[_VecDraw], sp: float) -> Optional[str]:
    """Classify a small cluster of strokes as '#', 'b', or 'n'."""
    x0 = min(d.x0 for d in cluster)
    x1 = max(d.x1 for d in cluster)
    y0 = min(d.y0 for d in cluster)
    y1 = max(d.y1 for d in cluster)
    w, h = x1 - x0, y1 - y0
    if not (0.3 * sp <= w <= 1.8 * sp and 1.5 * sp <= h <= 3.8 * sp):
        return None

    v_lines = [d for d in cluster if d.w <= 0.35 * sp and d.h >= 1.1 * sp and d.ops <= {"l"}]
    if len(v_lines) == 2:
        v0, v1 = sorted(v_lines, key=lambda d: d.cx)
        if abs(v0.y0 - v1.y0) <= 0.45 * sp and abs(v0.y1 - v1.y1) <= 0.45 * sp:
            return "#"
        if abs(v0.y0 - v1.y0) >= 0.4 * sp:
            return "n"
    if len(v_lines) == 1:
        v0 = v_lines[0]
        others = [d for d in cluster if d is not v0]
        if others and any(d.x1 > v0.cx + 0.15 * sp for d in others):
            return "b"
    return None


def _analyze_vector_staff(
    staff_pt: Staff,
    staff_px: Staff,
    draws: list[_VecDraw],
    spans: list[_VecSpan],
    page: int,
    system: int,
    scale: float,
    voice: str,
    next_staff_top_pt: Optional[float] = None,
    extract_lyrics: bool = True,
) -> StaffResult:
    sp = staff_pt.spacing
    res = StaffResult(staff_px)
    marks: list[dict] = res.marks

    def mark(kind: str, bbox_pt: tuple[float, float, float, float], label: str = "", conf: float = 1.0):
        marks.append({"kind": kind, "bbox": _scale_bbox(bbox_pt, scale), "label": label, "conf": float(conf)})

    def diag(code: str, sev: str, msg: str, bbox_pt: Optional[tuple[float, float, float, float]] = None):
        res.diagnostics.append(Diagnostic(
            code, sev, msg,
            Source(page, _scale_bbox(bbox_pt, scale) if bbox_pt else None, system, staff_px.index),
        ))

    # 1. Partition drawings: detect ledger lines & clef first so clef curls are
    #    never mistaken for noteheads, and stems/C| slashes are never mistaken for barlines.
    ledger_draws = [d for d in draws if _is_ledger_line(d, staff_pt)]
    ledger_ids = {d.idx for d in ledger_draws}
    rem = [d for d in draws if d.idx not in ledger_ids]

    noteheads: list[dict] = []  # {x, cx, cy, bbox, hollow, grace, dur}
    rests: list[dict] = []      # {x, cx, cy, bbox, dur}
    ties: list[_VecDraw] = []
    beams: list[_VecDraw] = []
    stems: list[_VecDraw] = []
    dots: list[dict] = []
    used_draw_ids: set[int] = set()
    used_span_ids: set[int] = set()

    # 2. Detect Clef (music-font glyph or vector strokes in left header)
    header_end = staff_pt.x0

    clef_span = next(
        ((i, s) for i, s in enumerate(sorted(spans, key=lambda x: x.cx))
         if s.glyph and s.glyph.kind == "clef" and s.cx <= staff_pt.x0 + 6.0 * sp),
        None,
    )
    if clef_span is not None:
        ci, cs = clef_span
        res.clef = cs.glyph.value or "treble"
        res.clef_confirmed = True
        header_end = cs.x1
        used_span_ids.add(ci)
        mark("clef", cs.bbox, res.clef)
    else:
        left_draws = [
            d for d in rem
            if d.x0 <= staff_pt.x0 + 5.0 * sp
            and d.y0 >= staff_pt.top - 4.0 * sp and d.y1 <= staff_pt.bottom + 4.0 * sp
        ]
        tall_clef = [d for d in left_draws if d.h >= 4.5 * sp and d.cx < staff_pt.x0 + 3.5 * sp]
        if tall_clef:
            res.clef = "treble"
            res.clef_confirmed = True
            clef_cluster = [d for d in left_draws if d.x0 <= max(t.x1 for t in tall_clef) + 1.2 * sp]
            header_end = max(d.x1 for d in clef_cluster)
            used_draw_ids.update(d.idx for d in clef_cluster)
            cb = (min(d.x0 for d in clef_cluster), min(d.y0 for d in clef_cluster),
                  max(d.x1 for d in clef_cluster), max(d.y1 for d in clef_cluster))
            mark("clef", cb, "treble")
        elif left_draws:
            bass_draws = [d for d in left_draws if d.x0 <= left_draws[0].x0 + 2.5 * sp and d.cx < staff_pt.x0 + 3.5 * sp]
            if bass_draws:
                res.clef = "bass"
                res.clef_confirmed = True
                header_end = max(d.x1 for d in bass_draws)
                used_draw_ids.update(d.idx for d in bass_draws)
                cb = (min(d.x0 for d in bass_draws), min(d.y0 for d in bass_draws),
                      max(d.x1 for d in bass_draws), max(d.y1 for d in bass_draws))
                mark("clef", cb, "bass")

    # Music-font noteheads, rests, dots
    for i, s in enumerate(spans):
        if i in used_span_ids or s.glyph is None:
            continue
        g = s.glyph
        if g.kind == "notehead":
            noteheads.append({
                "x": s.cx, "cx": s.cx, "cy": s.cy, "bbox": s.bbox,
                "hollow": bool(g.hollow), "grace": False, "dur": g.duration,
            })
            used_span_ids.add(i)
        elif g.kind == "rest":
            rests.append({"x": s.cx, "cx": s.cx, "cy": s.cy, "bbox": s.bbox, "dur": g.duration})
            used_span_ids.add(i)
        elif g.kind == "dot":
            dots.append({"cx": s.cx, "cy": s.cy, "bbox": s.bbox})
            used_span_ids.add(i)

    # Vector drawing noteheads (excluding clef & ledger lines)
    for d in rem:
        if d.idx in used_draw_ids:
            continue
        is_nh, hollow, is_grace = _is_notehead_draw(d, sp)
        if is_nh:
            noteheads.append({
                "x": d.cx, "cx": d.cx, "cy": d.cy, "bbox": d.bbox,
                "hollow": hollow, "grace": is_grace, "dur": None,
            })
            used_draw_ids.add(d.idx)

    # Barlines: vertical strokes spanning the staff, NOT touching a notehead and NOT in the clef/C| header
    c_arcs_hdr = [
        d for d in rem
        if d.idx not in used_draw_ids and d.dtype == "s"
        and staff_pt.x0 + 2.5 * sp <= d.cx <= staff_pt.x0 + 16.0 * sp
        and 1.4 * sp <= d.h <= 2.8 * sp and 0.8 * sp <= d.w <= 2.5 * sp
        and abs(d.cy - staff_pt.y_of(4)) <= 0.8 * sp
    ]
    bar_draws = [
        d for d in rem
        if d.idx not in used_draw_ids
        and _is_barline_draw(d, staff_pt)
        and not any(abs(d.cx - nh["cx"]) <= 0.95 * sp and d.y0 - 0.6 * sp <= nh["cy"] <= d.y1 + 0.6 * sp for nh in noteheads)
        and not any(abs(d.cx - ca.cx) <= 0.6 * sp for ca in c_arcs_hdr)
    ]
    used_draw_ids.update(d.idx for d in bar_draws)

    # Group adjacent barline strokes (e.g. final double barline)
    bar_draws.sort(key=lambda d: d.cx)
    bar_groups: list[list[_VecDraw]] = []
    for b in bar_draws:
        if bar_groups and (b.cx - bar_groups[-1][-1].cx) <= 0.9 * sp:
            bar_groups[-1].append(b)
        else:
            bar_groups.append([b])

    # 3. Stems (only near noteheads!), beams (must touch a stem, so whole/half rests stay out), and ties
    for d in rem:
        if d.idx in used_draw_ids:
            continue
        if _is_stem_draw(d, sp) and any(
            abs(d.cx - nh["cx"]) <= 0.95 * sp and d.y0 - 0.6 * sp <= nh["cy"] <= d.y1 + 0.6 * sp
            for nh in noteheads
        ):
            stems.append(d)
            used_draw_ids.add(d.idx)
            continue
        if _is_tie_draw(d, sp):
            ties.append(d)
            used_draw_ids.add(d.idx)
            continue

    for d in rem:
        if d.idx in used_draw_ids:
            continue
        if _is_beam_draw(d, sp) and any(
            d.x0 - 0.35 * sp <= st.cx <= d.x1 + 0.35 * sp
            and (abs(d.cy - st.y0) <= 1.8 * sp or abs(d.cy - st.y1) <= 1.8 * sp)
            for st in stems
        ):
            beams.append(d)
            used_draw_ids.add(d.idx)

    # Rests from drawings (whole/half rects, quarter zigzag, eighth disc+line)
    rem2 = [d for d in rem if d.idx not in used_draw_ids]
    for d in rem2:
        # Whole / half rest
        if d.dtype in ("f", "fs") and 0.7 * sp <= d.w <= 1.75 * sp and 0.25 * sp <= d.h <= 0.75 * sp:
            if abs(d.y0 - staff_pt.y_of(6)) <= 0.35 * sp:
                rests.append({"x": d.cx, "cx": d.cx, "cy": d.cy, "bbox": d.bbox, "dur": Fraction(1)})
                used_draw_ids.add(d.idx)
                continue
            if abs(d.y1 - staff_pt.y_of(4)) <= 0.35 * sp:
                rests.append({"x": d.cx, "cx": d.cx, "cy": d.cy, "bbox": d.bbox, "dur": Fraction(1, 2)})
                used_draw_ids.add(d.idx)
                continue
        # Quarter rest: zigzag polyline
        if d.dtype == "s" and len(d.items) >= 3 and "c" not in d.ops and 2.0 * sp <= d.h <= 3.8 * sp and d.w <= 1.5 * sp:
            rests.append({"x": d.cx, "cx": d.cx, "cy": d.cy, "bbox": d.bbox, "dur": Fraction(1, 4)})
            used_draw_ids.add(d.idx)
            continue

    # Eighth rest: small disc + diagonal line touching it
    rem3 = [d for d in rem if d.idx not in used_draw_ids]
    small_discs = [d for d in rem3 if d.dtype in ("f", "fs") and 0.2 * sp <= d.w <= 0.7 * sp and 0.2 * sp <= d.h <= 0.7 * sp]
    diag_lines = [d for d in rem3 if d.dtype == "s" and d.ops <= {"l"} and 0.3 * sp <= d.w <= 1.2 * sp and 1.1 * sp <= d.h <= 2.4 * sp]
    for disc in small_discs:
        match = next(
            (dl for dl in diag_lines
             if dl.idx not in used_draw_ids and abs(disc.cx - dl.x1) <= 0.6 * sp and abs(disc.cy - dl.y0) <= 0.6 * sp),
            None,
        )
        if match is not None:
            bx = (min(disc.x0, match.x0), min(disc.y0, match.y0), max(disc.x1, match.x1), max(disc.y1, match.y1))
            rests.append({"x": (bx[0] + bx[2]) / 2.0, "cx": (bx[0] + bx[2]) / 2.0, "cy": (bx[1] + bx[3]) / 2.0, "bbox": bx, "dur": Fraction(1, 8)})
            used_draw_ids.add(disc.idx)
            used_draw_ids.add(match.idx)

    # Remaining small discs are augmentation dots
    for disc in small_discs:
        if disc.idx not in used_draw_ids:
            dots.append({"cx": disc.cx, "cy": disc.cy, "bbox": disc.bbox})
            used_draw_ids.add(disc.idx)

    first_event_x = min([n["cx"] for n in noteheads] + [r["cx"] for r in rests] + [staff_pt.x1])

    # 4. Time signature
    ts_str, ts_seen, ts_end, ts_span_ids = _detect_time_sig_spans(spans, staff_pt, header_end, first_event_x)
    used_span_ids.update(ts_span_ids)
    if ts_str is None:
        # Check vector common/cut time arc in header
        rem_hdr = [d for d in rem if d.idx not in used_draw_ids and header_end - 0.5 * sp <= d.cx <= min(first_event_x, staff_pt.x0 + 16.0 * sp)]
        c_arc = next((d for d in rem_hdr if d.dtype == "s" and 1.4 * sp <= d.h <= 2.8 * sp and 0.8 * sp <= d.w <= 2.5 * sp and abs(d.cy - staff_pt.y_of(4)) <= 0.8 * sp), None)
        if c_arc is not None:
            slash = next((d for d in rem_hdr if d is not c_arc and d.w <= 0.4 * sp and d.h >= 2.0 * sp and abs(d.cx - c_arc.cx) <= 0.6 * sp), None)
            ts_str = "2/2" if slash is not None else "4/4"
            ts_seen = True
            ts_end = c_arc.x1
            used_draw_ids.add(c_arc.idx)
            if slash is not None:
                used_draw_ids.add(slash.idx)
            mark("time", c_arc.bbox, ts_str)
    else:
        res.time_signature = ts_str
        res.time_sig_seen = ts_seen
        res.time_signature_confidence = 1.0
        mark("time", (ts_end - 1.5 * sp, staff_pt.top, ts_end, staff_pt.bottom), ts_str)
    if ts_str is not None:
        res.time_signature = ts_str
        res.time_sig_seen = ts_seen
        res.time_signature_confidence = 1.0

    # 5. Accidentals (from music-font spans and remaining drawing clusters)
    accidentals: list[dict] = []  # {kind, cx, cy, bbox}
    for i, s in enumerate(spans):
        if i in used_span_ids or s.glyph is None:
            continue
        if s.glyph.kind == "accidental":
            accidentals.append({"kind": s.glyph.value, "cx": s.cx, "cy": s.cy, "bbox": s.bbox})
            used_span_ids.add(i)

    # Cluster remaining strokes horizontally (within 0.9 * sp) for vector accidentals
    rem_acc = sorted((d for d in rem if d.idx not in used_draw_ids), key=lambda d: d.x0)
    # Exclude flags & triplet brackets & grace slashes near stems
    flag_like_ids: set[int] = set()
    for st in stems:
        for d in rem_acc:
            if d.dtype == "s" and d.ops <= {"l"} and (abs(d.x0 - st.cx) <= 0.65 * sp or abs(d.x1 - st.cx) <= 0.65 * sp):
                if abs(d.y0 - st.y0) <= 1.8 * sp or abs(d.y1 - st.y1) <= 1.8 * sp:
                    flag_like_ids.add(d.idx)

    acc_candidates = [d for d in rem_acc if d.idx not in flag_like_ids and d.w <= 1.8 * sp and d.h <= 3.8 * sp]
    clusters: list[list[_VecDraw]] = []
    for d in acc_candidates:
        placed = False
        for cl in clusters:
            cx0, cx1 = min(c.x0 for c in cl), max(c.x1 for c in cl)
            cy0, cy1 = min(c.y0 for c in cl), max(c.y1 for c in cl)
            if d.x0 <= cx1 + 0.55 * sp and d.x1 >= cx0 - 0.55 * sp and d.y0 <= cy1 + 1.0 * sp and d.y1 >= cy0 - 1.0 * sp:
                cl.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    for cl in clusters:
        kind = _classify_accidental_cluster(cl, sp)
        if kind is not None:
            bx = (min(c.x0 for c in cl), min(c.y0 for c in cl), max(c.x1 for c in cl), max(c.y1 for c in cl))
            accidentals.append({"kind": kind, "cx": (bx[0] + bx[2]) / 2.0, "cy": (bx[1] + bx[3]) / 2.0, "bbox": bx})
            used_draw_ids.update(c.idx for c in cl)

    # Split key-signature accidentals from inline note accidentals
    key_limit_x = ts_end if ts_seen else first_event_x
    key_accs = [a for a in accidentals if header_end - 0.3 * sp <= a["cx"] <= key_limit_x and a["cx"] < first_event_x - 2.3 * sp]
    inline_accs = [a for a in accidentals if a not in key_accs]
    if key_accs:
        sharps = sum(1 for a in key_accs if a["kind"] == "#")
        flats = sum(1 for a in key_accs if a["kind"] == "b")
        if sharps >= flats and sharps > 0:
            res.key_fifths = sharps
        elif flats > 0:
            res.key_fifths = -flats
        for a in key_accs:
            mark("key", a["bbox"], a["kind"])

    # 6. Resolve note durations (stems, beams, flags, dots) & two-voice stacking
    regular_heads = sorted((n for n in noteheads if not n["grace"]), key=lambda n: n["cx"])
    grace_heads = sorted((n for n in noteheads if n["grace"]), key=lambda n: n["cx"])

    # Group regular heads at the same x (within 0.45 * sp) for two-voice chords
    cols: list[list[dict]] = []
    for nh in regular_heads:
        if cols and abs(nh["cx"] - cols[-1][0]["cx"]) <= 0.45 * sp:
            cols[-1].append(nh)
        else:
            cols.append([nh])

    picked_heads: list[dict] = []
    polyphony_warned = False
    for col in cols:
        if len(col) > 1:
            col.sort(key=lambda n: n["cy"])  # top (smaller y) first
            if not polyphony_warned:
                diag("CHORD_OR_POLYPHONY", "warning",
                     f"two voices on one staff; taking the {voice} voice (use --voice to change)",
                     col[0]["bbox"])
                polyphony_warned = True
            picked_heads.append(col[0] if voice == "top" else col[-1])
        else:
            picked_heads.append(col[0])

    # Match stems, beams, flags to each picked head
    flags = [d for d in rem_acc if d.idx in flag_like_ids and d.w >= 0.45 * sp and d.h >= 0.7 * sp]
    items: list[Item] = []
    note_items: list[Item] = []

    for nh in picked_heads:
        pos = int(round(staff_pt.position(nh["cy"])))
        dur = nh["dur"]
        stem_dir: Optional[str] = None
        if dur is None:
            # Find stem attached to this head
            cand_stems = [
                st for st in stems
                if abs(st.cx - nh["cx"]) <= 0.95 * sp
                and st.y0 - 0.6 * sp <= nh["cy"] <= st.y1 + 0.6 * sp
            ]
            # Prefer stem whose x matches voice side if multiple
            best_stem: Optional[_VecDraw] = None
            if cand_stems:
                if len(cand_stems) > 1:
                    best_stem = min(cand_stems, key=lambda st: abs(st.cx - (nh["cx"] + (0.6 * sp if voice == "top" else -0.6 * sp))))
                else:
                    best_stem = cand_stems[0]

            if best_stem is None:
                dur = Fraction(1)
            elif nh["hollow"]:
                dur = Fraction(1, 2)
                stem_dir = "down" if abs(best_stem.y0 - nh["cy"]) < abs(best_stem.y1 - nh["cy"]) else "up"
            else:
                tip_y = best_stem.y1 if abs(best_stem.y0 - nh["cy"]) < abs(best_stem.y1 - nh["cy"]) else best_stem.y0
                stem_dir = "down" if tip_y > nh["cy"] else "up"
                n_beams = sum(
                    1 for bm in beams
                    if bm.x0 - 0.35 * sp <= best_stem.cx <= bm.x1 + 0.35 * sp
                    and min(abs(bm.y0 - tip_y), abs(bm.y1 - tip_y), abs(bm.cy - tip_y)) <= 1.8 * sp
                )
                n_flags = sum(
                    1 for fl in flags
                    if abs(fl.x0 - best_stem.cx) <= 0.45 * sp
                    and min(abs(fl.y0 - tip_y), abs(fl.y1 - tip_y)) <= 1.6 * sp
                )
                n_sub = max(n_beams, n_flags)
                dur = {0: Fraction(1, 4), 1: Fraction(1, 8)}.get(n_sub, Fraction(1, 16))

        # Dots
        n_dots = sum(
            1 for dt in dots
            if 0.6 * sp <= dt["cx"] - nh["cx"] <= 2.5 * sp and abs(dt["cy"] - nh["cy"]) <= 0.9 * sp
        )
        if n_dots:
            dur = dur * (2 - Fraction(1, 2 ** n_dots))

        # Inline accidental immediately before this head
        acc_val: Optional[str] = None
        for a in inline_accs:
            if 0.6 * sp <= nh["cx"] - a["cx"] <= 3.0 * sp and abs(a["cy"] - nh["cy"]) <= 1.1 * sp:
                acc_val = a["kind"]
                mark("accidental", a["bbox"], acc_val)
                break

        bx_px = _scale_bbox(nh["bbox"], scale)
        it = Item(
            kind="note",
            x=nh["cx"] * scale,
            bbox=bx_px,
            conf=1.0,
            comp=0,
            pos=pos,
            duration=dur,
            dots=n_dots,
            accidental=acc_val,
            hollow=nh["hollow"],
            stem=stem_dir,
        )
        items.append(it)
        note_items.append(it)
        mark("note", nh["bbox"], "", 1.0)

    # Grace notes: attach to nearest following main notehead
    for gh in grace_heads:
        target = next((it for it in note_items if it.x > gh["cx"] * scale and (it.x - gh["cx"] * scale) <= 6.5 * sp * scale), None)
        if target is not None:
            g_pos = int(round(staff_pt.position(gh["cy"])))
            target.graces.append(Item(
                kind="note",
                x=gh["cx"] * scale,
                bbox=_scale_bbox(gh["bbox"], scale),
                conf=1.0,
                comp=0,
                pos=g_pos,
                duration=Fraction(1, 8),
            ))
            mark("grace", gh["bbox"], "")

    # Ties: connect consecutive notes of equal pos
    for t in ties:
        for i in range(len(note_items) - 1):
            a, b = note_items[i], note_items[i + 1]
            if a.pos != b.pos:
                continue
            ax, bx = a.x / scale, b.x / scale
            if abs(t.x0 - ax) <= 1.5 * sp and abs(t.x1 - bx) <= 1.5 * sp:
                a.tie_start = True
                mark("tie", t.bbox, "~")
                break

    # Rests
    for r in rests:
        bx_px = _scale_bbox(r["bbox"], scale)
        items.append(Item(
            kind="rest",
            x=r["cx"] * scale,
            bbox=bx_px,
            conf=1.0,
            comp=0,
            duration=r["dur"],
        ))
        mark("rest", r["bbox"], "", 1.0)

    # Triplets: "3" text char over/under 3 consecutive note/rest items
    event_items = sorted(items, key=lambda it: it.x)
    tri_spans = [
        s for i, s in enumerate(spans)
        if i not in used_span_ids and s.char == "3" and 0.8 * sp <= s.size <= 2.6 * sp
    ]
    for ts in tri_spans:
        tx = ts.cx * scale
        # Find 3 consecutive event items spanning tx
        for k in range(len(event_items) - 2):
            grp = event_items[k : k + 3]
            if grp[0].x - 1.5 * sp * scale <= tx <= grp[2].x + 1.5 * sp * scale:
                mid = (grp[0].x + grp[2].x) / 2.0
                if abs(tx - mid) <= 2.0 * sp * scale and all(it.tuplet is None for it in grp):
                    for it in grp:
                        it.tuplet = (3, 2)
                        it.duration = it.duration * Fraction(2, 3)
                    mark("tuplet", ts.bbox, "3")
                    break

    # Barlines
    for bg in bar_groups:
        bx = (min(b.x0 for b in bg), min(b.y0 for b in bg), max(b.x1 for b in bg), max(b.y1 for b in bg))
        cx = (bx[0] + bx[2]) / 2.0
        items.append(Item(
            kind="bar",
            x=cx * scale,
            bbox=_scale_bbox(bx, scale),
            conf=1.0,
            comp=0,
            bar_kind="|",
        ))
        mark("bar", bx, "|")

    # Lyrics: extract text spans in the lyric band below this staff and align to noteheads
    if note_items and extract_lyrics:
        unused_spans = [s for i, s in enumerate(spans) if i not in used_span_ids]
        lyric_lines = group_spans_to_lyric_lines(
            unused_spans,
            staff_pt.bottom,
            sp,
            x_min=header_end,
            x_max=staff_pt.x1 + 2.0 * sp,
            next_staff_top=next_staff_top_pt,
        )
        note_xs_pt = [it.x / scale for it in note_items]
        for line_tokens in lyric_lines:
            aligned = align_tokens_to_notes(note_xs_pt, line_tokens, max_dist=4.0 * sp)
            if any(aligned):
                for idx, (it, syl) in enumerate(zip(note_items, aligned)):
                    if not syl and idx > 0 and note_items[idx - 1].tie_start:
                        it.lyrics.append("_")
                    else:
                        it.lyrics.append(syl or "*")
                for tok in line_tokens:
                    mark("lyric", (tok.x0, tok.y0, tok.x1, tok.y1), tok.text)

    items.sort(key=lambda it: it.x)
    res.items = items
    return res
