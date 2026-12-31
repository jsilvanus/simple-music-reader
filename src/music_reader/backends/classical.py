"""Classical computer-vision backend: staff geometry, line removal, connected components, rules.

Deterministic, runs locally, no ML. See OMR.md for what it can and cannot read.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction

import cv2
import numpy as np

from ..assemble import build_voice, infer_key_mode, infer_meter
from ..cv import camera as cvcamera
from ..cv import chant as cvchant
from ..cv import lyrics_ocr as cvlyrics
from ..cv import staff as cvstaff
from ..cv import symbols as cvsym
from ..ir import (Diagnostic, KeySignature, Meter, PageInfo, Score, Source, StaffInfo, SystemInfo)
from ..lyrics import LyricToken, apply_lyrics_to_score
from ..pdfinput import Document
from ..validate import validate
from .base import PageDebug, RecognitionOptions, RecognitionResult

TARGET_SPACING = 16.0  # px; staff spacing we aim for when choosing the render resolution


class ClassicalBackend:
    name = "classical"

    def recognize(self, doc: Document, options: RecognitionOptions) -> RecognitionResult:
        score = Score(
            metadata={"title": options.title} if options.title else {},
            notation="chant" if options.notation == "chant" else "modern",
        )
        result = RecognitionResult(score)
        selected = []
        satb_mode = options.voice in ("all", "satb")
        all_groups: list[tuple[list[cvsym.StaffResult], int, int]] = []
        key_candidates: list[tuple[int, int, int]] = []  # (fifths, page, system)
        ambiguous_systems = 0
        by_clef = 0
        scored_systems = 0
        chosen: list[int] = []
        time_sig_seen = False
        dual_time_sig_seen = False
        detected_meters: list[str] = []
        detected_alt_meters: list[str] = []
        pages = options.pages or list(range(1, len(doc) + 1))
        for pno in pages:
            if not 1 <= pno <= len(doc):
                score.diagnostics.append(Diagnostic("BAD_PAGE", "error", f"page {pno} does not exist ({len(doc)} pages)"))
                continue
            info, dbg, systems, lyric_densities = self._page(doc, pno, options, score)
            score.pages.append(info)
            result.pages.append(dbg)
            for si, group in enumerate(systems):
                k = (options.staff or 1) - 1
                if options.staff is None and len(group) > 1:
                    k, kind = _select_melody_staff(group, lyric_densities[si])
                    if kind == "by_clef":
                        by_clef += 1
                    elif kind == "scored":
                        scored_systems += 1
                    else:
                        ambiguous_systems += 1
                if k >= len(group):
                    score.diagnostics.append(Diagnostic("STAFF_NOT_FOUND", "error",
                        f"system has {len(group)} staves, cannot select staff {k + 1}", Source(pno, None, si)))
                    continue
                res = group[k]
                all_groups.append((group, pno, si))
                score.diagnostics.extend(res.diagnostics)
                dbg.marks.extend(res.marks)
                time_sig_seen |= res.time_sig_seen
                dual_time_sig_seen |= res.dual_time_sig_seen
                if res.time_signature is not None:
                    detected_meters.append(res.time_signature)
                    if not detected_alt_meters and res.alt_time_signatures:
                        detected_alt_meters.extend(res.alt_time_signatures)
                if res.key_fifths is not None:
                    key_candidates.append((res.key_fifths, pno, si))
                selected.append((res, pno, si))
                chosen.append(k + 1)
                for other in group:
                    if other is not res:
                        dbg.marks.extend({**m, "kind": "other-" + m["kind"]} for m in other.marks)
        if ambiguous_systems:
            score.diagnostics.append(Diagnostic("AMBIGUOUS_MELODY_STAFF", "warning",
                f"{ambiguous_systems} system(s) have several staves and no staff was chosen; the first staff is assumed to carry "
                "the melody (use --staff N to choose)"))
        staff_no = options.staff or (max(set(chosen), key=chosen.count) if chosen else 1)
        if options.staff:
            strategy, description = "explicit", f"staff {options.staff} of each system"
        elif ambiguous_systems:
            strategy, description = "assumed-first-staff", "staff 1 of each system (assumed; several staves present)"
        elif scored_systems:
            strategy, description = (
                "scored",
                f"highest-scoring staff of each system (staff {staff_no} across {scored_systems} system(s); clef, lyrics, range, stems)",
            )
        elif by_clef:
            strategy, description = "treble-clef", f"the treble-clef staff of each system (staff {staff_no} of {by_clef} two-staff system(s))"
        else:
            strategy, description = "assumed-first-staff", "staff 1 of each system"
        score.selection = {
            "strategy": strategy,
            "staff": staff_no,
            "ambiguous": bool(ambiguous_systems) and not options.staff,
            "description": description,
        }
        # key
        if options.key:
            score.key = KeySignature.parse(options.key)
        elif key_candidates:
            first = key_candidates[0][0]
            for f, pno, si in key_candidates:
                if f != first:
                    score.diagnostics.append(Diagnostic("KEY_CHANGE", "info",
                        f"key signature changes between systems ({first} to {f} fifths)", Source(pno, None, si)))
                    break
            score.key = KeySignature(first, inferred=True)
        if all_groups:
            _assign_lyrics_to_groups(all_groups, satb_mode=satb_mode)
            page_by_no = {p.page: p for p in result.pages}
            for group, pno, _si in all_groups:
                p_dbg = page_by_no.get(pno)
                if p_dbg is None:
                    continue
                for res in group:
                    p_dbg.marks.extend(m for m in res.marks if m.get("kind") == "lyric")
        voice = build_voice(
            selected,
            score.key,
            score.diagnostics,
            allow_key_changes=not bool(options.key),
            allow_meter_changes=not bool(options.meter),
        )
        if not options.key:
            inferred_mode = infer_key_mode(score.key.fifths, voice)
            score.key = KeySignature(score.key.fifths, inferred_mode, inferred=True)
            if inferred_mode == "minor":
                score.diagnostics.append(Diagnostic("KEY_MODE", "info",
                    f"inferred minor key ({score.key.tonic}m) from tonic/leading-tone evidence"))
            elif key_candidates:
                score.diagnostics.append(Diagnostic("KEY_MODE", "info",
                    "major/minor cannot be told from the key signature; written as major"))
        if satb_mode and all_groups:
            score.diagnostics = [d for d in score.diagnostics if d.code != "CHORD_OR_POLYPHONY"]
            score.voices = _build_satb_voices(
                all_groups,
                score.key,
                score.diagnostics,
                allow_key_changes=not bool(options.key),
                allow_meter_changes=not bool(options.meter),
            )
            score.selection = {
                "strategy": "satb",
                "staff": 1,
                "ambiguous": False,
                "voices": [v.label for v in score.voices],
                "description": f"{len(score.voices)} voice(s): {', '.join(v.label for v in score.voices)}",
            }
        else:
            score.voices = [voice]
        if options.lyrics_text and score.melody is not None:
            has_vec_lyrics = any(e.lyrics for e in score.melody.events() if e.kind == "note")
            if not has_vec_lyrics:
                priors = _note_lyric_ink_priors(score, result.pages)
                apply_lyrics_to_score(score, options.lyrics_text, verse=options.lyrics_verse, note_ink_priors=priors)
        # meter
        if options.meter:
            score.meter = Meter.parse(options.meter)
            score.meter_source = "option"
        elif detected_meters:
            score.meter = Meter.parse(detected_meters[0])
            score.alt_meters = [Meter.parse(m) for m in detected_alt_meters]
            score.meter_source = "printed"
            measures_ne = [m for m in score.voices[0].measures if m.events]
            total_bars = len(measures_ne)
            # First check dual-meter reconciliation when a side-by-side dual time signature was seen
            dual_reconciled = False
            if (dual_time_sig_seen or score.alt_meters) and total_bars >= 6:
                pair = _infer_dual_meters(measures_ne)
                if pair is not None:
                    d_pair = {pair[0].measure_duration, pair[1].measure_duration}
                    p_durs = {score.meter.measure_duration} | {am.measure_duration for am in score.alt_meters}
                    if d_pair != p_durs:
                        cov_pair = sum(1 for m in measures_ne if m.duration in d_pair)
                        cov_printed = sum(1 for m in measures_ne if m.duration in p_durs)
                        if cov_pair >= 0.80 * total_bars and cov_pair >= cov_printed + 3:
                            score.diagnostics.append(Diagnostic("TIME_SIGNATURE_MISMATCH", "warning",
                                f"the printed dual time signature was read as {score.meter} "
                                f"{' '.join(str(a) for a in score.alt_meters)} but {cov_pair}/{total_bars} measures hold "
                                f"{pair[0]} / {pair[1]}; corrected to {pair[0]} {pair[1]}"))
                            score.meter = pair[0]
                            score.alt_meters = [pair[1]]
                            score.meter_source = "reconciled"
                            dual_reconciled = True
            allowed_durs = {score.meter.measure_duration} | {am.measure_duration for am in score.alt_meters}
            bars = infer_meter(score.voices[0].measures)
            if not dual_reconciled and bars is not None and bars.measure_duration not in allowed_durs:
                interior = measures_ne[1:-1] if total_bars >= 4 else measures_ne
                pickup_pair = (
                    total_bars >= 4
                    and measures_ne[0].duration < bars.measure_duration
                    and measures_ne[0].duration + measures_ne[-1].duration == bars.measure_duration
                )
                check_bars = interior if pickup_pair else measures_ne
                matching_bars = sum(1 for m in check_bars if m.duration == bars.measure_duration)
                matching_printed = sum(1 for m in check_bars if m.duration in allowed_durs)
                n_check = len(check_bars)
                if total_bars >= 4 and matching_printed <= 1 and (
                    matching_bars >= 0.6 * n_check
                    or (matching_printed == 0 and matching_bars >= max(4, 0.45 * n_check))
                ):
                    score.diagnostics.append(Diagnostic("TIME_SIGNATURE_MISMATCH", "warning",
                        f"the printed time signature was read as {score.meter} but {matching_bars}/{n_check} measures hold "
                        f"{bars.measure_duration} (as {bars}); corrected to {bars}"))
                    score.meter = Meter(bars.numerator, bars.denominator, inferred=True)
                    score.alt_meters = []
                    score.meter_source = "reconciled"
                else:
                    score.diagnostics.append(Diagnostic("TIME_SIGNATURE_MISMATCH", "warning",
                        f"the printed time signature was read as {score.meter} but most measures hold {bars.measure_duration} "
                        f"(as {bars}); the digits may be misread (use --meter to set it)"))
            if any(m != detected_meters[0] for m in detected_meters[1:]):
                score.diagnostics.append(Diagnostic("TIME_SIGNATURE_CHANGE", "warning",
                    f"time signature differs between systems; the first ({detected_meters[0]}) is used"))
        elif score.notation == "chant":
            score.meter = None
            score.meter_source = None
        else:
            measures_ne = [m for m in score.voices[0].measures if m.events]
            dual_pair = _infer_dual_meters(measures_ne) if dual_time_sig_seen and len(measures_ne) >= 6 else None
            if dual_pair is not None:
                score.meter = dual_pair[0]
                score.alt_meters = [dual_pair[1]]
                score.meter_source = "inferred"
                score.diagnostics.append(Diagnostic("METER_INFERRED", "warning",
                    f"a dual time signature was seen but its digits are not read; meters {dual_pair[0]} / {dual_pair[1]} inferred from the measure lengths"))
            else:
                score.meter = infer_meter(score.voices[0].measures)
                score.meter_source = "inferred"
                if score.meter is not None:
                    what = "a time signature was seen but its digits are not read" if time_sig_seen else "no time signature was found"
                    score.diagnostics.append(Diagnostic("METER_INFERRED", "warning",
                        f"{what}; meter {score.meter} inferred from the measure lengths (use --meter to set it)"))
        score.diagnostics.extend(validate(score))
        return result

    # ------------------------------------------------------------------------------
    def _preprocess_single(self, raw_gray: np.ndarray, analysis_kind: str, used_camera: bool, line_count: int | None = None):
        """Deskew/camera-preprocess a single page (or split half) and detect its staves."""
        if used_camera:
            gray, bw, skew = cvcamera.preprocess_camera(raw_gray)
            staves, line_mask = cvstaff.detect_staves(bw, line_count=line_count)
            return gray, bw, skew, staves, line_mask, True
        bw0 = cvstaff.binarize(raw_gray)
        skew = cvstaff.estimate_skew(bw0)
        gray = cvstaff.rotate(raw_gray, skew, border=255) if abs(skew) >= 0.15 else raw_gray
        bw = cvstaff.binarize(gray)
        staves, line_mask = cvstaff.detect_staves(bw, line_count=line_count)
        if (analysis_kind == "image" and (not staves or abs(skew) >= 2.8)) or (
            not staves and abs(skew) >= 2.8
        ):
            cam_gray, cam_bw, cam_skew = cvcamera.preprocess_camera(raw_gray)
            cam_staves, cam_mask = cvstaff.detect_staves(cam_bw, line_count=line_count)
            if cam_staves:
                return cam_gray, cam_bw, cam_skew, cam_staves, cam_mask, True
        return gray, bw, skew, staves, line_mask, False

    def _prepare_spread_or_page(self, raw_gray: np.ndarray, analysis_kind: str, used_camera: bool, line_count: int | None = None):
        """Preprocess ``raw_gray`` and split into left/right halves if it is a 2-page spread."""
        if used_camera:
            quad = cvcamera.detect_page_quad(raw_gray)
            base_gray = cvcamera.warp_page_quad(raw_gray, quad) if quad is not None else raw_gray
            base_gray = cvcamera.normalize_illumination(base_gray)
            bw0 = cvcamera.binarize_camera(base_gray, normalize=False)
            skew = cvcamera.estimate_skew_wide(bw0, max_deg=20.0, step=0.1)
            if abs(skew) >= 0.15:
                base_gray = cvstaff.rotate(base_gray, skew, border=255)
            base_bw = cvcamera.binarize_camera(base_gray, normalize=False)
        else:
            bw0 = cvstaff.binarize(raw_gray)
            skew = cvstaff.estimate_skew(bw0)
            base_gray = cvstaff.rotate(raw_gray, skew, border=255) if abs(skew) >= 0.15 else raw_gray
            base_bw = cvstaff.binarize(base_gray)

        halves = cvcamera.split_two_page_spread(base_gray, base_bw)
        if len(halves) == 1:
            gray, bw, skew, staves, line_mask, used_camera = self._preprocess_single(
                raw_gray, analysis_kind, used_camera, line_count=line_count
            )
            return gray, skew, [(0, gray, bw, staves, line_mask)], used_camera

        processed = []
        for x_off, half_gray in halves:
            h_gray, h_bw, _h_skew, h_staves, h_mask, h_cam = self._preprocess_single(
                half_gray, analysis_kind, used_camera, line_count=line_count
            )
            used_camera |= h_cam
            processed.append((x_off, h_gray, h_bw, h_staves, h_mask))
        full_gray = np.full(base_gray.shape, 255, dtype=np.uint8)
        for x_off, h_gray, _bw, _st, _lm in processed:
            hh, hw = h_gray.shape[:2]
            full_gray[:hh, x_off : x_off + hw] = h_gray
        return full_gray, skew, processed, used_camera

    def _page(self, doc: Document, pno: int, options: RecognitionOptions, score: Score):
        analysis = doc.analyze(pno - 1)
        dpi = options.dpi or 150.0
        raw_gray, dpi = doc.render(pno - 1, dpi)
        used_camera = options.camera
        line_count = 4 if options.notation == "chant" else (5 if options.notation == "modern" else None)
        gray, skew, regions, used_camera = self._prepare_spread_or_page(
            raw_gray, analysis.kind, used_camera, line_count=line_count
        )

        all_staves = [s for _, _, _, st, _ in regions for s in st]
        if all_staves and not options.dpi:
            sp = float(np.median([s.spacing for s in all_staves]))
            if analysis.kind != "image" and (sp < 0.7 * TARGET_SPACING or sp > 1.6 * TARGET_SPACING):
                dpi = float(min(600.0, max(72.0, dpi * TARGET_SPACING / sp)))
                raw_gray, dpi = doc.render(pno - 1, dpi)
                gray, skew, regions, used_camera = self._prepare_spread_or_page(
                    raw_gray, analysis.kind, used_camera, line_count=line_count
                )
                all_staves = [s for _, _, _, st, _ in regions for s in st]
            elif analysis.kind == "image" and 3.0 <= sp < 8.5:
                # Upscale low-resolution web/scanned images (e.g. sp ~ 4.5-8 px) to TARGET_SPACING
                # so staff-line removal and morphological kernels operate cleanly without collapsing.
                scale = float(min(4.0, TARGET_SPACING / sp))
                up_gray = cv2.resize(raw_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                up_gray_p, up_skew, up_regions, up_cam = self._prepare_spread_or_page(
                    up_gray, analysis.kind, used_camera, line_count=line_count
                )
                up_staves = [s for _, _, _, st, _ in up_regions for s in st]
                if len(up_staves) >= len(all_staves):
                    gray, skew, regions, used_camera = up_gray_p, up_skew, up_regions, up_cam
                    all_staves = up_staves
                    dpi = float(dpi * scale)

        info = PageInfo(pno, analysis.kind, gray.shape[1], gray.shape[0], dpi, music_fonts=analysis.music_fonts,
                        skew_degrees=skew)
        dbg = PageDebug(pno, gray, [], skew_degrees=skew, dpi=dpi)
        if not all_staves:
            score.diagnostics.append(Diagnostic("NO_STAVES", "warning", "no five-line staves found on this page", Source(pno)))
            return info, dbg, [], []

        systems = []
        lyric_densities: list[list[float]] = []
        uid_counter = 0
        lyrics_mode = (options.lyrics_mode or "auto").lower()
        skip_auto_lyrics = lyrics_mode == "off" or (bool(options.lyrics_text) and lyrics_mode == "auto")
        src_path, local_pidx = doc.page_source(pno - 1)
        for x_off, r_gray, r_bw, r_staves, r_mask in regions:
            if not r_staves:
                continue
            sp_med = float(np.median([s.spacing for s in r_staves]))
            if sp_med < 8:
                score.diagnostics.append(Diagnostic("LOW_RESOLUTION", "warning",
                    f"staff spacing is only {sp_med:.1f} px; recognition will be unreliable (try a higher --dpi)", Source(pno)))
            groups = cvstaff.group_systems(r_staves, r_bw)
            region_lyrics: dict[int, list[list[LyricToken]]] = {}
            region_chords: dict[int, list[cvlyrics.ChordToken]] = {}
            if not skip_auto_lyrics:
                if lyrics_mode in ("auto", "pdf") and src_path.suffix.lower() == ".pdf" and analysis.n_text > 0:
                    region_lyrics = cvlyrics.extract_pdf_lyric_lines(
                        src_path,
                        local_pidx,
                        r_staves,
                        dpi / 72.0,
                        skew_degrees=skew,
                        page_shape=gray.shape[:2],
                        x_offset=x_off,
                    )
                    region_chords = cvlyrics.extract_pdf_chord_tokens(
                        src_path,
                        local_pidx,
                        r_staves,
                        dpi / 72.0,
                        skew_degrees=skew,
                        page_shape=gray.shape[:2],
                        x_offset=x_off,
                    )
                if lyrics_mode == "ocr" or (lyrics_mode == "auto" and not region_lyrics):
                    ocr_lines = cvlyrics.extract_raster_lyric_lines(r_gray, r_bw, r_staves)
                    if ocr_lines:
                        region_lyrics = ocr_lines
                if lyrics_mode == "ocr" or (lyrics_mode == "auto" and not region_chords):
                    ocr_chords = cvlyrics.extract_raster_chord_tokens(r_gray, r_bw, r_staves)
                    if ocr_chords:
                        region_chords = ocr_chords
            for a, b in zip(r_staves, r_staves[1:]):
                if a.system != b.system and (b.top - a.bottom) < 9 * a.spacing:
                    if len(groups[a.system]) >= 2 and len(groups[b.system]) >= 2:
                        continue  # consecutive already-grouped grand staves on a compact page
                    score.diagnostics.append(Diagnostic("POSSIBLY_UNGROUPED_STAVES", "warning",
                        "two staves are close together but not joined by a system line; they are treated as separate systems",
                        Source(pno, None, len(systems) + b.system)))
            residual = cvstaff.remove_staff_lines(r_bw, r_staves, r_mask)
            residual, ledgers = cvstaff.remove_ledger_lines(residual, r_staves)
            comps = cvsym.extract_components(residual, sp_med)
            by_staff = _assign(comps, r_staves)
            beams = cvsym.find_beams(residual, sp_med)
            half_holes: list[cvsym.Head] = []
            holes = cvsym.find_holes(cv2.bitwise_and(r_bw, cv2.bitwise_not(beams)), sp_med, half_out=half_holes)
            holes.extend(half_holes)
            r_boxes = _system_boxes(groups, r_gray.shape, r_bw)
            for local_si, group in enumerate(groups):
                si = len(systems)
                results = []
                for s in group:
                    staff_lyric_lines = region_lyrics.get(s.uid, [])
                    staff_chords = region_chords.get(s.uid, [])
                    is_chant = options.notation == "chant" or (options.notation == "auto" and len(s.lines) == 4)
                    if is_chant:
                        score.notation = "chant"
                        r = cvchant.analyze_chant_staff(s, by_staff[s.uid], ledgers, pno, si, holes=holes)
                    elif options.voice in ("all", "satb"):
                        r = cvsym.analyze_staff(s, by_staff[s.uid], ledgers, pno, si, holes, beams, "top")
                        r_bot = cvsym.analyze_staff(s, by_staff[s.uid], ledgers, pno, si, holes, beams, "bottom")
                        if x_off:
                            _offset_staff_result(r_bot, x_off)
                        r._alt_bottom = r_bot  # type: ignore[attr-defined]
                    else:
                        r = cvsym.analyze_staff(s, by_staff[s.uid], ledgers, pno, si, holes, beams, options.voice)
                    if x_off:
                        _offset_staff_result(r, x_off)
                        if staff_lyric_lines:
                            staff_lyric_lines = [
                                [LyricToken(t.text, t.x0 + x_off, t.y0, t.x1 + x_off, t.y1) for t in line]
                                for line in staff_lyric_lines
                            ]
                        if staff_chords:
                            staff_chords = [
                                cvlyrics.ChordToken(c.text, c.x0 + x_off, c.y0, c.x1 + x_off, c.y1)
                                for c in staff_chords
                            ]
                    if staff_lyric_lines:
                        r._lyric_lines = staff_lyric_lines  # type: ignore[attr-defined]
                    if staff_chords:
                        cvlyrics.attach_chords_to_staff_result(r, staff_chords)
                    s.system = si
                    s.uid = uid_counter
                    uid_counter += 1
                    results.append(r)
                    dbg.staves.append(s)
                systems.append(results)
                lyric_densities.append(_lyric_ink_densities(r_bw, groups, local_si))
                info.systems.append(SystemInfo(si, [StaffInfo(s.index, s.lines, s.x0, s.x1, s.spacing, r.clef, r.clef_confirmed)
                                                   for s, r in zip(group, results)]))
            for bx0, by0, bx1, by1 in r_boxes:
                dbg.system_boxes.append((bx0 + x_off, by0, bx1 + x_off, by1))
        return info, dbg, systems, lyric_densities


def _offset_bbox(bbox: tuple | None, x_off: int) -> tuple | None:
    if bbox is None:
        return None
    return (bbox[0] + x_off, bbox[1], bbox[2] + x_off, bbox[3])


def _offset_item(it: cvsym.Item, x_off: int) -> None:
    it.x += x_off
    it.bbox = _offset_bbox(it.bbox, x_off)
    for g in it.graces:
        _offset_item(g, x_off)


def _offset_staff_result(res: cvsym.StaffResult, x_off: int) -> None:
    res.staff.x0 += x_off
    res.staff.x1 += x_off
    for it in res.items:
        _offset_item(it, x_off)
    for m in res.marks:
        if m.get("bbox") is not None:
            m["bbox"] = _offset_bbox(m["bbox"], x_off)
    for d in res.diagnostics:
        if d.source and d.source.bbox is not None:
            d.source.bbox = _offset_bbox(d.source.bbox, x_off)


# Vertical limits of a system crop, in staff spacings beyond the outer staff lines: room for ledger-line notes and
# clefs above, one line of lyrics (plus its descenders) below.
CROP_ABOVE = 3.5
CROP_BELOW = 6.5
CROP_GAP_STAFF = 4.5  # blank rows (in spacings) tolerated between the staff and its lyrics
CROP_GAP_LYRICS = 1.6  # blank rows (in spacings) that end the lyrics block
CROP_ABOVE_MIN = 2.0  # spacings above the top line that are always kept (ledger-line notes)
CROP_LYRICS_END = 5.0  # where, in spacings below the staff, the lyrics normally end
CROP_NEXT_GAP = 1.0  # spacings kept clear above the next staff when looking for the cut
CROP_PAD = 0.5  # margin (in spacings) kept below the last ink row


def _assign(comps, staves) -> dict[int, list]:
    """Give every component to the staff it belongs to (barlines may belong to several)."""
    out = {s.uid: [] for s in staves}
    for c in comps:
        placed = False
        for s in staves:  # thin tall strokes may be barlines spanning several staves
            ov = min(c.y1, s.bottom) - max(c.y0, s.top)
            if ov >= 0.7 * s.height and c.w <= 1.0 * s.spacing and c.x0 >= s.x0 - s.spacing and c.x1 <= s.x1 + 2 * s.spacing:
                out[s.uid].append(c)
                placed = True
        if placed:
            continue
        s = min(staves, key=lambda s: abs(c.cy - (s.top + s.bottom) / 2))
        if s.top - 5 * s.spacing <= c.cy <= s.bottom + 5 * s.spacing and s.x0 - 2 * s.spacing <= c.cx <= s.x1 + 2 * s.spacing:
            out[s.uid].append(c)
    return out


def _ink_bottom(
    bw, x0: int, x1: int, y_start: int, y_cap: int, sp: float,
    lyrics_gap: float = CROP_GAP_LYRICS,
) -> int:
    """Last ink row hanging below a staff.

    lyrics_gap is configurable because a lyric line may be followed by a second
    (volta/alternate) line. Between systems we allow a larger gap between lyric
    lines, while capping the scan above the next staff so its clef cannot be
    mistaken for more lyrics.
    """
    rows = (bw[y_start:y_cap, x0:x1] > 0).any(axis=1)
    last, gap = y_start, 0
    for i, ink in enumerate(rows):
        if ink:
            last, gap = y_start + i, 0
        else:
            gap += 1
            limit = CROP_GAP_STAFF if last < y_start + 2.5 * sp else lyrics_gap
            if gap > limit * sp:
                break
    return last


def _ink_top(bw, x0: int, x1: int, y_start: int, y_cap: int, sp: float) -> int:
    """First row of everything attached to the staff whose top line is y_start (clef, notes, stems, ties, all joined
    through the staff lines), at least CROP_ABOVE_MIN spacings above it for ledger-line notes. Prose and headings that
    only stand close above the staff are separate shapes and stay out."""
    y_end = y_start + int(4 * sp) + 1
    region = (bw[y_cap:y_end, x0:x1] > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(region, connectivity=8)
    row = labels[y_start - y_cap] if y_start - y_cap < labels.shape[0] else labels[-1]
    keep = np.unique(row[row > 0])
    attached = np.isin(labels[: y_start - y_cap + 1], keep)
    rows = np.nonzero(attached.any(axis=1))[0]
    first = y_cap + int(rows[0]) if len(rows) else y_start
    return max(y_cap, min(first, y_start - int(CROP_ABOVE_MIN * sp)))


def _system_boxes(groups, shape, bw=None) -> list[tuple[int, int, int, int]]:
    """Crop box for each system: the full staff width, and vertically the staff plus what hangs on it.

    With the binarised page the box follows the ink: it grows up over clef, high notes and ledger lines, and down over
    the lyrics until a blank gap, so descenders are never cut and headings or prose further away stay out. Between two
    systems the cut goes through the middle of the blank gap (or, if the ink touches, through the emptiest row). Without
    the page the box is limited to CROP_ABOVE / CROP_BELOW spacings beyond the staff (and halfway to the neighbour)."""
    h, w = shape
    xs = [(int(max(0, min(s.x0 for s in g) - 3 * g[0].spacing)), int(min(w, max(s.x1 for s in g) + 1.5 * g[0].spacing)))
          for g in groups]
    if bw is None:
        boxes = []
        for i, g in enumerate(groups):
            sp = g[0].spacing
            top, bottom = g[0].top, g[-1].bottom
            y0 = (groups[i - 1][-1].bottom + top) / 2 if i else top - CROP_ABOVE * sp
            y1 = (bottom + groups[i + 1][0].top) / 2 if i + 1 < len(groups) else bottom + CROP_BELOW * sp
            y0, y1 = max(y0, top - CROP_ABOVE * sp), min(y1, bottom + CROP_BELOW * sp)
            boxes.append((xs[i][0], int(max(0, y0)), xs[i][1], int(min(h, y1))))
        return boxes
    n = len(groups)
    y0s, y1s = [0] * n, [0] * n
    sp0 = groups[0][0].spacing
    y0s[0] = max(0, _ink_top(bw, xs[0][0], xs[0][1], int(groups[0][0].top), max(0, int(groups[0][0].top - 8 * sp0)), sp0)
                 - int(CROP_PAD * sp0))
    for i, g in enumerate(groups):
        sp, bottom = g[0].spacing, int(g[-1].bottom)
        x0, x1 = xs[i]
        pad = int(CROP_PAD * sp)
        if i + 1 == n:
            y1s[i] = min(h, _ink_bottom(bw, x0, x1, bottom, min(h, bottom + int(12 * sp)), sp) + pad)
            continue
        next_top = int(groups[i + 1][0].top)
        # Search the whole lyric area, not just around the nominal end of the first
        # line: alternate/volta lyrics may occupy a second line several spacings lower.
        # Stop the scan before the next staff's clef can enter the crop.
        cap = max(bottom + 1, next_top - int(1.5 * sp))
        last = _ink_bottom(bw, x0, x1, bottom, cap, sp, lyrics_gap=3.5)
        cut = min(last + pad, cap)
        y1s[i] = cut
        # Start the next crop at its own clef / high notes; never duplicate the
        # previous system's descenders, even when the lyrics span multiple lines.
        nsp = groups[i + 1][0].spacing
        next_ink = _ink_top(bw, xs[i + 1][0], xs[i + 1][1], next_top,
                            max(0, next_top - int(8 * nsp)), nsp)
        y0s[i + 1] = max(cut, next_ink - int(CROP_PAD * nsp))
    return [(xs[i][0], int(max(0, y0s[i])), xs[i][1], int(min(h, y1s[i]))) for i in range(n)]


AMBIGUITY_MARGIN = 0.5


def _note_lyric_ink_priors(score: Score, pages: list[PageDebug]) -> list[bool]:
    """Check whether dark ink exists in the lyric band directly below each melody note."""
    voice = score.melody
    if voice is None:
        return []
    page_by_no = {p.page: p for p in pages}
    priors: list[bool] = []
    for ev in voice.events():
        if ev.kind != "note":
            continue
        has_ink = True
        src = ev.source
        if src and src.bbox and src.page in page_by_no and src.staff is not None:
            dbg = page_by_no[src.page]
            staff = next((s for s in dbg.staves if s.system == src.system and s.index == src.staff), None)
            if staff is not None:
                sp = staff.spacing
                img = dbg.image
                h, w = img.shape
                x0 = max(0, int(src.bbox[0] - 0.8 * sp))
                x1 = min(w, int(src.bbox[2] + 0.8 * sp))
                y0 = max(0, int(staff.bottom + 1.5 * sp))
                y1 = min(h, int(staff.bottom + 5.5 * sp))
                if y1 > y0 and x1 > x0:
                    has_ink = bool((img[y0:y1, x0:x1] < 180).any())
        priors.append(has_ink)
    return priors


def _lyric_ink_densities(bw: np.ndarray, groups: list, si: int) -> list[float]:
    """Fraction of horizontal columns with ink in the lyric band below each staff of system ``si``."""
    group = groups[si]
    h, w = bw.shape
    densities: list[float] = []
    for i, s in enumerate(group):
        sp = s.spacing
        x0 = int(max(0, s.x0 + 2 * sp))
        x1 = int(min(w, s.x1))
        y0 = int(s.bottom + 2.4 * sp)
        y1 = int(s.bottom + 5.5 * sp)
        if i + 1 < len(group):
            y1 = min(y1, int(group[i + 1].top - 1.5 * sp))
        elif si + 1 < len(groups):
            y1 = min(y1, int(groups[si + 1][0].top - 1.5 * sp))
        y1 = min(y1, h)
        if y1 > y0 and x1 > x0:
            densities.append(float((bw[y0:y1, x0:x1] > 0).any(axis=0).mean()))
        else:
            densities.append(0.0)
    return densities


def _score_staff(res: cvsym.StaffResult, lyric_density: float) -> float:
    """Score a candidate staff for likelihood of carrying the melody."""
    score = 3.0 if res.clef == "treble" else (1.0 if res.clef == "treble_8" else 0.0)
    score += 3.5 * min(1.0, max(0.0, lyric_density - 0.02) / 0.15)
    base = cvsym.BASE_BASS if res.clef == "bass" else (cvsym.BASE_TREBLE - 7 if res.clef == "treble_8" else cvsym.BASE_TREBLE)
    pitches = [base + it.pos for it in res.items if it.kind == "note" and it.pos is not None]
    if pitches:
        med = float(np.median(pitches))
        in_vocal = sum(28 <= d <= 39 for d in pitches) / len(pitches)  # C4..G5
        score += 1.2 * in_vocal + 1.0 * max(0.0, min(1.0, (med - 21.0) / 15.0))
    stems = [it.stem for it in res.items if it.kind == "note" and it.stem in ("up", "down")]
    if stems:
        up_frac = sum(s == "up" for s in stems) / len(stems)
        score += 0.6 * min(1.0, up_frac * 2.0)
    return score


def _select_melody_staff(group: list[cvsym.StaffResult], lyric_densities: list[float]) -> tuple[int, str]:
    """Choose the melody staff index in a multi-staff system and return (index, strategy_kind)."""
    treble = [i for i, r in enumerate(group) if r.clef == "treble"]
    if len(treble) == 1:  # a bass clef next to a treble clef: the melody is on the treble staff
        return treble[0], "by_clef"
    ranked = sorted(
        ((_score_staff(r, ld), -i, i) for i, (r, ld) in enumerate(zip(group, lyric_densities))),
        reverse=True,
    )
    if ranked[0][0] - ranked[1][0] < AMBIGUITY_MARGIN:
        return 0, "ambiguous"
    return ranked[0][2], "scored"


def _meter_from_duration(d: Fraction) -> Meter | None:
    if not (Fraction(1, 2) <= d <= Fraction(3, 2)):
        return None
    if d.denominator in (1, 2, 4):
        return Meter(int(d * 4), 4, inferred=True)
    if d.denominator == 8:
        return Meter(d.numerator, 8, inferred=True)
    return None


def _infer_dual_meters(measures: list) -> tuple[Meter, Meter] | None:
    """When a score with a dual printed time signature cleanly alternates between two standard bar durations,
    return both meters (primary, alternate)."""
    durs = [m.duration for m in measures if m.events]
    if len(durs) < 6:
        return None
    counts = Counter(durs).most_common(2)
    if len(counts) < 2:
        return None
    (d1, c1), (d2, c2) = counts
    if c2 < 2 or (c1 + c2) < 0.75 * len(durs):
        return None
    m1, m2 = _meter_from_duration(d1), _meter_from_duration(d2)
    if m1 is None or m2 is None:
        return None
    return m1, m2


def _assign_lyrics_to_groups(
    all_groups: list[tuple[list[cvsym.StaffResult], int, int]],
    *,
    satb_mode: bool = False,
) -> None:
    """Attach extracted per-staff lyric lines to StaffResults, handling 2-staff and 4-staff SATB sharing."""
    if not all_groups:
        return
    max_staves = max((len(g) for g, _, _ in all_groups), default=1)
    n_sys = len(all_groups)

    def _tok_count(res: cvsym.StaffResult) -> int:
        return sum(len(line) for line in (getattr(res, "_lyric_lines", None) or ()))

    # Suppress stray footnote text below the bottom staff of the final system when earlier systems
    # have negligible lyrics below that bottom staff while an upper staff carries the choir lyrics.
    if max_staves >= 2 and n_sys >= 2:
        last_k = max_staves - 1
        earlier_bottom_toks = sum(
            _tok_count(g[last_k])
            for g, _, _ in all_groups[:-1]
            if last_k < len(g)
        )
        upper_toks = sum(_tok_count(g[0]) for g, _, _ in all_groups if g)
        if earlier_bottom_toks <= 2 and upper_toks >= 4:
            for g, _, _ in all_groups:
                if last_k < len(g):
                    g[last_k]._lyric_lines = []  # type: ignore[attr-defined]

    staff_tok_counts: dict[int, int] = {
        k: sum(_tok_count(g[k]) for g, _, _ in all_groups if k < len(g))
        for k in range(max_staves)
    }
    staff_has_own: dict[int, bool] = {
        k: staff_tok_counts[k] >= (
            max(3, int(0.2 * staff_tok_counts.get(k - 1, 0)))
            if k > 0 and staff_tok_counts.get(k - 1, 0) >= 6
            else 1
        )
        for k in range(max_staves)
    }

    for group, _pno, _si in all_groups:
        m = len(group)
        for k, res in enumerate(group):
            own_lines = (getattr(res, "_lyric_lines", None) or []) if staff_has_own.get(k, False) else []
            lines = own_lines
            if not lines:
                if m == 2 and k == 1 and not staff_has_own.get(1, False):
                    # 2-staff grand staff (S/A + T/B): shared lyrics printed between treble & bass
                    lines = getattr(group[0], "_lyric_lines", None) or []
                elif m == 4 and k == 1 and not staff_has_own.get(1, False):
                    # 4-staff open SATB where Soprano & Alto share lyrics below Soprano
                    lines = getattr(group[0], "_lyric_lines", None) or []
                elif m == 4 and k == 3 and not staff_has_own.get(3, False):
                    # 4-staff open SATB where Tenor & Bass share lyrics below Tenor
                    lines = getattr(group[2], "_lyric_lines", None) or []
            if lines:
                cvlyrics.attach_lyric_lines_to_staff_result(res, lines, add_marks=bool(own_lines))
                if satb_mode:
                    r_bot = getattr(res, "_alt_bottom", None)
                    if r_bot is not None:
                        cvlyrics.attach_lyric_lines_to_staff_result(r_bot, lines, add_marks=False)


def _has_distinct_bottom(staff_pairs: list[tuple[cvsym.StaffResult, int, int]]) -> bool:
    """Return True when a staff carries two distinct voices (polyphony columns or different note counts/pitches)."""
    for r_top, _, _ in staff_pairs:
        r_bot = getattr(r_top, "_alt_bottom", None)
        if r_bot is None:
            continue
        if any(d.code == "CHORD_OR_POLYPHONY" for d in r_top.diagnostics):
            return True
        t_pos = [it.pos for it in r_top.items if it.kind == "note"]
        b_pos = [it.pos for it in r_bot.items if it.kind == "note"]
        if t_pos != b_pos:
            return True
    return False


def _build_satb_voices(
    all_groups: list[tuple[list[cvsym.StaffResult], int, int]],
    key: KeySignature,
    diagnostics: list[Diagnostic],
    allow_key_changes: bool = True,
    allow_meter_changes: bool = True,
) -> list:
    """Extract all voices across staves into labelled SATB/multi-voice Voice objects."""
    max_staves = max((len(g) for g, _, _ in all_groups), default=1)
    by_staff_idx: dict[int, list[tuple[cvsym.StaffResult, int, int]]] = {k: [] for k in range(max_staves)}
    for group, pno, si in all_groups:
        # Share a detected non-zero key signature and system-level time signature across staves of a grand staff
        sys_key = next((r.key_fifths for r in group if r.key_fifths), None)
        sys_meter = group[0].time_signature if group else None
        for k, r in enumerate(group):
            if sys_key is not None and not r.key_fifths:
                r.key_fifths = sys_key
                r_bot = getattr(r, "_alt_bottom", None)
                if r_bot is not None and not r_bot.key_fifths:
                    r_bot.key_fifths = sys_key
            if k > 0 and len(group) >= 2:
                # Synchronize grand-staff time signatures with the top staff so a misread lower-staff
                # header glyph never forces a spurious meter change on Tenor/Bass.
                r.time_signature = sys_meter
                r_bot = getattr(r, "_alt_bottom", None)
                if r_bot is not None:
                    r_bot.time_signature = sys_meter
            by_staff_idx[k].append((r, pno, si))

    voices = []
    if max_staves == 2:
        # Standard 2-staff SATB grand staff (staff 0: Soprano/Alto, staff 1: Tenor/Bass)
        s0, s1 = by_staff_idx[0], by_staff_idx[1]
        s0_two = _has_distinct_bottom(s0)
        s1_two = _has_distinct_bottom(s1)
        specs = [
            ("S", "Soprano", s0, False, "staff 1 (top)"),
            *( [("A", "Alto", s0, True, "staff 1 (bottom)")] if s0_two else [] ),
            *( [("T", "Tenor", s1, False, "staff 2 (top)")] if s1_two else [] ),
            ("B", "Bass", s1, s1_two, "staff 2 (bottom)" if s1_two else "staff 2"),
        ]
    elif max_staves == 4:
        specs = [
            ("S", "Soprano", by_staff_idx[0], False, "staff 1"),
            ("A", "Alto", by_staff_idx[1], False, "staff 2"),
            ("T", "Tenor", by_staff_idx[2], False, "staff 3"),
            ("B", "Bass", by_staff_idx[3], False, "staff 4"),
        ]
    elif max_staves == 1:
        s0 = by_staff_idx[0]
        if _has_distinct_bottom(s0):
            specs = [
                ("1", "Voice 1", s0, False, "staff 1 (top)"),
                ("2", "Voice 2", s0, True, "staff 1 (bottom)"),
            ]
        else:
            specs = [("1", "melody", s0, False, "staff 1")]
    else:
        specs = []
        vnum = 1
        for k in range(max_staves):
            sk = by_staff_idx[k]
            if _has_distinct_bottom(sk):
                specs.append((str(vnum), f"Staff {k + 1} (top)", sk, False, f"staff {k + 1} (top)"))
                vnum += 1
                specs.append((str(vnum), f"Staff {k + 1} (bottom)", sk, True, f"staff {k + 1} (bottom)"))
                vnum += 1
            else:
                specs.append((str(vnum), f"Staff {k + 1}", sk, False, f"staff {k + 1}"))
                vnum += 1

    for vid, label, pairs, use_bottom, src_staff in specs:
        sel = [
            (getattr(r, "_alt_bottom", r) if use_bottom else r, pno, si)
            for r, pno, si in pairs
        ]
        v_diags: list[Diagnostic] = []
        v = build_voice(
            sel,
            key,
            v_diags if voices else diagnostics,
            allow_key_changes=allow_key_changes,
            allow_meter_changes=allow_meter_changes,
        )
        v.id = vid
        v.label = label
        v.source_staff = src_staff
        voices.append(v)
    return voices
