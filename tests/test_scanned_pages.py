"""Tests for scanned pages: 2-page book spreads (with/without gutter shadow) and multi-file CLI."""
from __future__ import annotations

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image

from music_reader import cli
from music_reader.backends import RecognitionOptions, get_backend
from music_reader.cv import camera as cvcamera
from music_reader.pdfinput import Document

from tests.helpers import events, parse_abc, spec
from tests.synth import StaffSpec, SystemSpec, parse_measures, rasterize_pdf, render_pdf

pytestmark = pytest.mark.integration

LEFT_MELODY = "E4q G4q B4q D5q | C5h A4q rq"
RIGHT_MELODY = "F4q A4q C5q E5q | D5h B4q G4q"
WIDE_MELODY = "E4q F4q G4q A4q | B4q C5q D5q E5q | C5h G4h"


def _render_to_gray(pdf_path, dpi: float = 200.0) -> np.ndarray:
    pdf = pdfium.PdfDocument(str(pdf_path))
    arr = np.ascontiguousarray(pdf[0].render(scale=dpi / 72.0, grayscale=True).to_numpy())
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr


def _make_spread_pdf(tmp_path, left_melody: str, right_melody: str, *, dark_gutter: bool, dpi: float = 200.0):
    left_pdf = tmp_path / "left.pdf"
    right_pdf = tmp_path / "right.pdf"
    render_pdf(left_pdf, [[SystemSpec([StaffSpec(parse_measures(left_melody))])]], sp=5.5)
    render_pdf(right_pdf, [[SystemSpec([StaffSpec(parse_measures(right_melody))])]], sp=5.5)

    left_img = _render_to_gray(left_pdf, dpi=dpi)
    right_img = _render_to_gray(right_pdf, dpi=dpi)
    h = max(left_img.shape[0], right_img.shape[0])
    w_l, w_r = left_img.shape[1], right_img.shape[1]
    spread = np.full((h, w_l + w_r), 255, dtype=np.uint8)
    spread[: left_img.shape[0], :w_l] = left_img
    spread[: right_img.shape[0], w_l:] = right_img

    if dark_gutter:
        # Simulate a dark book-spine gutter line + soft shadow apron around the center.
        cx = w_l
        for dx in range(-18, 19):
            col = cx + dx
            if 0 <= col < spread.shape[1]:
                if abs(dx) <= 4:
                    spread[:, col] = np.minimum(spread[:, col], 25)
                else:
                    fade = int(140 + (abs(dx) - 4) * 7)
                    spread[:, col] = np.minimum(spread[:, col], min(255, fade))

    out_pdf = tmp_path / ("spread_dark.pdf" if dark_gutter else "spread_flat.pdf")
    Image.fromarray(spread).save(str(out_pdf), resolution=dpi)
    return out_pdf, spread


def test_two_page_spread_with_dark_center_gutter(tmp_path):
    spread_pdf, spread_img = _make_spread_pdf(tmp_path, LEFT_MELODY, RIGHT_MELODY, dark_gutter=True)
    gutter = cvcamera.detect_spread_gutter(spread_img)
    assert gutter is not None
    assert gutter[2] is True  # dark gutter detected

    doc = Document(spread_pdf)
    assert doc.analyze(0).kind == "raster"
    res = get_backend("classical").recognize(doc, RecognitionOptions())
    assert len(res.score.pages) == 1
    assert len(res.pages[0].system_boxes) == 2
    assert events(res.score) == spec(f"{LEFT_MELODY} | {RIGHT_MELODY}")


def test_two_page_spread_flat_without_shadow(tmp_path):
    spread_pdf, spread_img = _make_spread_pdf(tmp_path, LEFT_MELODY, RIGHT_MELODY, dark_gutter=False)
    gutter = cvcamera.detect_spread_gutter(spread_img)
    assert gutter is not None
    assert gutter[2] is False  # flat whitespace gutter

    doc = Document(spread_pdf)
    res = get_backend("classical").recognize(doc, RecognitionOptions())
    assert len(res.score.pages) == 1
    assert len(res.pages[0].system_boxes) == 2
    assert events(res.score) == spec(f"{LEFT_MELODY} | {RIGHT_MELODY}")


def test_single_landscape_page_is_not_falsely_split(tmp_path):
    vec_pdf = tmp_path / "landscape_vec.pdf"
    scan_pdf = tmp_path / "landscape_scan.pdf"
    render_pdf(vec_pdf, [[SystemSpec([StaffSpec(parse_measures(WIDE_MELODY))])]], sp=5.5, size=(842.0, 595.0))
    rasterize_pdf(vec_pdf, scan_pdf, dpi=200)

    gray = _render_to_gray(scan_pdf, dpi=200.0)
    assert gray.shape[1] > 1.15 * gray.shape[0]
    assert cvcamera.detect_spread_gutter(gray) is None
    assert len(cvcamera.split_two_page_spread(gray)) == 1

    res = get_backend("classical").recognize(Document(scan_pdf), RecognitionOptions())
    assert len(res.pages[0].system_boxes) == 1
    assert events(res.score) == spec(WIDE_MELODY)


def test_multiple_scanned_pdfs_combined_in_order_cli_and_backend(tmp_path):
    vec1 = tmp_path / "vec1.pdf"
    vec2 = tmp_path / "vec2.pdf"
    scan1 = tmp_path / "page1.pdf"
    scan2 = tmp_path / "page2.pdf"
    render_pdf(vec1, [[SystemSpec([StaffSpec(parse_measures(LEFT_MELODY))])]], sp=5.5)
    render_pdf(vec2, [[SystemSpec([StaffSpec(parse_measures(RIGHT_MELODY))])]], sp=5.5)
    rasterize_pdf(vec1, scan1, dpi=200)
    rasterize_pdf(vec2, scan2, dpi=200)

    doc = Document([scan1, scan2])
    assert len(doc) == 2
    res = get_backend("classical").recognize(doc, RecognitionOptions())
    assert len(res.score.pages) == 2
    assert events(res.score) == spec(f"{LEFT_MELODY} | {RIGHT_MELODY}")

    out_abc = tmp_path / "combined.abc"
    rc = cli.main([str(scan1), str(scan2), "-f", "abc", "-o", str(out_abc)])
    assert rc == 0
    parsed = [(p, d) for p, d, _tie in parse_abc(out_abc.read_text(encoding="utf-8"))]
    assert parsed == spec(f"{LEFT_MELODY} | {RIGHT_MELODY}")
