"""Camera-to-notes OMR tests: wide tilt, perspective/keystone dewarp, uneven lighting/shadows, and curved staves."""
from __future__ import annotations

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest

from music_reader import cli
from music_reader.backends import RecognitionOptions, get_backend
from music_reader.cv import camera as cvcamera
from music_reader.pdfinput import Document

from tests.helpers import events, spec
from tests.synth import StaffSpec, SystemSpec, parse_measures, rasterize_pdf, render_pdf

pytestmark = pytest.mark.integration

MELODY = "E4q G4q B4q D5q | C5h A4q rq | E4q F4e G4e A4h"


def _render_melody_pdf(path, sp: float = 6.0) -> None:
    render_pdf(path, [[SystemSpec([StaffSpec(parse_measures(MELODY))])]], sp=sp)


def _render_to_gray(pdf_path, dpi: float = 220.0) -> np.ndarray:
    pdf = pdfium.PdfDocument(str(pdf_path))
    arr = np.ascontiguousarray(pdf[0].render(scale=dpi / 72.0, grayscale=True).to_numpy())
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr


@pytest.mark.parametrize("rotate_deg", [8.0, -10.0])
def test_wide_tilt_photo_png_auto_and_explicit(tmp_path, rotate_deg):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotate_deg, 1.0)
    tilted = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    img_path = tmp_path / f"tilted_{rotate_deg}.png"
    cv2.imwrite(str(img_path), tilted)

    doc = Document(img_path)
    assert doc.analyze(0).kind == "image"

    # Auto-applied on image when skew exceeds normal +-3 deg range
    res_auto = get_backend("classical").recognize(doc, RecognitionOptions())
    assert res_auto.pages[0].skew_degrees == pytest.approx(-rotate_deg, abs=0.35)
    assert events(res_auto.score) == spec(MELODY)

    # Explicit camera=True
    res_cam = get_backend("classical").recognize(doc, RecognitionOptions(camera=True))
    assert res_cam.pages[0].skew_degrees == pytest.approx(-rotate_deg, abs=0.35)
    assert events(res_cam.score) == spec(MELODY)


def test_wide_tilt_rasterized_pdf_with_camera_option(tmp_path):
    src = tmp_path / "src.pdf"
    dst = tmp_path / "tilted_scan.pdf"
    _render_melody_pdf(src)
    rasterize_pdf(src, dst, dpi=220, rotate_deg=9.0, noise=4.0, seed=42)

    doc = Document(dst)
    assert doc.analyze(0).kind == "raster"
    res = get_backend("classical").recognize(doc, RecognitionOptions(camera=True))
    assert res.pages[0].skew_degrees == pytest.approx(-9.0, abs=0.35)
    assert events(res.score) == spec(MELODY)


def test_perspective_page_quad_on_dark_background(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape

    # Place page on a larger dark desk canvas with a strong keystone warp
    pad_w, pad_h = int(w * 1.25), int(h * 1.25)
    src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_pts = np.array(
        [
            [0.14 * pad_w, 0.10 * pad_h],
            [0.86 * pad_w, 0.14 * pad_h],
            [0.93 * pad_w, 0.88 * pad_h],
            [0.06 * pad_w, 0.84 * pad_h],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(gray, mat, (pad_w, pad_h), flags=cv2.INTER_LINEAR, borderValue=45)

    img_path = tmp_path / "desk_quad.png"
    cv2.imwrite(str(img_path), warped)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions(camera=True))
    assert events(res.score) == spec(MELODY)


def test_perspective_keystone_without_page_border(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape

    # Vertical keystone on white paper (narrower top, wider bottom, no dark border)
    src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_pts = np.array(
        [
            [0.07 * w, 0.03 * h],
            [0.93 * w, 0.03 * h],
            [0.98 * w, 0.97 * h],
            [0.02 * w, 0.97 * h],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)

    img_path = tmp_path / "keystone_white.png"
    cv2.imwrite(str(img_path), warped)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions(camera=True))
    assert events(res.score) == spec(MELODY)


def test_uneven_shadow_and_gradient_lighting(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0).astype(np.float32)
    h, w = gray.shape

    # Strong diagonal illumination gradient + dark shadow band + sensor noise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.95 - 0.55 * (xx / w) - 0.25 * (yy / h)
    # Add a soft shadow blob on the right half
    shadow = 1.0 - 0.35 * np.exp(-(((xx - 0.72 * w) / (0.22 * w)) ** 2 + ((yy - 0.45 * h) / (0.3 * h)) ** 2))
    rng = np.random.default_rng(7)
    noisy = np.clip(gray * illum * shadow + rng.normal(0, 4.0, gray.shape), 0, 255).astype(np.uint8)

    img_path = tmp_path / "shadow.png"
    cv2.imwrite(str(img_path), noisy)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions(camera=True))
    assert events(res.score) == spec(MELODY)


def test_curved_page_bow_straightening(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape

    # Parabolic vertical bow (simulating book-spine curvature): up to 16 px dip in the middle
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    bow = 16.0 * (1.0 - x_norm**2)
    map_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w)).copy()
    map_y = (np.arange(h, dtype=np.float32)[:, None] - bow[None, :]).astype(np.float32)
    curved = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)

    img_path = tmp_path / "curved.png"
    cv2.imwrite(str(img_path), curved)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions(camera=True))
    assert events(res.score) == spec(MELODY)


def test_cli_camera_flag(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 8.0, 1.0)
    tilted = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    img_path = tmp_path / "cli_cam.png"
    out_abc = tmp_path / "out.abc"
    cv2.imwrite(str(img_path), tilted)

    rc = cli.main([str(img_path), "--camera", "-o", str(out_abc)])
    assert rc == 0
    assert out_abc.exists()
    abc_text = out_abc.read_text(encoding="utf-8")
    assert "K:C" in abc_text or "K:Am" in abc_text
    assert "E2 G2 B2 d2" in abc_text


def test_combined_tilt_and_shadow_photo(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    h, w = gray.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 7.5, 1.0)
    tilted = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.95 - 0.45 * (xx / w) - 0.20 * (yy / h)
    rng = np.random.default_rng(11)
    photo = np.clip(tilted * illum + rng.normal(0, 4.0, tilted.shape), 0, 255).astype(np.uint8)

    img_path = tmp_path / "combined.png"
    cv2.imwrite(str(img_path), photo)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions(camera=True))
    assert res.pages[0].skew_degrees == pytest.approx(-7.5, abs=0.4)
    assert events(res.score) == spec(MELODY)


def test_clean_png_unaffected_by_camera_auto_fallback(tmp_path):
    src = tmp_path / "src.pdf"
    _render_melody_pdf(src)
    gray = _render_to_gray(src, dpi=220.0)
    img_path = tmp_path / "clean.png"
    cv2.imwrite(str(img_path), gray)

    res = get_backend("classical").recognize(Document(img_path), RecognitionOptions())
    assert res.pages[0].skew_degrees == pytest.approx(0.0, abs=0.2)
    assert events(res.score) == spec(MELODY)
