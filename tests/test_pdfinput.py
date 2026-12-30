"""Tests for lazy pypdfium2 loading and in-memory image Document constructors."""
from __future__ import annotations

import builtins
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.pdfinput import Document


def test_import_and_image_doc_without_pypdfium2(monkeypatch, tmp_path: Path):
    """Importing pdfinput and opening/decoding images must not require pypdfium2."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pypdfium2" or name.startswith("pypdfium2."):
            raise ImportError("blocked pypdfium2 for mobile-env test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "pypdfium2", raising=False)
    monkeypatch.delitem(sys.modules, "pypdfium2.raw", raising=False)
    monkeypatch.delitem(sys.modules, "music_reader.pdfinput", raising=False)

    mod = importlib.import_module("music_reader.pdfinput")

    img = np.full((120, 200), 255, dtype=np.uint8)
    png_path = tmp_path / "blank.png"
    cv2.imwrite(str(png_path), img)

    # File image, in-memory numpy array, and encoded PNG bytes all work without pypdfium2
    d_file = mod.Document(png_path)
    assert len(d_file) == 1
    assert d_file.analyze(0).kind == "image"
    arr, _ = d_file.render(0, 200)
    assert arr.shape == (120, 200)

    d_mem = mod.Document.from_images([np.full((80, 100, 3), 255, dtype=np.uint8), img], name="scan.png")
    assert len(d_mem) == 2
    assert d_mem.analyze(1).number == 2
    assert d_mem.render(0, 200)[0].shape == (80, 100)

    d_bytes = mod.Document.from_bytes(png_path.read_bytes(), name="share.png")
    assert len(d_bytes) == 1
    assert d_bytes.render(0, 200)[0].shape == (120, 200)

    # Opening a PDF without pypdfium2 raises a helpful ImportError
    fake_pdf = tmp_path / "score.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    with pytest.raises(ImportError, match="pypdfium2 is required"):
        mod.Document(fake_pdf)


def test_from_bytes_end_to_end_recognition(tmp_path: Path):
    """End-to-end OMR works on Document.from_bytes() (Android Share / PdfRenderer flow)."""
    from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf

    pdf = tmp_path / "hymn.pdf"
    render_pdf(pdf, [[SystemSpec([StaffSpec(parse_measures("G4q A4q B4q C5q"))])]])
    gray, _ = Document(pdf).render(0, 240)
    ok, enc = cv2.imencode(".png", gray)
    assert ok

    doc = Document.from_bytes(enc.tobytes(), name="screenshot.png")
    res = get_backend("classical").recognize(doc, RecognitionOptions(lyrics_mode="off"))
    pitches = [e.pitch.name for e in res.score.melody.events() if e.kind == "note"]
    assert pitches == ["G4", "A4", "B4", "C5"]
