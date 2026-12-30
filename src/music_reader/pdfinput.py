"""PDF (and plain image) input: classify pages and render them to grayscale arrays.

Uses pypdfium2 (BSD-3/Apache-2.0 bindings to PDFium) **lazily** when reading PDF files,
so image-only environments (e.g. Android Chaquopy using ``PdfRenderer`` or Pyodide using
``pdf.js``) can import and run the entire OMR pipeline without ``pypdfium2`` installed.

A page is classified as:

* ``vector``: notation is drawn with path/text objects (engraved by Sibelius, MuseScore, ...);
* ``raster``: a scan, i.e. one large image covers the page;
* ``image``: the input was an image file or in-memory image, not a PDF.
"""
from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MUSIC_FONT_HINTS = (
    "bravura", "emmentaler", "opus", "maestro", "petrucci", "leland", "finale", "sonata",
    "musescore", "gonville", "lilyglyphs", "profondo", "sebastian", "november", "musejazz",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _load_pdfium() -> tuple[Any, Any]:
    """Lazily import ``pypdfium2`` and ``pypdfium2.raw`` only when opening a PDF."""
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_c
    except ImportError as exc:
        raise ImportError(
            "pypdfium2 is required to read PDF files; install pypdfium2 or pass rasterized "
            "pages via image paths, Document.from_images(), or Document.from_bytes()."
        ) from exc
    return pdfium, pdfium_c


def _to_grayscale(arr: np.ndarray) -> np.ndarray:
    """Normalize an image array (gray, BGR/RGB, or BGRA/RGBA) to contiguous uint8 grayscale."""
    img = np.asarray(arr)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 1:
            img = img[:, :, 0]
        else:
            raise ValueError(f"unsupported channel count: {img.shape}")
    elif img.ndim != 2:
        raise ValueError(f"expected 2D or 3D image array, got shape {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


@dataclass
class PageAnalysis:
    number: int  # 1-based
    kind: str
    width_pt: float
    height_pt: float
    n_images: int = 0
    n_paths: int = 0
    n_text: int = 0
    image_coverage: float = 0.0
    fonts: list[str] = field(default_factory=list)
    music_fonts: list[str] = field(default_factory=list)


class Document:
    """Uniform page source over one or more PDF files, image files, or in-memory images."""

    def __init__(self, path: str | Path | Sequence[str | Path]):
        if isinstance(path, (str, Path)):
            paths = [Path(path)]
        else:
            paths = [Path(p) for p in path]
        if not paths:
            raise ValueError("Document requires at least one input path")
        self.paths = paths
        self.path = paths[0]
        self._pdf = None
        self._image: np.ndarray | None = None
        self._images: list[np.ndarray] | None = None
        self._subdocs: list[Document] = []
        self._page_map: list[tuple[Document, int]] = []
        if len(paths) == 1:
            p = paths[0]
            if p.suffix.lower() in IMAGE_SUFFIXES:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"cannot read image {p}")
                self._image = img
                self._page_map = [(self, 0)]
            else:
                pdfium, _ = _load_pdfium()
                self._pdf = pdfium.PdfDocument(str(p))
                self._page_map = [(self, i) for i in range(len(self._pdf))]
        else:
            for p in paths:
                sub = Document(p)
                self._subdocs.append(sub)
                for i in range(len(sub)):
                    self._page_map.append((sub, i))

    @classmethod
    def from_images(
        cls,
        images: np.ndarray | Sequence[np.ndarray],
        name: str = "image.png",
    ) -> "Document":
        """Create a ``Document`` directly from one or more in-memory numpy image arrays."""
        seq = [images] if isinstance(images, np.ndarray) else list(images)
        if not seq:
            raise ValueError("from_images requires at least one image")
        grays = [_to_grayscale(im) for im in seq]
        doc = cls.__new__(cls)
        doc.path = Path(name)
        doc.paths = [doc.path]
        doc._pdf = None
        doc._image = grays[0] if len(grays) == 1 else None
        doc._images = grays if len(grays) > 1 else None
        doc._subdocs = []
        doc._page_map = [(doc, i) for i in range(len(grays))]
        return doc

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview],
        name: str = "image.png",
    ) -> "Document":
        """Create a ``Document`` from encoded image bytes (PNG/JPEG/WEBP/BMP/TIFF)."""
        chunks = [data] if isinstance(data, (bytes, bytearray, memoryview)) else list(data)
        if not chunks:
            raise ValueError("from_bytes requires at least one image buffer")
        imgs: list[np.ndarray] = []
        for idx, buf in enumerate(chunks):
            arr = np.frombuffer(buf, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"cannot decode image bytes at index {idx}")
            imgs.append(img)
        return cls.from_images(imgs, name=name)

    def __len__(self) -> int:
        return len(self._page_map)

    def page_source(self, index: int) -> tuple[Path, int]:
        """Return ``(source_path, local_0_based_page_index)`` for global page ``index``."""
        sub, local_idx = self._page_map[index]
        return sub.path, local_idx

    def analyze(self, index: int) -> PageAnalysis:
        if self._images is not None:
            h, w = self._images[index].shape
            return PageAnalysis(index + 1, "image", w, h)
        if len(self.paths) == 1:
            if self._image is not None:
                h, w = self._image.shape
                return PageAnalysis(1, "image", w, h)
            return _analyze_pdf_page(self._pdf[index], index + 1)
        sub, local_idx = self._page_map[index]
        a = sub.analyze(local_idx)
        a.number = index + 1
        return a

    def render(self, index: int, dpi: float) -> tuple[np.ndarray, float]:
        """Return (grayscale uint8 image, effective dpi)."""
        if self._images is not None:
            return self._images[index], dpi
        if len(self.paths) == 1:
            if self._image is not None:
                return self._image, dpi
            page = self._pdf[index]
            bitmap = page.render(scale=dpi / 72.0, grayscale=True)
            arr = bitmap.to_numpy()
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            return np.ascontiguousarray(arr), dpi
        sub, local_idx = self._page_map[index]
        return sub.render(local_idx, dpi)


def _analyze_pdf_page(page, number: int) -> PageAnalysis:
    _, pdfium_c = _load_pdfium()
    w, h = page.get_size()
    a = PageAnalysis(number, "vector", w, h)
    fonts: set[str] = set()
    covered = 0.0
    for obj in page.get_objects():
        t = obj.type
        if t == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            a.n_images += 1
            l, b, r, tp = obj.get_bounds()
            covered = max(covered, max(0.0, (r - l) * (tp - b)) / (w * h))
        elif t == pdfium_c.FPDF_PAGEOBJ_PATH:
            a.n_paths += 1
        elif t == pdfium_c.FPDF_PAGEOBJ_TEXT:
            a.n_text += 1
            name = _font_name(obj, pdfium_c)
            if name:
                fonts.add(name)
    a.image_coverage = covered
    a.fonts = sorted(fonts)
    a.music_fonts = [f for f in a.fonts if any(k in f.lower() for k in MUSIC_FONT_HINTS)]
    if covered >= 0.6 and a.n_paths < 50:
        a.kind = "raster"
    return a


def _font_name(text_obj, pdfium_c=None) -> str:
    try:
        if pdfium_c is None:
            _, pdfium_c = _load_pdfium()
        font = pdfium_c.FPDFTextObj_GetFont(text_obj.raw)
        n = pdfium_c.FPDFFont_GetBaseFontName(font, None, 0)
        if n <= 1:
            return ""
        buf = ctypes.create_string_buffer(n)
        pdfium_c.FPDFFont_GetBaseFontName(font, buf, n)
        return buf.value.decode("latin-1")
    except Exception:  # font introspection is best effort
        return ""
