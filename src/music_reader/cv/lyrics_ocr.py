"""Automatic lyrics extraction from embedded PDF text and raster/scanned score images.

Two-tier extraction pipeline:
1. **Tier 1 (Embedded PDF text)**: Uses PyMuPDF (``pymupdf`` / ``fitz``) when available to
   extract selectable non-music-font text spans in each staff's lyric band at ~1 ms/page.
2. **Tier 2 (Raster / Scan OCR)**: Pluggable OCR engine abstraction (RapidOCR ONNX,
   Tesseract via ``pytesseract`` or CLI, optional Windows WinRT OCR) with graceful fallback
   when no OCR engine is installed. Crops only the horizontal lyric band below each staff,
   masks staff-attached ink (downward/upward stems, beams, slurs, barlines), skips empty
   bands, maps bounding boxes back to page coordinates, splits hyphenated syllables, and
   groups tokens into verse lines for note alignment.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence

import cv2
import numpy as np

from ..backends.smufl import lookup_glyph
from ..chords import is_chord_symbol, normalize_chord_text, parse_chord_symbol
from ..lyrics import LyricToken, align_tokens_to_notes, group_spans_to_lyric_lines
from .staff import Staff

try:
    import pymupdf as _fitz
except ImportError:  # pragma: no cover - optional dependency
    try:
        import fitz as _fitz  # type: ignore
    except ImportError:
        _fitz = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants & non-lyric filtering
# ---------------------------------------------------------------------------
MUSIC_FONT_SUBSTRINGS: tuple[str, ...] = (
    "bravura", "emmentaler", "feta", "parmesan", "opus", "maestro", "petrucci",
    "leland", "finale", "sonata", "musescore", "mscore", "gonville", "lilyglyphs",
    "profondo", "sebastian", "november", "musejazz", "greciliae", "greextra",
    "gregorio", "caeli", "sibelius", "engraver", "beethoven", "helsinki",
    "inkpen", "reprise", "scorlatti", "chords", "jazzperc", "jazzcord",
)

# Standalone musical markings / dynamics / tempo / navigation words to exclude
NON_LYRIC_EXACT: frozenset[str] = frozenset({
    "pp", "ppp", "pppp", "mp", "mf", "ff", "fff", "ffff",
    "sf", "sfz", "sffz", "fz", "fp", "rf", "rfz", "sforzando",
    "cresc", "cresc.", "decresc", "decresc.", "dim", "dim.", "dimin.",
    "rit", "rit.", "ritard", "ritard.", "rall", "rall.", "accel", "accel.",
    "fine", "coda", "segno", "d.c.", "d.s.", "tacet", "unis.", "unison",
    "sim.", "simile", "sub.", "subito", "espr.", "espress.", "espressivo",
    "legato", "staccato", "marcato", "dolce", "cantabile", "vivace",
    "allegro", "andante", "adagio", "largo", "moderato", "presto",
    "lento", "grave", "maestoso", "poco", "molto",
    "intr.", "grad.", "comm.", "offert.", "ij.", "a tempo", "v.", "r.",
})

# Whole-line metadata / copyright / navigation patterns
_CREDIT_SUBSTRINGS: tuple[str, ...] = (
    "©", "copyright", "typeset", "lilypond", "mutopia", "www.",
    "http://", "https://", "music:", "words:", "text:", "melody:",
    "harmonized", "public domain", "cc0", "creative commons",
)

_NAV_LINE_RE = re.compile(
    r"^\s*(d\.?\s*c\.?|d\.?\s*s\.?|fine|al\s+fine|al\s+coda|coda|a\s+tempo|rit\.?|rall\.?|cresc\.?|dim\.?)"
    r"(\s+(al\s+fine|al\s+coda|fine|e\s+poi|senza\s+rep\.?))?\s*$",
    re.IGNORECASE,
)

_VERSE_NUM_RE = re.compile(r"^\(?(\d{1,2})[.)]?$")
_DIGITS_ONLY_RE = re.compile(r"^[\d\s.,:/()\-–—]+$")
_CJK_OR_NOISE_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef\u2500-\u259f]+")
_RUBRIC_PREFIX_RE = re.compile(r"^(?:>?\s*V\.|R\.|℣\.?|℟\.?)\s*", re.UNICODE)


def is_music_font(font_name: str) -> bool:
    """Return True if ``font_name`` appears to be a music-notation font."""
    if not font_name:
        return False
    fl = font_name.lower()
    return any(sub in fl for sub in MUSIC_FONT_SUBSTRINGS)


def is_valid_lyric_char(ch: str) -> bool:
    """Return True if ``ch`` is a printable non-PUA, non-CJK character suitable for lyrics."""
    if not ch or ch.isspace():
        return False
    cp = ord(ch)
    if cp < 0x20 or cp == 0x7F or cp == 0xFFFD:
        return False
    if 0xE000 <= cp <= 0xF8FF:  # SMuFL / Private Use Area
        return False
    if ch in ("¬", "¶", "§", "©", "®", "™", "¦", "¤", "•", "◦", "▪", "▫"):
        return False
    if _CJK_OR_NOISE_RE.match(ch):
        return False
    return True


def clean_lyric_text(text: str) -> str:
    """Strip OCR/encoding artifacts from a candidate lyric token."""
    s = _CJK_OR_NOISE_RE.sub("", text)
    s = s.replace("—", "-").replace("–", "-")
    s = "".join(ch for ch in s if ch.isspace() or is_valid_lyric_char(ch))
    s = s.strip()
    # Strip stray leading/trailing non-lyric symbols while preserving standard punctuation
    s = s.strip("|/\\[]{}<>~`^*+=_\"«»")
    return s.strip()


def is_non_lyric_token(text: str) -> bool:
    """Return True if ``text`` is a dynamic, number, rubric, or OCR noise rather than a lyric syllable."""
    t = text.strip()
    if not t:
        return True
    if t in ("-", "–"):
        return False  # standalone syllable-connecting hyphen (merged with preceding syllable)
    if _VERSE_NUM_RE.match(t) or _DIGITS_ONLY_RE.match(t):
        return True
    tl = t.lower().strip("()[]")
    if tl in NON_LYRIC_EXACT:
        return True
    if not any(ch.isalpha() for ch in t):
        return True
    return False


def is_non_lyric_line(
    tokens: Sequence[LyricToken],
    *,
    is_bottom_footnote_zone: bool = False,
) -> bool:
    """Return True if a grouped horizontal line of tokens looks like metadata, nav mark, or a footnote."""
    if not tokens:
        return True
    full = " ".join(t.text for t in tokens).strip()
    fl = full.lower()
    if any(sub in fl for sub in _CREDIT_SUBSTRINGS):
        return True
    if _NAV_LINE_RE.match(full):
        return True
    # Parenthesized multi-language translation / footnote lines (e.g. Taize translations)
    if full.startswith("(") and ("/" in full or len(tokens) >= 6):
        return True
    if full.count("/") >= 2:
        return True
    # Single-token dynamic/tempo or isolated single non-vowel OCR artifact
    if len(tokens) == 1:
        t0 = tokens[0].text.strip(".,;:!?()-")
        if len(t0) <= 1 and t0.lower() not in ("a", "i", "o", "u", "e", "y"):
            return True
    if is_bottom_footnote_zone:
        # Prose footnote paragraph below the bottom staff of the last system
        has_hyphen = any("-" in t.text for t in tokens)
        if not has_hyphen and len(tokens) >= 8:
            return True
        if full.startswith("(") or full.endswith(")"):
            return True
    return False


# ---------------------------------------------------------------------------
# OCR engine abstraction & auto-detection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OCRBox:
    """A single recognized text region in crop pixel coordinates."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 1.0


class OCREngine(Protocol):
    name: str

    def recognize(self, image: np.ndarray) -> list[OCRBox]: ...


class RapidOCREngine:
    """Lightweight ONNX OCR via ``rapidocr_onnxruntime`` or ``rapidocr``."""

    name = "rapidocr"

    def __init__(self) -> None:
        self._ocr = None

    @staticmethod
    def is_available() -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except ImportError:
            pass
        try:
            import rapidocr  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure(self):
        if self._ocr is not None:
            return self._ocr
        cls = None
        try:
            from rapidocr_onnxruntime import RapidOCR as cls  # type: ignore[no-redef]
        except ImportError:
            from rapidocr import RapidOCR as cls  # type: ignore[no-redef]
        try:
            self._ocr = cls(use_cls=False)
        except TypeError:
            self._ocr = cls()
        return self._ocr

    def recognize(self, image: np.ndarray) -> list[OCRBox]:
        ocr = self._ensure()
        res = ocr(image)
        # rapidocr_onnxruntime returns (result_list, elapse); rapidocr v2+ returns RapidOCROutput
        boxes: list[OCRBox] = []
        if res is None:
            return boxes
        if isinstance(res, tuple):
            items = res[0]
            if not items:
                return boxes
            for entry in items:
                if len(entry) < 3:
                    continue
                quad, txt, conf = entry[0], entry[1], entry[2]
                if not txt:
                    continue
                xs = [float(pt[0]) for pt in quad]
                ys = [float(pt[1]) for pt in quad]
                boxes.append(OCRBox(
                    text=str(txt),
                    x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys),
                    confidence=float(conf) if conf is not None else 1.0,
                ))
        elif hasattr(res, "boxes") and hasattr(res, "txts"):
            # rapidocr v2+ object interface
            r_boxes = res.boxes if res.boxes is not None else []
            r_txts = res.txts if res.txts is not None else []
            r_scores = getattr(res, "scores", None) or [1.0] * len(r_txts)
            for quad, txt, conf in zip(r_boxes, r_txts, r_scores):
                if not txt:
                    continue
                xs = [float(pt[0]) for pt in quad]
                ys = [float(pt[1]) for pt in quad]
                boxes.append(OCRBox(
                    text=str(txt),
                    x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys),
                    confidence=float(conf),
                ))
        return boxes


class TesseractOCREngine:
    """OCR via ``pytesseract`` or the ``tesseract`` CLI executable."""

    name = "tesseract"

    def __init__(self, lang: str = "eng") -> None:
        self.lang = lang

    @staticmethod
    def is_available() -> bool:
        return shutil.which("tesseract") is not None

    def recognize(self, image: np.ndarray) -> list[OCRBox]:
        if not self.is_available():
            return []
        try:
            import pytesseract
            data = pytesseract.image_to_data(
                image,
                lang=self.lang,
                config="--psm 6",
                output_type=pytesseract.Output.DICT,
            )
            boxes: list[OCRBox] = []
            n = len(data.get("text", ()))
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    conf = -1.0
                if conf < 0:
                    continue
                x, y, w, h = (
                    float(data["left"][i]),
                    float(data["top"][i]),
                    float(data["width"][i]),
                    float(data["height"][i]),
                )
                boxes.append(OCRBox(txt, x, y, x + w, y + h, confidence=conf / 100.0))
            return boxes
        except ImportError:
            return self._recognize_cli(image)

    def _recognize_cli(self, image: np.ndarray) -> list[OCRBox]:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            cv2.imwrite(str(tmp_path), image)
            proc = subprocess.run(
                ["tesseract", str(tmp_path), "stdout", "--psm", "6", "tsv"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0:
                return []
            boxes: list[OCRBox] = []
            for line in proc.stdout.splitlines()[1:]:
                cols = line.split("\t")
                if len(cols) < 12:
                    continue
                txt = cols[11].strip()
                if not txt:
                    continue
                try:
                    conf = float(cols[10])
                    x, y, w, h = float(cols[6]), float(cols[7]), float(cols[8]), float(cols[9])
                except ValueError:
                    continue
                if conf < 0:
                    continue
                boxes.append(OCRBox(txt, x, y, x + w, y + h, confidence=conf / 100.0))
            return boxes
        except Exception:
            return []
        finally:
            tmp_path.unlink(missing_ok=True)


class WinRTOCREngine:
    """Optional Windows WinRT OCR engine (when ``winrt`` or ``winsdk`` is installed)."""

    name = "winrt"

    @staticmethod
    def is_available() -> bool:
        for mod in ("winrt.windows.media.ocr", "winsdk.windows.media.ocr"):
            try:
                __import__(mod)
                return True
            except ImportError:
                continue
        return False

    def recognize(self, image: np.ndarray) -> list[OCRBox]:  # pragma: no cover - optional Windows SDK
        if not self.is_available():
            return []
        import asyncio
        try:
            from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
            from winrt.windows.media.ocr import OcrEngine as _WinOcr
            from winrt.windows.storage.streams import DataWriter
        except ImportError:
            from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
            from winsdk.windows.media.ocr import OcrEngine as _WinOcr
            from winsdk.windows.storage.streams import DataWriter

        async def _run() -> list[OCRBox]:
            eng = _WinOcr.try_create_from_user_profile_languages()
            if eng is None:
                return []
            rgba = cv2.cvtColor(image, cv2.COLOR_GRAY2RGBA if image.ndim == 2 else cv2.COLOR_BGR2RGBA)
            h, w = rgba.shape[:2]
            writer = DataWriter()
            writer.write_bytes(rgba.tobytes())
            buf = writer.detach_buffer()
            bmp = SoftwareBitmap.create_copy_from_buffer(buf, BitmapPixelFormat.RGBA8, w, h)
            res = await eng.recognize_async(bmp)
            out: list[OCRBox] = []
            for line in res.lines:
                for word in line.words:
                    r = word.bounding_rect
                    out.append(OCRBox(word.text, r.x, r.y, r.x + r.width, r.y + r.height, 0.9))
            return out

        try:
            return asyncio.run(_run())
        except Exception:
            return []


_CACHED_ENGINE: Optional[OCREngine] = None
_ENGINE_PROBED: bool = False
_CUSTOM_ENGINE: Optional[OCREngine] = None


def set_custom_ocr_engine(engine: Optional[OCREngine]) -> Optional[OCREngine]:
    """Set or clear a custom ``OCREngine`` override (used e.g. by mobile ML Kit callbacks)."""
    global _CUSTOM_ENGINE
    prev = _CUSTOM_ENGINE
    _CUSTOM_ENGINE = engine
    return prev


def get_ocr_engine(preferred: Optional[str] = None) -> Optional[OCREngine]:
    """Return a cached available OCR engine, or ``None`` if no engine is installed."""
    global _CACHED_ENGINE, _ENGINE_PROBED
    if preferred is None and _CUSTOM_ENGINE is not None:
        return _CUSTOM_ENGINE
    if preferred is not None:
        key = preferred.lower()
        if key == "rapidocr" and RapidOCREngine.is_available():
            return RapidOCREngine()
        if key == "tesseract" and TesseractOCREngine.is_available():
            return TesseractOCREngine()
        if key == "winrt" and WinRTOCREngine.is_available():
            return WinRTOCREngine()
        return None
    if _ENGINE_PROBED:
        return _CACHED_ENGINE
    _ENGINE_PROBED = True
    if RapidOCREngine.is_available():
        _CACHED_ENGINE = RapidOCREngine()
    elif TesseractOCREngine.is_available():
        _CACHED_ENGINE = TesseractOCREngine()
    elif WinRTOCREngine.is_available():
        _CACHED_ENGINE = WinRTOCREngine()
    else:
        _CACHED_ENGINE = None
    return _CACHED_ENGINE


# ---------------------------------------------------------------------------
# OCR box splitting & token line grouping
# ---------------------------------------------------------------------------
def split_ocr_box_to_tokens(box: OCRBox, min_conf: float = 0.55) -> list[LyricToken]:
    """Split a possibly multi-word / hyphenated ``OCRBox`` into positioned ``LyricToken``s.

    Handles:
    - Multi-word boxes like ``"Sfin-te far' de"``
    - Spaced hyphens like ``"Dum - ne - ze-u-le,"``
    - Tight hyphenated syllables like ``"Bo-go-ro"`` -> ``["Bo-", "go-", "ro"]``
    - Melisma underscores like ``"tse___Die"`` -> ``["tse", "Die"]``
    """
    raw_stripped = box.text.strip()
    _SINGLE_VOWEL_CHARS = frozenset("aeiouyäöåAEIOUYÄÖÅ0°◦")
    eff_min_conf = min(min_conf, 0.25) if (len(raw_stripped) <= 2 and any(ch in _SINGLE_VOWEL_CHARS for ch in raw_stripped)) else min_conf
    if box.confidence < eff_min_conf:
        return []
    raw = box.text.replace("—", "-").replace("–", "-").replace("−", "-")
    # CJK OCR models (RapidOCR default) frequently read a standalone lyric hyphen "-" as "一" (U+4E00).
    if raw.strip() == "\u4e00":
        raw = "-"
    # Reject boxes heavily polluted with CJK characters (e.g. Cyrillic misread by CJK model)
    cjk_chars = sum(len(m.group(0)) for m in _CJK_OR_NOISE_RE.finditer(raw))
    if cjk_chars > 0 and cjk_chars >= max(1, len(raw.strip()) // 3):
        return []

    total_len = len(raw)
    if total_len == 0:
        return []
    box_w = max(1.0, box.x1 - box.x0)

    # Replace underscores (melisma extenders) with spaces while keeping string length identical
    norm = re.sub(r"_+", lambda m: " " * len(m.group(0)), raw)

    # Find non-whitespace chunks with exact character spans
    pieces: list[tuple[str, int, int]] = []
    for m in re.finditer(r"\S+", norm):
        chunk = m.group(0)
        cs, ce = m.start(), m.end()
        if chunk == "-":
            pieces.append(("-", cs, ce))
            continue
        # Split internal hyphens while preserving trailing "-" on non-final syllables
        sub_start = 0
        for hm in re.finditer(r"-+", chunk):
            part = chunk[sub_start : hm.start()]
            if part:
                pieces.append((part + "-", cs + sub_start, cs + hm.end()))
            elif hm.start() == 0:
                pieces.append(("-", cs, cs + hm.end()))
            sub_start = hm.end()
        tail = chunk[sub_start:]
        if tail:
            pieces.append((tail, cs + sub_start, ce))

    # Convert to LyricTokens with proportionally interpolated horizontal bounds
    out: list[LyricToken] = []
    _SINGLE_VOWELS = frozenset("aeiouyäöåAEIOUYÄÖÅ")
    for txt, cs, ce in pieces:
        cleaned = clean_lyric_text(txt)
        if not cleaned:
            continue
        # OCR engines (both RapidOCR and ML Kit) commonly read a standalone serif lowercase "o"
        # syllable (e.g. Finnish "o - dot - taa") as digit "0" or degree symbol "°".
        if cleaned in ("0", "0-", "0,", "0.", "0;", "0:", "°", "°-", "◦", "◦-"):
            cleaned = "o" + cleaned[1:]
        # Short low-confidence garbage filter (e.g. stray stem read as "TL", "KT", "C", "L1")
        alpha_only = "".join(ch for ch in cleaned if ch.isalpha())
        if cleaned != "-":
            if not alpha_only:
                continue
            if len(alpha_only) <= 2 and cleaned.isupper() and alpha_only not in _SINGLE_VOWELS and box.confidence < 0.85:
                continue
            if len(alpha_only) == 1 and alpha_only not in _SINGLE_VOWELS and box.confidence < 0.75:
                continue
            if any(ch.isdigit() for ch in cleaned) and len(alpha_only) <= 2:
                continue
        if is_non_lyric_token(cleaned):
            continue
        sx0 = box.x0 + (cs / total_len) * box_w
        sx1 = box.x0 + (ce / total_len) * box_w
        if cleaned == "-":
            if out and not out[-1].text.endswith("-"):
                prev = out[-1]
                out[-1] = LyricToken(prev.text + "-", prev.x0, prev.y0, prev.x1, prev.y1)
            elif not out:
                # Preserve standalone hyphen boxes so group_tokens_to_lyric_lines merges them onto
                # the preceding syllable across separate OCR boxes (e.g. "o" + "-" -> "o-").
                out.append(LyricToken("-", sx0, box.y0, max(sx0 + 1.0, sx1), box.y1))
            continue
        out.append(LyricToken(cleaned, sx0, box.y0, max(sx0 + 1.0, sx1), box.y1))
    return out


def _is_chord_line(tokens: Sequence[LyricToken]) -> bool:
    """Return True if a grouped horizontal line consists predominantly of chord symbols."""
    if not tokens:
        return False
    chords = [t for t in tokens if is_chord_symbol(t.text)]
    if not chords:
        return False
    if len(tokens) == 1:
        return len(chords[0].text) >= 2
    return len(chords) >= max(2, int(0.65 * len(tokens) + 0.99))


def _filter_chord_lines_near_next_staff(
    lines: list[list[LyricToken]],
    staff: Staff,
    next_staff: Optional[Staff],
) -> list[list[LyricToken]]:
    """Drop chord lines sitting right above ``next_staff`` so they never leak into ``staff`` lyrics."""
    if next_staff is None or not lines:
        return lines
    sp = staff.spacing
    kept: list[list[LyricToken]] = []
    for line in lines:
        line_cy = sum(t.cy for t in line) / len(line)
        near_next = (next_staff.top - line_cy) <= 4.8 * sp and (next_staff.top - line_cy) < (line_cy - staff.bottom)
        if near_next and _is_chord_line(line):
            continue
        kept.append(line)
    return kept


def group_tokens_to_lyric_lines(
    tokens: Sequence[LyricToken],
    sp: float,
    *,
    is_bottom_footnote_zone: bool = False,
) -> list[list[LyricToken]]:
    """Cluster positioned ``LyricToken``s into horizontal verse lines, merge hyphens, and filter noise."""
    if not tokens:
        return []
    heights = [max(1.0, t.y1 - t.y0) for t in tokens]
    med_h = float(np.median(heights)) if heights else sp
    line_tol = max(0.65 * sp, 0.55 * med_h)

    ordered = sorted(tokens, key=lambda t: t.cy)
    clusters: list[list[LyricToken]] = [[ordered[0]]]
    for tok in ordered[1:]:
        ref_cy = sum(x.cy for x in clusters[-1]) / len(clusters[-1])
        if abs(tok.cy - ref_cy) <= line_tol:
            clusters[-1].append(tok)
        else:
            clusters.append([tok])

    out_lines: list[list[LyricToken]] = []
    for cl in clusters:
        cl.sort(key=lambda t: t.x0)
        # Merge standalone hyphens across adjacent tokens
        merged: list[LyricToken] = []
        for tok in cl:
            t = tok.text.strip()
            if not t:
                continue
            if t in ("-", "–"):
                if merged and not merged[-1].text.endswith("-") and not merged[-1].text[-1] in ",.!?;:":
                    p = merged[-1]
                    merged[-1] = LyricToken(p.text + "-", p.x0, p.y0, p.x1, p.y1)
                continue
            if t.startswith("-") and len(t) > 1 and merged:
                p = merged[-1]
                if not p.text.endswith("-") and not p.text[-1] in ",.!?;:":
                    merged[-1] = LyricToken(p.text + "-", p.x0, p.y0, p.x1, p.y1)
                t = t.lstrip("-")
            # Strip liturgical rubric prefix like "V. " from chant verse start
            t2 = _RUBRIC_PREFIX_RE.sub("", t).strip()
            if t2:
                t = t2
            if is_non_lyric_token(t):
                continue
            # Mid-sentence standalone "O" / "O-" is an OCR capitalization of lowercase serif "o"
            # (e.g. "Kris-tus, o - dot-taa"); keep uppercase at line start or after sentence end.
            if t in ("O", "O-") and merged and merged[-1].text[-1] not in ".?!":
                t = "o" + t[1:]
            merged.append(LyricToken(t, tok.x0, tok.y0, tok.x1, tok.y1))

        # Strip leading standalone verse numbers if any survived
        while merged and _VERSE_NUM_RE.match(merged[0].text):
            merged.pop(0)

        if merged and not is_non_lyric_line(merged, is_bottom_footnote_zone=is_bottom_footnote_zone):
            out_lines.append(merged)

    # Fold a vertically centered single-stanza continuation (e.g. after a repeat barline where
    # verses 1 & 2 share one centered line like "Oi, mil-loin") into verse 1 when it does not
    # horizontally overlap verse 1, preventing a phantom 3rd lyric row.
    if len(out_lines) >= 3:
        collapsed: list[list[LyricToken]] = [out_lines[0]]
        for idx in range(1, len(out_lines)):
            cand = out_lines[idx]
            prev = collapsed[0]
            has_next = idx + 1 < len(out_lines)
            disjoint = cand[0].x0 > prev[-1].x1 + 0.5 * sp or cand[-1].x1 < prev[0].x0 - 0.5 * sp
            if has_next and disjoint:
                prev_cy = sum(t.cy for t in prev) / len(prev)
                cand_cy = sum(t.cy for t in cand) / len(cand)
                next_cy = sum(t.cy for t in out_lines[idx + 1]) / len(out_lines[idx + 1])
                if prev_cy < cand_cy < next_cy and (cand_cy - prev_cy) <= 1.6 * med_h:
                    collapsed[0] = sorted(prev + cand, key=lambda t: t.x0)
                    continue
            collapsed.append(cand)
        out_lines = collapsed
    return out_lines


# ---------------------------------------------------------------------------
# Tier 1: Embedded PDF text extraction
# ---------------------------------------------------------------------------
@dataclass
class _PdfCharSpan:
    char: str
    x0: float
    y0: float
    x1: float
    y1: float
    font: str
    size: float
    glyph: Optional[object] = None

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def _rotate_point(x: float, y: float, cx: float, cy: float, angle_deg: float) -> tuple[float, float]:
    """Rotate ``(x, y)`` by ``angle_deg`` counter-clockwise (matching ``cv2.getRotationMatrix2D``)."""
    rad = math.radians(-angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def extract_pdf_lyric_lines(
    pdf_path: Path,
    page_index: int,
    staves: Sequence[Staff],
    scale: float,
    *,
    skew_degrees: float = 0.0,
    page_shape: Optional[tuple[int, int]] = None,
    x_offset: int = 0,
) -> dict[int, list[list[LyricToken]]]:
    """Extract embedded PDF text lyrics in the lyric band below each staff.

    Coordinates are returned in page pixel space matching ``staves``.
    Returns ``{}`` when PyMuPDF is not installed, the file is not a PDF, or no selectable
    lyric text exists on the page.
    """
    if _fitz is None or not staves or pdf_path.suffix.lower() != ".pdf":
        return {}

    try:
        fitz_doc = _fitz.open(str(pdf_path))
    except Exception:
        return {}

    try:
        if not (0 <= page_index < len(fitz_doc)):
            return {}
        page = fitz_doc[page_index]
        raw = page.get_text("rawdict")
    finally:
        fitz_doc.close()

    rot = abs(skew_degrees) >= 0.15 and page_shape is not None
    rcx = (page_shape[1] / 2.0) if page_shape is not None else 0.0
    rcy = (page_shape[0] / 2.0) if page_shape is not None else 0.0

    sp_med = float(np.median([s.spacing for s in staves]))
    min_px_size = max(4.0, 0.45 * sp_med)
    max_px_size = 5.5 * sp_med  # allows drop-cap chant initials on staff 0

    spans: list[_PdfCharSpan] = []
    for blk in raw.get("blocks", ()):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", ()):
            for spn in line.get("spans", ()):
                font = spn.get("font", "")
                if is_music_font(font):
                    continue
                size_px = float(spn.get("size", 0.0)) * scale
                if size_px < min_px_size or size_px > max_px_size:
                    continue
                for ch in spn.get("chars", ()):
                    c = ch.get("c", "")
                    if not is_valid_lyric_char(c):
                        continue
                    if lookup_glyph(c, font) is not None:
                        continue
                    bx0, by0, bx1, by1 = ch["bbox"]
                    x0, y0, x1, y1 = (
                        float(bx0) * scale,
                        float(by0) * scale,
                        float(bx1) * scale,
                        float(by1) * scale,
                    )
                    if rot:
                        cx_r, cy_r = _rotate_point((x0 + x1) / 2.0, (y0 + y1) / 2.0, rcx, rcy, skew_degrees)
                        hw, hh = (x1 - x0) / 2.0, (y1 - y0) / 2.0
                        x0, y0, x1, y1 = cx_r - hw, cy_r - hh, cx_r + hw, cy_r + hh
                    x0 -= x_offset
                    x1 -= x_offset
                    spans.append(_PdfCharSpan(c, x0, y0, x1, y1, font, size_px, glyph=None))

    if not spans:
        return {}

    staves_sorted = sorted(staves, key=lambda s: s.top)
    last_sys = max((s.system for s in staves_sorted), default=0)
    out: dict[int, list[list[LyricToken]]] = {}

    for idx, s in enumerate(staves_sorted):
        sp = s.spacing
        next_top = staves_sorted[idx + 1].top if idx + 1 < len(staves_sorted) else None
        y_min = s.bottom + 0.55 * sp
        y_max = s.bottom + 8.5 * sp
        if next_top is not None:
            y_max = min(y_max, next_top - 0.6 * sp)
        if y_max <= y_min:
            continue
        x_min = s.x0 - 1.5 * sp
        x_max = s.x1 + 2.0 * sp

        cand = [
            spn for spn in spans
            if y_min <= spn.cy <= y_max
            and x_min <= spn.cx <= x_max
            and spn.size <= 3.6 * sp
        ]
        if not cand:
            continue

        # Cluster character spans into horizontal verse lines by vertical center
        cand.sort(key=lambda spn: spn.cy)
        med_sz = float(np.median([spn.size for spn in cand]))
        line_tol = max(0.55 * sp, 0.5 * med_sz)
        lines_raw: list[list[_PdfCharSpan]] = [[cand[0]]]
        for spn in cand[1:]:
            ref_cy = sum(x.cy for x in lines_raw[-1]) / len(lines_raw[-1])
            if abs(spn.cy - ref_cy) <= line_tol:
                lines_raw[-1].append(spn)
            else:
                lines_raw.append([spn])

        cleaned_lines: list[list[LyricToken]] = []
        is_bottom_zone = (
            s.system == last_sys
            and idx == len(staves_sorted) - 1
            and s.index > 0
        )
        for line_spans in lines_raw:
            line_spans.sort(key=lambda spn: spn.x0)
            # Group characters into word/syllable tokens using tight font-relative space detection
            raw_tokens: list[LyricToken] = []
            cur_chars: list[str] = [line_spans[0].char]
            cur_x0, cur_y0, cur_x1, cur_y1 = line_spans[0].bbox
            prev = line_spans[0]
            for spn in line_spans[1:]:
                gap = spn.x0 - prev.x1
                # Inter-character kerning inside a word is <= ~0.15*size; spaces are >= ~0.18*size
                char_tol = max(0.17 * min(prev.size, spn.size), 0.12 * sp)
                if gap <= char_tol:
                    cur_chars.append(spn.char)
                    cur_x0 = min(cur_x0, spn.x0)
                    cur_y0 = min(cur_y0, spn.y0)
                    cur_x1 = max(cur_x1, spn.x1)
                    cur_y1 = max(cur_y1, spn.y1)
                else:
                    raw_tokens.append(LyricToken("".join(cur_chars), cur_x0, cur_y0, cur_x1, cur_y1))
                    cur_chars = [spn.char]
                    cur_x0, cur_y0, cur_x1, cur_y1 = spn.bbox
                prev = spn
            raw_tokens.append(LyricToken("".join(cur_chars), cur_x0, cur_y0, cur_x1, cur_y1))

            kept: list[LyricToken] = []
            for tok in raw_tokens:
                t = clean_lyric_text(tok.text)
                if not t:
                    continue
                sub_box = OCRBox(t, tok.x0, tok.y0, tok.x1, tok.y1, confidence=1.0)
                kept.extend(split_ocr_box_to_tokens(sub_box, min_conf=0.0))
            if not kept:
                continue

            # Prepend a single-letter Gregorian drop-cap initial sitting to the left of the first syllable
            if idx == 0 and not cleaned_lines:
                first = kept[0]
                drop_caps = [
                    spn for spn in spans
                    if len(spn.char) == 1
                    and spn.char.isupper()
                    and spn.size >= 1.8 * med_sz
                    and spn.x1 <= first.x0 + 0.5 * sp
                    and first.x0 - spn.x1 <= 2.2 * sp
                    and s.top - 1.5 * sp <= spn.cy <= first.y1 + 0.5 * sp
                ]
                if drop_caps:
                    dc = min(drop_caps, key=lambda d: abs(first.x0 - d.x1))
                    kept[0] = LyricToken(
                        dc.char + first.text.lower() if first.text.isupper() else dc.char + first.text,
                        dc.x0, first.y0, first.x1, first.y1,
                    )

            grouped = group_tokens_to_lyric_lines(kept, sp, is_bottom_footnote_zone=is_bottom_zone)
            cleaned_lines.extend(grouped)
        if cleaned_lines:
            next_st = staves_sorted[idx + 1] if idx + 1 < len(staves_sorted) else None
            cleaned_lines = _filter_chord_lines_near_next_staff(cleaned_lines, s, next_st)
        if cleaned_lines:
            out[s.uid] = cleaned_lines
    return out


# ---------------------------------------------------------------------------
# Tier 2: Raster / Scan lyric band cropping, masking, and OCR
# ---------------------------------------------------------------------------
def lyric_band_bounds(
    staff: Staff,
    img_h: int,
    img_w: int,
    next_staff_top: Optional[float] = None,
) -> Optional[tuple[int, int, int, int]]:
    """Compute the pixel bounding box ``(x0, y0, x1, y1)`` of the lyric band below ``staff``."""
    sp = staff.spacing
    y0 = max(0, int(round(staff.bottom + 0.9 * sp)))
    y1 = min(img_h, int(round(staff.bottom + 8.5 * sp)))
    if next_staff_top is not None:
        y1 = min(y1, int(round(next_staff_top - 0.8 * sp)))
    x0 = max(0, int(round(staff.x0)))
    x1 = min(img_w, int(round(staff.x1 + 2.0 * sp)))
    if y1 - y0 < max(6, int(round(0.9 * sp))) or x1 - x0 < max(16, int(round(2.0 * sp))):
        return None
    return (x0, y0, x1, y1)


def crop_and_clean_lyric_band(
    gray: np.ndarray,
    bw: np.ndarray,
    staff: Staff,
    next_staff: Optional[Staff] = None,
) -> Optional[tuple[np.ndarray, tuple[int, int, int, int], float, int]]:
    """Crop the lyric band below ``staff``, masking staff-attached ink and skipping empty bands.

    Returns ``(prepared_crop, (crop_x0, crop_y0, crop_x1, crop_y1), scale, pad)`` or ``None``
    when the band contains no significant lyric ink.
    """
    h, w = gray.shape[:2]
    sp = staff.spacing
    next_top = next_staff.top if next_staff is not None else None
    bounds = lyric_band_bounds(staff, h, w, next_staff_top=next_top)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds

    # Inspect a slightly taller window touching both the upper and lower staves so connected
    # components attached to either staff (downward/upward stems, beams, slurs, ledger notes)
    # can be masked out cleanly without erasing detached text characters.
    ext_y0 = max(0, int(round(staff.bottom - 0.5 * sp)))
    ext_y1 = min(h, int(round(next_top + 0.5 * sp))) if next_top is not None else y1
    if ext_y1 <= y0 or ext_y0 >= y1:
        return None

    region_bw = (bw[ext_y0:ext_y1, x0:x1] > 0).astype(np.uint8)
    if not region_bw.any():
        return None

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(region_bw, connectivity=8)
    erase_labels: set[int] = set()

    # Labels touching the upper staff bottom zone
    top_cut = min(region_bw.shape[0] - 1, max(0, int(round(staff.bottom + 0.35 * sp)) - ext_y0))
    top_touch = np.unique(labels[: top_cut + 1, :])
    erase_labels.update(int(lb) for lb in top_touch if lb > 0)

    # Labels touching the next staff top zone
    if next_top is not None:
        bot_start = max(0, int(round(next_top - 0.35 * sp)) - ext_y0)
        if bot_start < region_bw.shape[0]:
            bot_touch = np.unique(labels[bot_start:, :])
            erase_labels.update(int(lb) for lb in bot_touch if lb > 0)

    # Also mask thin tall barlines or huge staff-spanning symbols, plus tiny speckles
    band_h = y1 - y0
    for lb in range(1, n_cc):
        cw = int(stats[lb, cv2.CC_STAT_WIDTH])
        ch = int(stats[lb, cv2.CC_STAT_HEIGHT])
        area = int(stats[lb, cv2.CC_STAT_AREA])
        # Tall thin vertical stroke (grand-staff barline or long stem)
        if ch >= max(int(2.2 * sp), int(0.65 * band_h)) and cw <= max(3, int(0.45 * sp)):
            erase_labels.add(lb)
        # Wide flat slur/beam fragment near very top or bottom of band
        elif cw >= 2.2 * sp and ch <= 0.35 * sp and area < int(cw * ch * 0.9):
            cy_rel = int(stats[lb, cv2.CC_STAT_TOP]) + ch / 2.0 + ext_y0
            if cy_rel < staff.bottom + 1.4 * sp or (next_top is not None and cy_rel > next_top - 1.3 * sp):
                erase_labels.add(lb)

    # Build clean band binary mask
    rel_y0 = y0 - ext_y0
    rel_y1 = y1 - ext_y0
    band_labels = labels[rel_y0:rel_y1, :]
    clean_bw = band_labels > 0
    if erase_labels:
        clean_bw &= ~np.isin(band_labels, list(erase_labels))

    # Fast ink gate: skip OCR completely if band has negligible detached text ink
    fg_pixels = int(clean_bw.sum())
    cols_with_ink = int(clean_bw.any(axis=0).sum())
    if fg_pixels < max(24, int(0.65 * sp * sp)) or cols_with_ink < max(10, int(1.4 * sp)):
        return None

    # Tight crop around remaining lyric ink with a small margin
    ys = np.nonzero(clean_bw.any(axis=1))[0]
    xs = np.nonzero(clean_bw.any(axis=0))[0]
    if len(ys) == 0 or len(xs) == 0:
        return None
    m_y = max(3, int(round(0.35 * sp)))
    m_x = max(4, int(round(0.5 * sp)))
    ty0 = max(0, int(ys[0]) - m_y)
    ty1 = min(band_h, int(ys[-1]) + 1 + m_y)
    tx0 = max(0, int(xs[0]) - m_x)
    tx1 = min(x1 - x0, int(xs[-1]) + 1 + m_x)

    crop_x0, crop_y0 = x0 + tx0, y0 + ty0
    crop_x1, crop_y1 = x0 + tx1, y0 + ty1
    crop_gray = gray[crop_y0:crop_y1, crop_x0:crop_x1].copy()

    # Paint masked-out staff-attached pixels white in the grayscale crop (dilated 1px to avoid dark halos)
    erased_mask = (band_labels[ty0:ty1, tx0:tx1] > 0) & (~clean_bw[ty0:ty1, tx0:tx1])
    if erased_mask.any():
        k = np.ones((3, 3), dtype=np.uint8)
        erased_dil = cv2.dilate(erased_mask.astype(np.uint8), k, iterations=1) > 0
        crop_gray[erased_dil] = 255

    # Choose optimal OCR scale: upscale small text (sp < 13), gently cap huge crops for speed
    scale = 1.0
    if sp < 13.0:
        scale = min(2.2, 16.0 / max(sp, 4.0))
    crop_w = crop_x1 - crop_x0
    if crop_w * scale > 1280.0 and sp * (1280.0 / crop_w) >= 10.5:
        scale = 1280.0 / crop_w

    if abs(scale - 1.0) > 0.05:
        crop_gray = cv2.resize(
            crop_gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )

    pad = 16
    crop_padded = cv2.copyMakeBorder(crop_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return crop_padded, (crop_x0, crop_y0, crop_x1, crop_y1), scale, pad


def _recover_isolated_o_tokens(
    lines: list[list[LyricToken]],
    bw: np.ndarray,
    sp: float,
) -> list[list[LyricToken]]:
    """Recover a solitary lowercase ``o`` syllable dropped by OCR in wide whitespace.

    Mobile OCR models (e.g. Google ML Kit) frequently drop a solitary 1-character serif
    ``o`` sitting between two spaced tokens (such as Virsikirja 11 ``Kris-tus,  o  -  dot-taa``).
    We inspect wide gaps on each lyric row for an isolated, symmetric single-hole oval glyph
    aligned to the lyric baseline — the exact topology of lowercase ``o``.
    """
    if not lines or bw is None or bw.size == 0:
        return lines
    h_img, w_img = bw.shape[:2]
    out: list[list[LyricToken]] = []
    for line in lines:
        if len(line) < 2:
            out.append(list(line))
            continue
        fixed: list[LyricToken] = [line[0]]
        for idx in range(len(line) - 1):
            a = fixed[-1]
            b = line[idx + 1]
            gx0 = max(0, int(round(a.x1 + 0.35 * sp)))
            gx1 = min(w_img, int(round(b.x0 - 0.35 * sp)))
            if gx1 - gx0 >= int(round(1.8 * sp)):
                row_y0 = max(0, int(round(min(a.y0, b.y0) - 0.1 * sp)))
                row_y1 = min(h_img, int(round(max(a.y1, b.y1) + 0.1 * sp)))
                row_h = row_y1 - row_y0
                if row_h >= 6:
                    gap = (bw[row_y0:row_y1, gx0:gx1] > 0).astype(np.uint8)
                    gap_w = gx1 - gx0
                    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
                    letter_cands: list[tuple[int, int, int, int, int]] = []
                    has_other_letter = False
                    for cid in range(1, n_cc):
                        cx = int(stats[cid, cv2.CC_STAT_LEFT])
                        cy = int(stats[cid, cv2.CC_STAT_TOP])
                        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                        area = int(stats[cid, cv2.CC_STAT_AREA])
                        if area <= 3 or cx == 0 or cx + cw >= gap_w:
                            continue
                        # Ignore tiny hyphens/punctuation (handled by _recover_printed_hyphens)
                        if ch <= max(4, int(round(0.32 * row_h))):
                            continue
                        if not (0.36 * row_h <= ch <= 0.88 * row_h and 0.50 * sp <= ch <= 1.75 * sp):
                            has_other_letter = True
                            break
                        aspect = cw / max(1.0, float(ch))
                        if not (0.62 <= aspect <= 1.32):
                            has_other_letter = True
                            break
                        # Check exact lowercase 'o' topology: 1 centered interior white hole + balanced symmetry
                        comp_mask = (lab[cy : cy + ch, cx : cx + cw] == cid).astype(np.uint8)
                        padded = cv2.copyMakeBorder(comp_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                        inv = (padded == 0).astype(np.uint8)
                        n_h, hlab, hstats, hcent = cv2.connectedComponentsWithStats(inv, connectivity=4)
                        bg_label = int(hlab[0, 0])
                        holes = [
                            hid for hid in range(1, n_h)
                            if hid != bg_label and int(hstats[hid, cv2.CC_STAT_AREA]) >= max(3, int(0.06 * cw * ch))
                        ]
                        if len(holes) != 1:
                            has_other_letter = True
                            break
                        hid = holes[0]
                        h_area = int(hstats[hid, cv2.CC_STAT_AREA])
                        h_cx = float(hcent[hid][0]) - 1.0
                        h_cy = float(hcent[hid][1]) - 1.0
                        if not (
                            0.10 <= h_area / max(1, cw * ch) <= 0.58
                            and 0.30 * cw <= h_cx <= 0.70 * cw
                            and 0.28 * ch <= h_cy <= 0.72 * ch
                        ):
                            has_other_letter = True
                            break
                        top_ink = int(comp_mask[: ch // 2, :].sum())
                        bot_ink = int(comp_mask[ch - ch // 2 :, :].sum())
                        left_ink = int(comp_mask[:, : cw // 2].sum())
                        right_ink = int(comp_mask[:, cw - cw // 2 :].sum())
                        if not (
                            0.70 <= top_ink / max(1, bot_ink) <= 1.42
                            and 0.70 <= left_ink / max(1, right_ink) <= 1.42
                        ):
                            has_other_letter = True
                            break
                        letter_cands.append((gx0 + cx, row_y0 + cy, gx0 + cx + cw, row_y0 + cy + ch, area))
                    if len(letter_cands) == 1 and not has_other_letter:
                        ox0, oy0, ox1, oy1, _ = letter_cands[0]
                        fixed.append(LyricToken("o", float(ox0), float(oy0), float(ox1), float(oy1)))
            fixed.append(b)
        out.append(fixed)
    return out


def _recover_printed_hyphens(
    lines: list[list[LyricToken]],
    bw: np.ndarray,
    sp: float,
) -> list[list[LyricToken]]:
    """Recover isolated printed syllable hyphens ``-`` that OCR engines drop in wide gaps.

    Hymnals (such as the Finnish Virsikirja) frequently print a centered ``-`` under the
    second note of a slur (e.g. ``o  -  dot - taa``, ``kau  -  nis``) or between widely
    spaced syllables. Because OCR models ignore solitary tiny horizontal dashes floating
    in whitespace, we inspect the binarized lyric row between consecutive tokens.
    """
    if not lines or bw is None or bw.size == 0:
        return lines
    h_img, w_img = bw.shape[:2]
    out: list[list[LyricToken]] = []
    for line in lines:
        if len(line) < 2:
            out.append(list(line))
            continue
        fixed = list(line)
        for idx in range(len(fixed) - 1):
            a = fixed[idx]
            b = fixed[idx + 1]
            if not a.text or not b.text:
                continue
            if a.text.endswith("-") or a.text[-1] in ".,!?;:…)\"'":
                continue
            # Continuation syllables of hyphenated words start with a lowercase letter
            b_alpha = next((ch for ch in b.text if ch.isalpha()), "")
            if not b_alpha or not b_alpha.islower():
                continue

            gx0 = max(0, int(round(a.x1 + 0.15 * sp)))
            gx1 = min(w_img, int(round(b.x0 - 0.15 * sp)))
            if gx1 - gx0 < max(3, int(round(0.28 * sp))) or gx1 - gx0 > int(round(14.0 * sp)):
                continue

            row_y0 = max(0, int(round(min(a.y0, b.y0))))
            row_y1 = min(h_img, int(round(max(a.y1, b.y1))))
            row_h = row_y1 - row_y0
            if row_h < 4:
                continue

            # Inspect the full unclipped vertical row in the horizontal gap [gx0, gx1] so a
            # clipped tall letter can never masquerade as a thin dash.
            full_gap = (bw[row_y0:row_y1, gx0:gx1] > 0).astype(np.uint8)
            if not full_gap.any():
                continue
            n_fg, _flab, fstats, _ = cv2.connectedComponentsWithStats(full_gap, connectivity=8)
            gap_w = gx1 - gx0
            found_dash = False
            has_non_dash = False
            for cid in range(1, n_fg):
                cx = int(fstats[cid, cv2.CC_STAT_LEFT])
                cy = int(fstats[cid, cv2.CC_STAT_TOP])
                cw = int(fstats[cid, cv2.CC_STAT_WIDTH])
                ch = int(fstats[cid, cv2.CC_STAT_HEIGHT])
                area = int(fstats[cid, cv2.CC_STAT_AREA])
                if area <= 2:
                    continue
                # Any component touching left/right border belongs to adjacent token glyphs
                if cx == 0 or cx + cw >= gap_w:
                    continue
                cy_mid = cy + 0.5 * ch
                is_dash = (
                    max(3, int(round(0.22 * sp))) <= cw <= max(10, int(round(1.35 * sp)))
                    and 1 <= ch <= min(max(4, int(round(0.32 * sp))), max(3, int(round(0.30 * row_h))))
                    and cw >= 1.8 * ch
                    and area / max(1, cw * ch) >= 0.50
                    and 0.25 * row_h <= cy_mid <= 0.78 * row_h
                )
                if is_dash:
                    found_dash = True
                elif ch >= max(5, int(round(0.40 * row_h))) or area >= max(12, int(round(0.25 * sp * sp))):
                    has_non_dash = True
                    break
            if found_dash and not has_non_dash:
                fixed[idx] = LyricToken(a.text + "-", a.x0, a.y0, a.x1, a.y1)
        out.append(fixed)
    return out


def extract_raster_lyric_lines(
    gray: np.ndarray,
    bw: np.ndarray,
    staves: Sequence[Staff],
    *,
    ocr_engine: Optional[OCREngine] = None,
    skip_uids: Optional[set[int]] = None,
    min_conf: float = 0.55,
) -> dict[int, list[list[LyricToken]]]:
    """Run raster OCR on the lyric band below each staff and return verse lines per ``staff.uid``.

    Gracefully returns ``{}`` when no OCR engine is installed.
    """
    if not staves:
        return {}
    engine = ocr_engine if ocr_engine is not None else get_ocr_engine()
    if engine is None:
        return {}

    staves_sorted = sorted(staves, key=lambda s: s.top)
    last_sys = max((s.system for s in staves_sorted), default=0)
    skip = skip_uids or set()
    out: dict[int, list[list[LyricToken]]] = {}

    for idx, s in enumerate(staves_sorted):
        if s.uid in skip:
            continue
        next_s = staves_sorted[idx + 1] if idx + 1 < len(staves_sorted) else None
        prepared = crop_and_clean_lyric_band(gray, bw, s, next_staff=next_s)
        if prepared is None:
            continue
        crop_img, (crop_x0, crop_y0, _crop_x1, _crop_y1), scale, pad = prepared
        raw_boxes = engine.recognize(crop_img)
        if not raw_boxes:
            continue

        # Map crop boxes back to page pixel coordinates and split into syllable tokens
        page_tokens: list[LyricToken] = []
        for b in raw_boxes:
            px0 = crop_x0 + (b.x0 - pad) / scale
            py0 = crop_y0 + (b.y0 - pad) / scale
            px1 = crop_x0 + (b.x1 - pad) / scale
            py1 = crop_y0 + (b.y1 - pad) / scale
            page_box = OCRBox(b.text, px0, py0, px1, py1, b.confidence)
            page_tokens.extend(split_ocr_box_to_tokens(page_box, min_conf=min_conf))

        is_bottom_zone = (
            s.system == last_sys
            and idx == len(staves_sorted) - 1
            and s.index > 0
        )
        lines = group_tokens_to_lyric_lines(
            page_tokens,
            s.spacing,
            is_bottom_footnote_zone=is_bottom_zone,
        )
        lines = _recover_isolated_o_tokens(lines, bw, s.spacing)
        lines = _recover_printed_hyphens(lines, bw, s.spacing)
        lines = _filter_chord_lines_near_next_staff(lines, s, next_s)
        if lines:
            out[s.uid] = lines
    return out


# ---------------------------------------------------------------------------
# Alignment of lyric lines onto StaffResult items
# ---------------------------------------------------------------------------
def attach_lyric_lines_to_staff_result(
    res,
    lyric_lines: Sequence[Sequence[LyricToken]],
    *,
    add_marks: bool = True,
) -> bool:
    """Align extracted ``lyric_lines`` onto ``res.items`` (note events) in-place.

    Returns True if at least one lyric line was attached.
    """
    if not lyric_lines:
        return False
    note_items = [it for it in res.items if it.kind == "note"]
    if not note_items:
        return False
    # Do not overwrite already-attached lyrics
    if any(it.lyrics for it in note_items):
        return False

    sp = res.staff.spacing
    note_xs = [it.x for it in note_items]
    max_dist = 4.5 * sp

    # Build slur spans (start note -> end note x) and melisma/tie continuation mask so:
    # 1) A syllable centered below a slur snaps to the slur_start note, never slur_stop.
    # 2) Unaligned slur/tie continuations emit "_" (melisma extender) after a word-final
    #    syllable, or "*" after a hyphenated syllable ("o-" + "*" -> MusicXML draws "-").
    slur_spans: dict[int, float] = {}
    continuation_mask = [False] * len(note_items)
    open_slur: Optional[int] = None
    for idx, it in enumerate(note_items):
        if open_slur is not None:
            continuation_mask[idx] = True
            if it.slur_stop:
                slur_spans[open_slur] = it.x
                open_slur = None
        if idx > 0 and note_items[idx - 1].tie_start:
            continuation_mask[idx] = True
            if idx - 1 not in slur_spans:
                slur_spans[idx - 1] = it.x
        if it.slur_start:
            open_slur = idx
            if idx + 1 < len(note_items):
                slur_spans[idx] = note_items[idx + 1].x

    attached = False
    for line_tokens in lyric_lines:
        if not line_tokens:
            continue
        aligned = align_tokens_to_notes(
            note_xs,
            line_tokens,
            max_dist=max_dist,
            slur_spans=slur_spans,
            continuation_mask=continuation_mask,
            continuation_penalty=3.0 * sp,
        )
        if not any(aligned):
            continue
        attached = True
        last_syl = ""
        for idx, (it, syl) in enumerate(zip(note_items, aligned)):
            if syl:
                it.lyrics.append(syl)
                last_syl = syl
            elif continuation_mask[idx] and last_syl:
                # Hyphenated mid-word syllable ("o-", "kau-") -> "*" so MusicXML/ABC draws
                # the hyphen across the slurred note; non-hyphenated syllable -> "_" extender.
                if last_syl.endswith("-"):
                    it.lyrics.append("*")
                else:
                    it.lyrics.append("_")
            else:
                it.lyrics.append("*")
        if add_marks:
            for tok in line_tokens:
                res.marks.append({
                    "kind": "lyric",
                    "bbox": (int(round(tok.x0)), int(round(tok.y0)), int(round(tok.x1)), int(round(tok.y1))),
                    "label": tok.text,
                    "conf": 1.0,
                })
    return attached


# ---------------------------------------------------------------------------
# Chord symbol extraction above each staff (Finnish & English notation)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChordToken:
    """A positioned chord symbol extracted above a staff."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def _check_adjacent_music_sharp(bw: np.ndarray, tok: ChordToken, sp: float) -> str:
    """Detect a printed musical sharp (♯) right after a chord token when OCR drops it (e.g. 'D/F' + '♯')."""
    if not tok.text or tok.text[-1] not in "CDEFGABH":
        return tok.text
    h_img, w_img = bw.shape[:2]
    rx0 = max(0, int(round(tok.x1 - 0.1 * sp)))
    rx1 = min(w_img, int(round(tok.x1 + 1.35 * sp)))
    ry0 = max(0, int(round(tok.y0 - 0.65 * sp)))
    ry1 = min(h_img, int(round(tok.y1 + 0.55 * sp)))
    if rx1 - rx0 < 3 or ry1 - ry0 < 4:
        return tok.text
    patch = (bw[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)
    n_lab, _lab, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
    for cid in range(1, n_lab):
        cx, cy, cw, ch, area = (int(v) for v in stats[cid])
        if 0.35 * sp <= cw <= 1.25 * sp and 0.9 * sp <= ch <= 2.8 * sp:
            fill = area / max(1, cw * ch)
            if 0.18 <= fill <= 0.65:
                sub = patch[cy : cy + ch, cx : cx + cw] > 0
                mid_r = sub[ch // 2, :]
                mid_c = sub[:, cw // 2]
                r_trans = int(np.sum(np.diff(mid_r.astype(np.int8)) == 1)) + int(mid_r[0])
                c_trans = int(np.sum(np.diff(mid_c.astype(np.int8)) == 1)) + int(mid_c[0])
                if r_trans >= 2 and c_trans >= 2:
                    return tok.text + "#"
    return tok.text


def _parse_chord_boxes_to_tokens(
    raw_boxes: Sequence[OCRBox],
    sp: float,
    bw: Optional[np.ndarray] = None,
    min_conf: float = 0.50,
) -> list[ChordToken]:
    """Split, merge, and validate chord symbol boxes into positioned :class:`ChordToken`s."""
    pieces: list[tuple[str, float, float, float, float]] = []
    for b in raw_boxes:
        if b.confidence < min_conf:
            continue
        raw = b.text.replace("♯", "#").replace("♭", "b").replace("−", "-")
        raw = re.sub(r"\s*/\s*", "/", raw)
        total_len = len(raw)
        if total_len == 0:
            continue
        box_w = max(1.0, b.x1 - b.x0)
        for m in re.finditer(r"\S+", raw):
            part = m.group(0).strip(".,;:()")
            if not part:
                continue
            sx0 = b.x0 + (m.start() / total_len) * box_w
            sx1 = b.x0 + (m.end() / total_len) * box_w
            pieces.append((part, sx0, b.y0, max(sx0 + 1.0, sx1), b.y1))

    if not pieces:
        return []
    pieces.sort(key=lambda p: p[1])

    merged: list[tuple[str, float, float, float, float]] = []
    for part, x0, y0, x1, y1 in pieces:
        if merged:
            pt, px0, py0, px1, py1 = merged[-1]
            if (x0 - px1) <= 0.65 * sp and abs(0.5 * (y0 + y1) - 0.5 * (py0 + py1)) <= 0.8 * sp:
                comb = normalize_chord_text(pt + part)
                if comb and is_chord_symbol(comb) and (not is_chord_symbol(part) or pt.endswith("/")):
                    merged[-1] = (comb, px0, min(py0, y0), x1, max(py1, y1))
                    continue
        merged.append((part, x0, y0, x1, y1))

    out: list[ChordToken] = []
    for part, x0, y0, x1, y1 in merged:
        norm = normalize_chord_text(part)
        parsed = parse_chord_symbol(norm)
        if parsed is None:
            continue
        tok = ChordToken(parsed.display, x0, y0, x1, y1)
        if bw is not None:
            fixed = _check_adjacent_music_sharp(bw, tok, sp)
            if fixed != tok.text:
                p2 = parse_chord_symbol(fixed)
                if p2 is not None:
                    tok = ChordToken(p2.display, x0, y0, x1 + 0.8 * sp, y1)
        out.append(tok)
    return out


def extract_raster_chord_tokens(
    gray: np.ndarray,
    bw: np.ndarray,
    staves: Sequence[Staff],
    *,
    ocr_engine: Optional[OCREngine] = None,
    min_conf: float = 0.50,
) -> dict[int, list[ChordToken]]:
    """Run raster OCR on the chord band directly above each top-of-system staff."""
    if not staves:
        return {}
    engine = ocr_engine if ocr_engine is not None else get_ocr_engine()
    if engine is None:
        return {}

    staves_sorted = sorted(staves, key=lambda s: s.top)
    h_img, w_img = gray.shape[:2]
    out: dict[int, list[ChordToken]] = {}

    for idx, s in enumerate(staves_sorted):
        if s.index > 0:
            continue
        sp = s.spacing
        prev_s = staves_sorted[idx - 1] if idx > 0 else None
        y1 = max(0, int(round(s.top - 0.85 * sp)))
        y0 = max(0, int(round(s.top - 4.6 * sp)))
        if prev_s is not None:
            mid_gap = int(round(prev_s.bottom + 0.52 * (s.top - prev_s.bottom)))
            y0 = max(y0, mid_gap)
        if y1 - y0 < max(8, int(round(0.9 * sp))):
            continue
        x0 = max(0, int(round(s.x0 + 2.0 * sp)))
        x1 = min(w_img, int(round(s.x1 + 1.0 * sp)))
        if x1 - x0 < int(round(3.0 * sp)):
            continue

        band_bw = bw[y0:y1, x0:x1] > 0
        if int(band_bw.sum()) < max(15, int(0.35 * sp * sp)):
            continue

        crop_gray = gray[y0:y1, x0:x1].copy()
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(band_bw.astype(np.uint8), connectivity=8)
        bh = y1 - y0
        for cid in range(1, n_lab):
            cx, cy, cw, ch, _area = (int(v) for v in stats[cid])
            if cy + ch >= bh - 1 and cw <= max(3, int(round(0.38 * sp))) and ch >= int(round(0.3 * sp)):
                crop_gray[lab == cid] = 255

        scale = 1.0
        target_h = 44.0
        if bh < target_h:
            scale = min(3.0, target_h / max(1.0, float(bh)))
            crop_gray = cv2.resize(crop_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pad = 16
        crop_padded = cv2.copyMakeBorder(crop_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

        raw_boxes = engine.recognize(crop_padded)
        if not raw_boxes:
            continue
        page_boxes = [
            OCRBox(
                b.text,
                x0 + (b.x0 - pad) / scale,
                y0 + (b.y0 - pad) / scale,
                x0 + (b.x1 - pad) / scale,
                y0 + (b.y1 - pad) / scale,
                b.confidence,
            )
            for b in raw_boxes
        ]
        chords = _parse_chord_boxes_to_tokens(page_boxes, sp, bw=bw, min_conf=min_conf)
        if len(chords) == 1 and len(chords[0].text) == 1:
            continue
        if chords:
            out[s.uid] = chords
    return out


def extract_pdf_chord_tokens(
    pdf_path: Path,
    page_index: int,
    staves: Sequence[Staff],
    scale: float,
    *,
    skew_degrees: float = 0.0,
    page_shape: Optional[tuple[int, int]] = None,
    x_offset: int = 0,
) -> dict[int, list[ChordToken]]:
    """Extract embedded PDF chord symbols above each top-of-system staff via PyMuPDF."""
    if _fitz is None or not staves or pdf_path.suffix.lower() != ".pdf":
        return {}
    try:
        fitz_doc = _fitz.open(str(pdf_path))
    except Exception:
        return {}
    try:
        if not (0 <= page_index < len(fitz_doc)):
            return {}
        page = fitz_doc[page_index]
        rawdict = page.get_text("rawdict")
    finally:
        fitz_doc.close()

    rot = abs(skew_degrees) >= 0.15 and page_shape is not None
    rcx = (page_shape[1] / 2.0) if page_shape is not None else 0.0
    rcy = (page_shape[0] / 2.0) if page_shape is not None else 0.0

    spans: list[_PdfCharSpan] = []
    for blk in rawdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for sp_obj in ln.get("spans", []):
                font = sp_obj.get("font", "")
                if is_music_font(font):
                    continue
                size = float(sp_obj.get("size", 10.0)) * scale
                for ch_obj in sp_obj.get("chars", []):
                    c = ch_obj.get("c", "")
                    if not c or c.isspace() or ord(c) < 32 or (0xE000 <= ord(c) <= 0xF8FF):
                        continue
                    bx0, by0, bx1, by1 = ch_obj["bbox"]
                    x0, y0, x1, y1 = bx0 * scale, by0 * scale, bx1 * scale, by1 * scale
                    if rot:
                        cx_r, cy_r = _rotate_point((x0 + x1) / 2.0, (y0 + y1) / 2.0, rcx, rcy, skew_degrees)
                        hw, hh = (x1 - x0) / 2.0, (y1 - y0) / 2.0
                        x0, y0, x1, y1 = cx_r - hw, cy_r - hh, cx_r + hw, cy_r + hh
                    if x_offset:
                        x0 -= x_offset
                        x1 -= x_offset
                    spans.append(_PdfCharSpan(c, x0, y0, x1, y1, size, font))
    if not spans:
        return {}

    staves_sorted = sorted(staves, key=lambda s: s.top)
    out: dict[int, list[ChordToken]] = {}
    for idx, s in enumerate(staves_sorted):
        if s.index > 0:
            continue
        sp = s.spacing
        prev_s = staves_sorted[idx - 1] if idx > 0 else None
        y1 = s.top - 0.6 * sp
        y0 = s.top - 4.6 * sp
        if prev_s is not None:
            y0 = max(y0, prev_s.bottom + 0.52 * (s.top - prev_s.bottom))
        band = [
            spn for spn in spans
            if y0 <= spn.cy <= y1 and s.x0 + 1.5 * sp <= spn.cx <= s.x1 + 1.0 * sp
        ]
        if not band:
            continue
        band.sort(key=lambda spn: spn.x0)
        boxes: list[OCRBox] = []
        cur = [band[0]]
        for spn in band[1:]:
            prev = cur[-1]
            if (spn.x0 - prev.x1) <= max(0.28 * min(prev.size, spn.size), 0.22 * sp) and abs(spn.cy - prev.cy) <= 0.7 * sp:
                cur.append(spn)
            else:
                boxes.append(OCRBox(
                    "".join(c.char for c in cur),
                    min(c.x0 for c in cur), min(c.y0 for c in cur),
                    max(c.x1 for c in cur), max(c.y1 for c in cur),
                    1.0,
                ))
                cur = [spn]
        boxes.append(OCRBox(
            "".join(c.char for c in cur),
            min(c.x0 for c in cur), min(c.y0 for c in cur),
            max(c.x1 for c in cur), max(c.y1 for c in cur),
            1.0,
        ))
        chords = _parse_chord_boxes_to_tokens(boxes, sp, min_conf=0.0)
        if len(chords) == 1 and len(chords[0].text) == 1:
            continue
        if chords:
            out[s.uid] = chords
    return out


def attach_chords_to_staff_result(
    res,
    chords: Sequence[ChordToken],
    *,
    add_marks: bool = True,
) -> bool:
    """Attach positioned ``chords`` onto the nearest note items in ``res.items``."""
    if not chords:
        return False
    note_items = [it for it in res.items if it.kind == "note"]
    if not note_items:
        return False
    sp = res.staff.spacing
    max_dist = 2.4 * sp
    attached = False
    for ch in chords:
        best = min(note_items, key=lambda it: abs(it.x - ch.cx))
        if abs(best.x - ch.cx) <= max_dist and best.chord is None:
            best.chord = ch.text
            attached = True
            if add_marks:
                res.marks.append({
                    "kind": "chord",
                    "bbox": (int(round(ch.x0)), int(round(ch.y0)), int(round(ch.x1)), int(round(ch.y1))),
                    "label": ch.text,
                    "conf": 1.0,
                })
    return attached
