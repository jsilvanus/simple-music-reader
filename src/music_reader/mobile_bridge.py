"""Stateful mobile session bridge for Android Chaquopy and offline WebView UI.

Provides :class:`MobileSession` plus module-level one-liner JSON/base64 helpers
so Kotlin/Android callers can run OMR directly on encoded page images (without
``pypdfium2``), inject platform OCR callbacks (e.g. Google ML Kit), render
annotated debug overlays, apply live note edits, and export MIDI / MusicXML /
ABC / GABC in sync.
"""
from __future__ import annotations

import base64
import inspect
import json
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from .backends import RecognitionOptions, RecognitionResult
from .backends.classical import ClassicalBackend
from .cv.lyrics_ocr import OCRBox, set_custom_ocr_engine
from .debug import annotate
from .edit import (
    delete_event,
    event_map,
    insert_note,
    nudge_pitch,
    parse_event_id,
    set_accidental,
    set_duration,
    set_lyric,
    set_pitch,
    toggle_dot,
)
from .export import export
from .export.midi import _midi_channel_zero_based, export_midi_bytes, export_midi_timemap
from .ir import Score
from .pdfinput import Document

_ALTER_LOOKUP: dict[str | int, int] = {
    -1: -1,
    0: 0,
    1: 1,
    "b": -1,
    "flat": -1,
    "n": 0,
    "natural": 0,
    "#": 1,
    "sharp": 1,
}


def _wants_ndarray(callback: Callable[..., Any]) -> bool:
    """Return True only if ``callback`` explicitly annotates its first parameter as ndarray."""
    try:
        sig = inspect.signature(callback)
        params = list(sig.parameters.values())
        if not params:
            return False
        ann = params[0].annotation
        if ann is np.ndarray:
            return True
        if isinstance(ann, str) and "ndarray" in ann:
            return True
    except (ValueError, TypeError):
        return False
    return False


class CallbackOCREngine:
    """Adapter wrapping a Kotlin/Python OCR callback into ``lyrics_ocr.OCREngine``."""

    name = "callback"

    def __init__(self, callback: Callable[[Any], Any]) -> None:
        self._callback = callback
        self._prefer_ndarray = _wants_ndarray(callback)

    def _invoke(self, image: np.ndarray) -> Any:
        if self._prefer_ndarray:
            return self._callback(image)
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("failed to encode OCR crop to PNG bytes")
        png_bytes = buf.tobytes()
        try:
            return self._callback(png_bytes)
        except (TypeError, AttributeError):
            # Fallback for Python callbacks expecting a grayscale numpy array.
            self._prefer_ndarray = True
            return self._callback(image)

    def recognize(self, image: np.ndarray) -> list[OCRBox]:
        raw = self._invoke(image)
        if raw is None:
            return []
        items = json.loads(raw) if isinstance(raw, str) else list(raw)
        boxes: list[OCRBox] = []
        for entry in items:
            if not entry:
                continue
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            raw_box = entry.get("box") if entry.get("box") is not None else entry.get("bbox")
            if raw_box is None:
                continue
            pts = list(raw_box)
            if len(pts) == 4 and isinstance(pts[0], (int, float)):
                x0, y0, x1, y1 = float(pts[0]), float(pts[1]), float(pts[2]), float(pts[3])
            else:
                xs = [float(pt[0]) for pt in pts]
                ys = [float(pt[1]) for pt in pts]
                if not xs or not ys:
                    continue
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            conf = float(entry.get("conf", entry.get("confidence", 1.0)))
            boxes.append(OCRBox(text=text, x0=x0, y0=y0, x1=x1, y1=y1, confidence=conf))
        return boxes


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into pure Python JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _serialize_voices(score: Score) -> list[dict[str, Any]]:
    return [
        {
            "index": vi,
            "id": v.id,
            "label": v.label or f"Voice {vi + 1}",
            "channel": _midi_channel_zero_based(vi),
        }
        for vi, v in enumerate(score.voices)
    ]


def _serialize_diagnostics(score: Score) -> list[dict[str, Any]]:
    return [
        {
            "code": d.code,
            "severity": d.severity,
            "message": d.message,
            "measure": d.measure,
        }
        for d in score.diagnostics
    ]


def _encode_overlays_b64(result: RecognitionResult) -> list[str]:
    out: list[str] = []
    for bgr in annotate(result):
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            out.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    return out


class MobileSession:
    """Stateful OMR + editing + export session for mobile UI bridges."""

    def __init__(self) -> None:
        self.score: Score | None = None
        self.result: RecognitionResult | None = None
        self.title: str = "Untitled"
        self.tempo_bpm: float = 100.0
        self._overlay_pngs_b64: list[str] = []

    def _require_score(self) -> Score:
        if self.score is None:
            raise RuntimeError("no active score in session; call recognize_images() first")
        return self.score

    def _build_sync_payload(self, score: Score) -> dict[str, Any]:
        midi_bytes = export_midi_bytes(score, tempo_bpm=self.tempo_bpm, title=self.title)
        return _json_safe({
            "notation": score.notation,
            "title": self.title,
            "tempo_bpm": self.tempo_bpm,
            "meter": str(score.meter) if score.meter is not None else None,
            "key": f"{score.key.tonic}{'m' if score.key.mode == 'minor' else ''}",
            "voices": _serialize_voices(score),
            "musicxml": export(score, "musicxml", title=self.title),
            "abc": export(score, "abc", title=self.title),
            "gabc": export(score, "gabc", title=self.title),
            "midi_b64": base64.b64encode(midi_bytes).decode("ascii"),
            "timemap": export_midi_timemap(score, tempo_bpm=self.tempo_bpm),
            "events": event_map(score),
        })

    def recognize_images(
        self,
        image_bytes_list: bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview],
        options: dict[str, Any] | None = None,
        ocr_callback: Callable[[Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Recognize one or more encoded page images and return the full UI payload."""
        if isinstance(image_bytes_list, (bytes, bytearray, memoryview)):
            chunks = [bytes(image_bytes_list)]
        else:
            chunks = [bytes(chunk) for chunk in image_bytes_list]
        if not chunks:
            raise ValueError("recognize_images requires at least one encoded image")

        opts = dict(options or {})
        title = str(opts.get("title") or "Untitled")
        tempo_bpm = float(opts.get("tempo_bpm", 100.0))
        if tempo_bpm <= 0:
            raise ValueError("tempo_bpm must be positive")

        rec_opts = RecognitionOptions(
            staff=int(opts["staff"]) if opts.get("staff") is not None else None,
            meter=opts.get("meter"),
            key=opts.get("key"),
            title=title,
            dpi=float(opts["dpi"]) if opts.get("dpi") is not None else None,
            pages=list(opts["pages"]) if opts.get("pages") is not None else None,
            voice=str(opts.get("voice") or "top"),
            lyrics_text=opts.get("lyrics_text"),
            lyrics_verse=int(opts.get("lyrics_verse", 1)),
            lyrics_mode=str(opts.get("lyrics_mode") or "auto"),
            camera=bool(opts.get("camera", False)),
            notation=str(opts.get("notation") or "auto"),
        )

        doc = Document.from_bytes(chunks, name=str(opts.get("name") or "page.png"))
        backend = ClassicalBackend()

        prev_engine = None
        has_custom = ocr_callback is not None
        if has_custom:
            prev_engine = set_custom_ocr_engine(CallbackOCREngine(ocr_callback))
        try:
            result = backend.recognize(doc, rec_opts)
        finally:
            if has_custom:
                set_custom_ocr_engine(prev_engine)

        self.result = result
        self.score = result.score
        self.title = title
        self.tempo_bpm = tempo_bpm
        self._overlay_pngs_b64 = _encode_overlays_b64(result)

        payload = self._build_sync_payload(result.score)
        payload["overlay_pngs_b64"] = list(self._overlay_pngs_b64)
        payload["diagnostics"] = _serialize_diagnostics(result.score)
        return payload

    def apply_edit(self, op: dict[str, Any]) -> dict[str, Any]:
        """Apply a structured hand-tweak operation to the active score and return synced outputs."""
        score = self._require_score()
        action = str(op.get("op") or op.get("action") or "").strip()
        extra: dict[str, Any] = {}

        if action == "nudge_pitch":
            nudge_pitch(
                score,
                op["event_id"],
                diatonic_steps=int(op.get("diatonic_steps", 0)),
                semitones=int(op.get("semitones", 0)),
            )
        elif action == "set_pitch":
            set_pitch(score, op["event_id"], op["pitch"])
        elif action == "set_accidental":
            raw_alter = op["alter"]
            if raw_alter not in _ALTER_LOOKUP:
                raise ValueError(f"invalid accidental {raw_alter!r}")
            set_accidental(score, op["event_id"], _ALTER_LOOKUP[raw_alter])
        elif action == "set_duration":
            dots = int(op["dots"]) if op.get("dots") is not None else None
            set_duration(score, op["event_id"], op["duration"], dots=dots)
        elif action == "toggle_dot":
            toggle_dot(score, op["event_id"])
        elif action == "set_lyric":
            set_lyric(
                score,
                op["event_id"],
                str(op.get("text", "")),
                verse=int(op.get("verse", 0)),
            )
        elif action == "insert_note":
            if "after_event_id" in op and ("voice_idx" not in op or "measure_idx" not in op):
                vi, mi, ei = parse_event_id(op["after_event_id"])
                index = ei + 1
            else:
                vi = int(op["voice_idx"])
                mi = int(op["measure_idx"])
                index = int(op["index"]) if op.get("index") is not None else None
            pitch = op.get("pitch", "C4")
            duration = op.get("duration", "1/4")
            dots = int(op.get("dots", 0))
            new_id, _ev = insert_note(
                score,
                voice_idx=vi,
                measure_idx=mi,
                index=index,
                pitch=pitch,
                duration=duration,
                dots=dots,
            )
            extra["inserted_id"] = new_id
        elif action == "delete_event":
            delete_event(score, op["event_id"])
        elif action == "set_tempo":
            bpm = float(op["tempo_bpm"])
            if bpm <= 0:
                raise ValueError("tempo_bpm must be positive")
            self.tempo_bpm = bpm
        else:
            raise ValueError(f"unknown edit operation {action!r}")

        payload = self._build_sync_payload(score)
        payload.update(extra)
        return payload

    def export_text(self, fmt: str) -> str:
        """Export the active score to a registered text format (``musicxml``, ``abc``, ``gabc``, ...)."""
        score = self._require_score()
        return export(score, fmt, title=self.title)

    def export_midi(
        self,
        voices: list[int] | None = None,
        tempo_bpm: float | None = None,
    ) -> bytes:
        """Export the active score to Standard MIDI File bytes."""
        score = self._require_score()
        bpm = self.tempo_bpm if tempo_bpm is None else float(tempo_bpm)
        return export_midi_bytes(score, tempo_bpm=bpm, voices=voices, title=self.title)


_DEFAULT_SESSION = MobileSession()


def get_default_session() -> MobileSession:
    """Return the module-level singleton :class:`MobileSession`."""
    return _DEFAULT_SESSION


def recognize_images_json(
    image_bytes_list: bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview],
    options_json: str | dict[str, Any] | None = None,
    ocr_callback: Callable[[Any], Any] | None = None,
) -> str:
    """Run :meth:`MobileSession.recognize_images` on the default session and return JSON."""
    if options_json is None or options_json == "":
        opts = None
    elif isinstance(options_json, str):
        opts = json.loads(options_json)
    else:
        opts = dict(options_json)
    payload = _DEFAULT_SESSION.recognize_images(image_bytes_list, options=opts, ocr_callback=ocr_callback)
    return json.dumps(payload)


def apply_edit_json(op_json: str | dict[str, Any]) -> str:
    """Apply an edit op JSON string (or dict) on the default session and return updated JSON."""
    op = json.loads(op_json) if isinstance(op_json, str) else dict(op_json)
    return json.dumps(_DEFAULT_SESSION.apply_edit(op))


def export_text(fmt: str) -> str:
    """Export the active score from the default session in text format ``fmt``."""
    return _DEFAULT_SESSION.export_text(fmt)


def export_midi_b64(
    voices_json: str | Sequence[int] | None = None,
    tempo_bpm: float | None = None,
) -> str:
    """Export MIDI bytes from the default session as base64 ASCII string."""
    if voices_json is None or voices_json == "":
        voices = None
    elif isinstance(voices_json, str):
        voices = [int(v) for v in json.loads(voices_json)]
    else:
        voices = [int(v) for v in voices_json]
    raw = _DEFAULT_SESSION.export_midi(voices=voices, tempo_bpm=tempo_bpm)
    return base64.b64encode(raw).decode("ascii")
