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
from fractions import Fraction
from typing import Any

import cv2
import numpy as np

from .backends import RecognitionOptions, RecognitionResult
from .backends.classical import ClassicalBackend
from .chords import chord_midi_pitches, score_uses_finnish_h
from .cv.lyrics_ocr import OCRBox, set_custom_ocr_engine
from .debug import annotate
from .edit import (
    delete_event,
    event_map,
    insert_note,
    nudge_pitch,
    parse_event_id,
    set_accidental,
    set_chord,
    set_duration,
    set_lyric,
    set_pitch,
    toggle_dot,
)
from .export import export
from .export.midi import (
    _midi_channel_zero_based,
    export_midi_bytes,
    export_midi_timemap,
    playback_measure_order,
)
from .ir import (
    Diagnostic,
    Event,
    KeySignature,
    Measure,
    Meter,
    PageInfo,
    Pitch,
    Score,
    Source,
    StaffInfo,
    SystemInfo,
    Voice,
)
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


def _serialize_pitch(p: Pitch | None) -> dict[str, Any] | None:
    if p is None:
        return None
    return {"step": p.step, "octave": p.octave, "alter": p.alter}


def _deserialize_pitch(d: dict[str, Any] | None) -> Pitch | None:
    if d is None:
        return None
    return Pitch(step=str(d["step"]), octave=int(d["octave"]), alter=int(d.get("alter", 0)))


def _serialize_source(s: Source | None) -> dict[str, Any] | None:
    if s is None:
        return None
    return {
        "page": s.page,
        "bbox": list(s.bbox) if s.bbox is not None else None,
        "system": s.system,
        "staff": s.staff,
        "component": s.component,
    }


def _deserialize_source(d: dict[str, Any] | None) -> Source | None:
    if d is None:
        return None
    raw_bbox = d.get("bbox")
    bbox = (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3])) if raw_bbox is not None else None
    return Source(
        page=int(d["page"]),
        bbox=bbox,
        system=int(d["system"]) if d.get("system") is not None else None,
        staff=int(d["staff"]) if d.get("staff") is not None else None,
        component=int(d["component"]) if d.get("component") is not None else None,
    )


def _serialize_meter(m: Meter | None) -> dict[str, Any] | None:
    if m is None:
        return None
    return {"numerator": m.numerator, "denominator": m.denominator, "inferred": m.inferred}


def _deserialize_meter(d: dict[str, Any] | None) -> Meter | None:
    if d is None:
        return None
    return Meter(numerator=int(d["numerator"]), denominator=int(d["denominator"]), inferred=bool(d.get("inferred", False)))


def _serialize_fraction(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def serialize_score(score: Score) -> dict[str, Any]:
    """Serialize a :class:`Score` IR into a lossless JSON-safe dictionary."""
    return _json_safe({
        "metadata": dict(score.metadata),
        "meter": _serialize_meter(score.meter),
        "alt_meters": [_serialize_meter(m) for m in score.alt_meters],
        "key": {"fifths": score.key.fifths, "mode": score.key.mode, "inferred": score.key.inferred},
        "pages": [
            {
                "number": p.number,
                "kind": p.kind,
                "width_px": p.width_px,
                "height_px": p.height_px,
                "dpi": p.dpi,
                "music_fonts": list(p.music_fonts),
                "skew_degrees": p.skew_degrees,
                "systems": [
                    {
                        "index": sys.index,
                        "staves": [
                            {
                                "index": st.index,
                                "lines": list(st.lines),
                                "x0": st.x0,
                                "x1": st.x1,
                                "spacing": st.spacing,
                                "clef": st.clef,
                                "clef_confirmed": st.clef_confirmed,
                            }
                            for st in sys.staves
                        ],
                    }
                    for sys in p.systems
                ],
            }
            for p in score.pages
        ],
        "voices": [
            {
                "id": v.id,
                "label": v.label,
                "source_staff": v.source_staff,
                "measures": [
                    {
                        "index": m.index,
                        "source": _serialize_source(m.source),
                        "repeat_start": m.repeat_start,
                        "repeat_end": m.repeat_end,
                        "volta": m.volta,
                        "da_capo": m.da_capo,
                        "dal_segno": m.dal_segno,
                        "segno": m.segno,
                        "fine": m.fine,
                        "key_fifths": m.key_fifths,
                        "clef": m.clef,
                        "meter": _serialize_meter(m.meter),
                        "divisio": m.divisio,
                        "events": [
                            {
                                "kind": e.kind,
                                "duration": _serialize_fraction(e.duration),
                                "pitch": _serialize_pitch(e.pitch),
                                "onset": _serialize_fraction(e.onset),
                                "measure": e.measure,
                                "voice": e.voice,
                                "accidental": e.accidental,
                                "dots": e.dots,
                                "tie_start": e.tie_start,
                                "tie_stop": e.tie_stop,
                                "slur_start": e.slur_start,
                                "slur_stop": e.slur_stop,
                                "confidence": e.confidence,
                                "source": _serialize_source(e.source),
                                "tuplet": list(e.tuplet) if e.tuplet is not None else None,
                                "graces": [_serialize_pitch(g) for g in e.graces],
                                "fermata": e.fermata,
                                "lyrics": list(e.lyrics),
                                "chord": e.chord,
                            }
                            for e in m.events
                        ],
                    }
                    for m in v.measures
                ],
            }
            for v in score.voices
        ],
        "diagnostics": [
            {
                "code": d.code,
                "severity": d.severity,
                "message": d.message,
                "source": _serialize_source(d.source),
                "measure": d.measure,
            }
            for d in score.diagnostics
        ],
        "selection": dict(score.selection),
        "meter_source": score.meter_source,
        "notation": score.notation,
    })


def deserialize_score(data: dict[str, Any]) -> Score:
    """Reconstruct a :class:`Score` IR from a dictionary produced by :func:`serialize_score`."""
    key_raw = data.get("key") or {}
    key = KeySignature(
        fifths=int(key_raw.get("fifths", 0)),
        mode=str(key_raw.get("mode", "major")),
        inferred=bool(key_raw.get("inferred", False)),
    )
    pages = [
        PageInfo(
            number=int(p["number"]),
            kind=str(p["kind"]),
            width_px=int(p["width_px"]),
            height_px=int(p["height_px"]),
            dpi=float(p["dpi"]),
            music_fonts=[str(f) for f in (p.get("music_fonts") or [])],
            skew_degrees=float(p.get("skew_degrees", 0.0)),
            systems=[
                SystemInfo(
                    index=int(sys["index"]),
                    staves=[
                        StaffInfo(
                            index=int(st["index"]),
                            lines=[float(y) for y in st["lines"]],
                            x0=int(st["x0"]),
                            x1=int(st["x1"]),
                            spacing=float(st["spacing"]),
                            clef=str(st.get("clef", "treble")),
                            clef_confirmed=bool(st.get("clef_confirmed", False)),
                        )
                        for st in (sys.get("staves") or [])
                    ],
                )
                for sys in (p.get("systems") or [])
            ],
        )
        for p in (data.get("pages") or [])
    ]
    voices = [
        Voice(
            id=str(v["id"]),
            label=str(v.get("label", "")),
            source_staff=v.get("source_staff"),
            measures=[
                Measure(
                    index=int(m["index"]),
                    source=_deserialize_source(m.get("source")),
                    repeat_start=bool(m.get("repeat_start", False)),
                    repeat_end=bool(m.get("repeat_end", False)),
                    volta=int(m["volta"]) if m.get("volta") is not None else None,
                    da_capo=bool(m.get("da_capo", False)),
                    dal_segno=bool(m.get("dal_segno", False)),
                    segno=bool(m.get("segno", False)),
                    fine=bool(m.get("fine", False)),
                    key_fifths=int(m["key_fifths"]) if m.get("key_fifths") is not None else None,
                    clef=m.get("clef"),
                    meter=_deserialize_meter(m.get("meter")),
                    divisio=m.get("divisio"),
                    events=[
                        Event(
                            kind=str(e["kind"]),
                            duration=Fraction(str(e["duration"])),
                            pitch=_deserialize_pitch(e.get("pitch")),
                            onset=Fraction(str(e.get("onset", "0"))),
                            measure=int(e.get("measure", m["index"])),
                            voice=str(e.get("voice", v["id"])),
                            accidental=e.get("accidental"),
                            dots=int(e.get("dots", 0)),
                            tie_start=bool(e.get("tie_start", False)),
                            tie_stop=bool(e.get("tie_stop", False)),
                            slur_start=bool(e.get("slur_start", False)),
                            slur_stop=bool(e.get("slur_stop", False)),
                            confidence=float(e.get("confidence", 1.0)),
                            source=_deserialize_source(e.get("source")),
                            tuplet=(
                                (int(e["tuplet"][0]), int(e["tuplet"][1]))
                                if e.get("tuplet") is not None
                                else None
                            ),
                            graces=[g for g in (_deserialize_pitch(gp) for gp in (e.get("graces") or [])) if g is not None],
                            fermata=bool(e.get("fermata", False)),
                            lyrics=[str(s) for s in (e.get("lyrics") or [])],
                            chord=str(e["chord"]) if e.get("chord") else None,
                        )
                        for e in (m.get("events") or [])
                    ],
                )
                for m in (v.get("measures") or [])
            ],
        )
        for v in (data.get("voices") or [])
    ]
    diagnostics = [
        Diagnostic(
            code=str(d["code"]),
            severity=str(d["severity"]),
            message=str(d["message"]),
            source=_deserialize_source(d.get("source")),
            measure=int(d["measure"]) if d.get("measure") is not None else None,
        )
        for d in (data.get("diagnostics") or [])
    ]
    return Score(
        metadata=dict(data.get("metadata") or {}),
        meter=_deserialize_meter(data.get("meter")),
        alt_meters=[m for m in (_deserialize_meter(am) for am in (data.get("alt_meters") or [])) if m is not None],
        key=key,
        pages=pages,
        voices=voices,
        diagnostics=diagnostics,
        selection=dict(data.get("selection") or {}),
        meter_source=data.get("meter_source"),
        notation=str(data.get("notation", "modern")),
    )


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

    def _build_chord_timemap(
        self,
        score: Score,
        chord_channel: int,
        *,
        expand_repeats: bool,
    ) -> list[dict[str, Any]]:
        if not score.voices:
            return []
        v0 = score.voices[0]
        ms_per_whole = (4.0 * 60_000.0) / float(self.tempo_bpm)
        cur_w = Fraction(0)
        timed_chords: list[tuple[float, str]] = []
        for mi in playback_measure_order(v0.measures, expand_repeats=expand_repeats):
            for ev in v0.measures[mi].events:
                if ev.chord:
                    timed_chords.append((float(cur_w) * ms_per_whole, ev.chord))
                cur_w += ev.duration
        if not timed_chords:
            return []
        total_ms = float(cur_w) * ms_per_whole
        finnish_h = score_uses_finnish_h([c for _, c in timed_chords])
        out: list[dict[str, Any]] = []
        for idx_c, (start_ms, ch_str) in enumerate(timed_chords):
            end_ms = timed_chords[idx_c + 1][0] if idx_c + 1 < len(timed_chords) else total_ms
            if end_ms <= start_ms:
                continue
            for pm in chord_midi_pitches(ch_str, finnish_h=finnish_h):
                out.append({
                    "channel": chord_channel,
                    "midi": pm,
                    "start_ms": round(start_ms, 2),
                    "end_ms": round(max(start_ms + 10.0, end_ms - 10.0), 2),
                })
        return out

    def _build_sync_payload(self, score: Score) -> dict[str, Any]:
        has_repeats = any(
            m.repeat_end or m.repeat_start or m.volta
            for v in score.voices
            for m in v.measures
        )
        midi_bytes = export_midi_bytes(
            score,
            tempo_bpm=self.tempo_bpm,
            title=self.title,
            expand_repeats=True,
        )
        chord_channel_idx = _midi_channel_zero_based(len(score.voices)) if score.voices else 1
        chord_timemap = self._build_chord_timemap(score, chord_channel_idx, expand_repeats=True)
        has_chords = bool(chord_timemap)
        chord_channel = chord_channel_idx if has_chords else None

        payload_dict: dict[str, Any] = {
            "notation": score.notation,
            "title": self.title,
            "tempo_bpm": self.tempo_bpm,
            "meter": str(score.meter) if score.meter is not None else None,
            "key": f"{score.key.tonic}{'m' if score.key.mode == 'minor' else ''}",
            "pages": [
                {"number": p.number, "width_px": p.width_px, "height_px": p.height_px}
                for p in score.pages
            ],
            "voices": _serialize_voices(score),
            "has_chords": has_chords,
            "has_repeats": has_repeats,
            "chord_channel": chord_channel,
            "chord_timemap": chord_timemap,
            "musicxml": export(score, "musicxml", title=self.title),
            "abc": export(score, "abc", title=self.title),
            "gabc": export(score, "gabc", title=self.title),
            "midi_b64": base64.b64encode(midi_bytes).decode("ascii"),
            "timemap": export_midi_timemap(score, tempo_bpm=self.tempo_bpm, expand_repeats=True),
            "events": event_map(score),
        }
        if has_repeats:
            midi_linear = export_midi_bytes(
                score,
                tempo_bpm=self.tempo_bpm,
                title=self.title,
                expand_repeats=False,
            )
            payload_dict["midi_b64_no_repeats"] = base64.b64encode(midi_linear).decode("ascii")
            payload_dict["timemap_no_repeats"] = export_midi_timemap(
                score, tempo_bpm=self.tempo_bpm, expand_repeats=False
            )
            payload_dict["chord_timemap_no_repeats"] = (
                self._build_chord_timemap(score, chord_channel_idx, expand_repeats=False)
                if has_chords
                else []
            )
        return _json_safe(payload_dict)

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
        elif action == "set_chord":
            set_chord(score, op["event_id"], op.get("chord"))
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
        elif action == "set_title":
            new_title = str(op.get("title") or "").strip()
            if not new_title:
                raise ValueError("title must be non-empty")
            self.title = new_title
        else:
            raise ValueError(f"unknown edit operation {action!r}")

        payload = self._build_sync_payload(score)
        payload.update(extra)
        return payload

    def export_ir_json(self) -> str:
        """Serialize the active :class:`Score` IR and session metadata to JSON."""
        score = self._require_score()
        envelope = {
            "version": 1,
            "title": self.title,
            "tempo_bpm": self.tempo_bpm,
            "score": serialize_score(score),
        }
        return json.dumps(_json_safe(envelope))

    def load_ir_json(self, ir_json: str, tempo_bpm: float | None = None) -> dict[str, Any]:
        """Restore a serialized :class:`Score` IR JSON into the active session."""
        raw = json.loads(ir_json)
        if isinstance(raw, dict) and "score" in raw and isinstance(raw["score"], dict):
            score_dict = raw["score"]
            title = str(raw.get("title") or score_dict.get("metadata", {}).get("title") or "Untitled")
            saved_tempo = raw.get("tempo_bpm")
        else:
            score_dict = raw
            title = str(score_dict.get("metadata", {}).get("title") or "Untitled")
            saved_tempo = None

        if tempo_bpm is not None:
            resolved_tempo = float(tempo_bpm)
        elif saved_tempo is not None:
            resolved_tempo = float(saved_tempo)
        else:
            resolved_tempo = 100.0
        if resolved_tempo <= 0:
            raise ValueError("tempo_bpm must be positive")

        score = deserialize_score(score_dict)
        self.score = score
        self.result = None
        self.title = title
        self.tempo_bpm = resolved_tempo
        self._overlay_pngs_b64 = []

        payload = self._build_sync_payload(score)
        payload["diagnostics"] = _serialize_diagnostics(score)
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


def export_ir_json() -> str:
    """Export the active score IR from the default session as JSON."""
    return _DEFAULT_SESSION.export_ir_json()


def load_ir_json(ir_json: str, tempo_bpm: float | None = None) -> str:
    """Restore a serialized score IR JSON into the default session and return full payload JSON."""
    return json.dumps(_DEFAULT_SESSION.load_ir_json(ir_json, tempo_bpm=tempo_bpm))
