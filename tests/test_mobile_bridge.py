"""Tests for the stateful Python mobile bridge (`music_reader.mobile_bridge`)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest

from music_reader.cv import lyrics_ocr as cvlyrics
from music_reader.ir import (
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
from music_reader.mobile_bridge import (
    MobileSession,
    apply_edit_json,
    deserialize_score,
    export_ir_json,
    export_midi_b64,
    export_text,
    load_ir_json,
    recognize_images_json,
    serialize_score,
)
from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf
from tools.bench_satb import parse_midi_events


def _pdf_to_png_bytes(pdf_path: Path, dpi: float = 220.0) -> list[bytes]:
    pdf = pdfium.PdfDocument(str(pdf_path))
    pages: list[bytes] = []
    for page in pdf:
        arr = np.ascontiguousarray(page.render(scale=dpi / 72.0, grayscale=True).to_numpy())
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        pages.append(buf.tobytes())
    return pages


def _make_satb_png(tmp_path: Path) -> bytes:
    sa = "G4/E4q A4/F4q B4/G4h | C5/A4q D5/B4q E5/C5h"
    tb = "B3/E3q B3/E3q B3/E3h | D4/G2q D4/G2q D4/G2h"
    pdf_path = tmp_path / "satb.pdf"
    render_pdf(
        pdf_path,
        [[SystemSpec([
            StaffSpec(parse_measures(sa), clef="treble", key_fifths=1, meter="4/4"),
            StaffSpec(parse_measures(tb), clef="bass", key_fifths=1, meter="4/4"),
        ])]],
        sp=5.0,
        lyrics=False,
    )
    return _pdf_to_png_bytes(pdf_path, dpi=220.0)[0]


def _make_melody_with_lyric_band_png(tmp_path: Path) -> bytes:
    pdf_path = tmp_path / "melody_lyrics.pdf"
    render_pdf(
        pdf_path,
        [[SystemSpec([StaffSpec(parse_measures("C4q D4q E4q F4q"), clef="treble", meter="4/4")])]],
        sp=5.0,
        lyrics=False,
    )
    arr = np.frombuffer(_pdf_to_png_bytes(pdf_path, dpi=220.0)[0], dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    # Locate the staff's horizontal lines (row ink density) so mock lyric ink lands inside [bottom+sp, bottom+6*sp]
    row_ink = (gray < 128).sum(axis=1)
    staff_rows = np.nonzero(row_ink > gray.shape[1] * 0.4)[0]
    assert len(staff_rows) >= 5
    staff_top = int(staff_rows[0])
    staff_bottom = int(staff_rows[-1])
    sp_est = max(10.0, (staff_bottom - staff_top) / 4.0)
    y_text = min(gray.shape[0] - 8, int(round(staff_bottom + 3.2 * sp_est)))
    for x_pos, word in zip((330, 680, 1030, 1380), ("Al-", "le-", "lu-", "ia")):
        cv2.putText(gray, word, (x_pos, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", gray)
    assert ok
    return buf.tobytes()


def test_mobile_session_satb_recognition_and_overlays(tmp_path: Path):
    png_bytes = _make_satb_png(tmp_path)
    session = MobileSession()
    payload = session.recognize_images(
        [png_bytes],
        options={"voice": "satb", "notation": "modern", "lyrics_mode": "off", "title": "Chorale Test"},
    )

    assert payload["notation"] == "modern"
    assert payload["title"] == "Chorale Test"
    assert payload["tempo_bpm"] == 100.0
    assert [v["label"] for v in payload["voices"]] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert [v["channel"] for v in payload["voices"]] == [0, 1, 2, 3]

    # Overlay PNGs are valid base64-encoded PNG images
    assert len(payload["overlay_pngs_b64"]) == 1
    overlay_raw = base64.b64decode(payload["overlay_pngs_b64"][0])
    assert overlay_raw[:8] == b"\x89PNG\r\n\x1a\n"

    # MusicXML, ABC, GABC, MIDI, timemap, events, diagnostics all populated
    assert "<score-partwise" in payload["musicxml"]
    assert "V:S" in payload["abc"] and "V:B" in payload["abc"]
    assert "name: Chorale Test;" in payload["gabc"]
    assert base64.b64decode(payload["midi_b64"])[:4] == b"MThd"
    assert "v0-m0-e0" in payload["events"]
    assert payload["events"]["v0-m0-e0"]["pitch"] == "G4"
    assert payload["events"]["v0-m0-e0"]["source"]["bbox"] is not None
    assert any(row["id"] == "v3-m0-e0" and row["channel"] == 3 for row in payload["timemap"])
    assert isinstance(payload["diagnostics"], list)


def test_mobile_session_ocr_callback_receives_png_bytes_and_restores_engine(tmp_path: Path):
    png_bytes = _make_melody_with_lyric_band_png(tmp_path)
    seen_types: list[type] = []

    def mock_mlkit_ocr(crop_png: bytes) -> str:
        seen_types.append(type(crop_png))
        arr = np.frombuffer(crop_png, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        assert img is not None
        h, w = img.shape
        # Return 4 syllables spread across the lyric crop width as JSON string with 4-point quads
        syllables = ["Al-", "le-", "lu-", "ia"]
        out = []
        for idx, syl in enumerate(syllables):
            x0 = 16.0 + idx * (w - 60.0) / 3.2
            x1 = x0 + 30.0
            out.append({
                "text": syl,
                "box": [[x0, 10.0], [x1, 10.0], [x1, h - 10.0], [x0, h - 10.0]],
                "conf": 0.96,
            })
        return json.dumps(out)

    session = MobileSession()
    payload = session.recognize_images(
        [png_bytes],
        options={"voice": "top", "lyrics_mode": "ocr", "title": "Alleluia"},
        ocr_callback=mock_mlkit_ocr,
    )

    assert seen_types and seen_types[0] is bytes
    # Custom engine override must not leak after recognize_images completes
    assert cvlyrics._CUSTOM_ENGINE is None
    assert "Al-" in payload["abc"]
    assert "<text>Al</text>" in payload["musicxml"]
    assert "Al(" in payload["gabc"]
    assert payload["events"]["v0-m0-e0"]["lyrics"] == ["Al-"]


def test_mobile_session_apply_edit_and_exports(tmp_path: Path):
    png_bytes = _make_satb_png(tmp_path)
    session = MobileSession()
    session.recognize_images([png_bytes], options={"voice": "satb", "lyrics_mode": "off"})

    # 1. Diatonic nudge down from G4 in G major -> F#4
    res1 = session.apply_edit({"op": "nudge_pitch", "event_id": "v0-m0-e0", "diatonic_steps": -1})
    assert res1["events"]["v0-m0-e0"]["pitch"] == "F#4"

    # 2. Accidental natural -> F4
    res2 = session.apply_edit({"op": "set_accidental", "event_id": "v0-m0-e0", "alter": "n"})
    assert res2["events"]["v0-m0-e0"]["pitch"] == "F4"

    # 3. Pitch explicit + duration + dot toggle + lyric
    session.apply_edit({"op": "set_pitch", "event_id": "v0-m0-e0", "pitch": "A4"})
    session.apply_edit({"op": "set_duration", "event_id": "v0-m0-e0", "duration": "1/4"})
    session.apply_edit({"op": "toggle_dot", "event_id": "v0-m0-e0"})
    res3 = session.apply_edit({"op": "set_lyric", "event_id": "v0-m0-e0", "text": "Lau-"})
    assert res3["events"]["v0-m0-e0"]["pitch"] == "A4"
    assert res3["events"]["v0-m0-e0"]["duration"] == "3/8"
    assert res3["events"]["v0-m0-e0"]["dots"] == 1
    assert res3["events"]["v0-m0-e0"]["lyrics"] == ["Lau-"]
    assert "<text>Lau</text>" in res3["musicxml"]
    assert "Lau-" in res3["abc"]
    assert "Lau(" in res3["gabc"]

    # 4. Insert after event & delete
    res4 = session.apply_edit({
        "op": "insert_note",
        "after_event_id": "v3-m0-e0",
        "pitch": "A2",
        "duration": "1/4",
    })
    assert res4["inserted_id"] == "v3-m0-e1"
    assert res4["events"]["v3-m0-e1"]["pitch"] == "A2"
    res5 = session.apply_edit({"op": "delete_event", "event_id": "v3-m0-e1"})
    assert res5["events"]["v3-m0-e1"]["pitch"] == "E3"

    # 5. Tempo update updates timemap & MIDI
    res6 = session.apply_edit({"op": "set_tempo", "tempo_bpm": 120.0})
    assert res6["tempo_bpm"] == 120.0
    tmap = {row["id"]: row for row in res6["timemap"]}
    assert tmap["v0-m0-e0"]["end_ms"] == 750.0  # dotted quarter at 120 BPM = 750 ms

    # 6. export_text & export_midi voice subset
    xml = session.export_text("musicxml")
    root = ET.fromstring(xml.split('dtd">\n', 1)[1])
    assert len(root.findall("part")) == 4

    mid_bytes = session.export_midi(voices=[0, 3], tempo_bpm=120.0)
    mid_path = tmp_path / "sb.mid"
    mid_path.write_bytes(mid_bytes)
    tracks = parse_midi_events(mid_path)
    assert len(tracks) == 2
    assert tracks[0][0][1] == 69  # A4


def test_module_level_json_singletons(tmp_path: Path):
    png_bytes = _make_satb_png(tmp_path)
    payload_str = recognize_images_json(
        [png_bytes],
        options_json=json.dumps({"voice": "satb", "lyrics_mode": "off", "title": "Singleton"}),
    )
    payload = json.loads(payload_str)
    assert payload["title"] == "Singleton"
    assert len(payload["voices"]) == 4

    updated = json.loads(apply_edit_json(json.dumps({
        "op": "set_lyric",
        "event_id": "v0-m0-e0",
        "text": "San-",
    })))
    assert updated["events"]["v0-m0-e0"]["lyrics"] == ["San-"]
    assert "San-" in export_text("abc")

    midi_b64 = export_midi_b64(voices_json=json.dumps([0]), tempo_bpm=90.0)
    midi_raw = base64.b64decode(midi_b64)
    assert midi_raw[:4] == b"MThd"


def test_serialize_and_deserialize_score_ir_lossless_roundtrip():
    from fractions import Fraction

    rich = Score(
        metadata={"title": "Ave Maria", "composer": "Trad"},
        meter=Meter(3, 4, inferred=True),
        alt_meters=[Meter(6, 8)],
        key=KeySignature(fifths=-1, mode="major", inferred=False),
        pages=[
            PageInfo(
                number=1,
                kind="image",
                width_px=1200,
                height_px=1600,
                dpi=240.0,
                systems=[
                    SystemInfo(
                        index=0,
                        staves=[
                            StaffInfo(
                                index=0,
                                lines=[100.0, 112.0, 124.0, 136.0, 148.0],
                                x0=50,
                                x1=1150,
                                spacing=12.0,
                                clef="treble",
                                clef_confirmed=True,
                            )
                        ],
                    )
                ],
                music_fonts=["Bravura"],
                skew_degrees=-0.4,
            )
        ],
        voices=[
            Voice(
                id="1",
                label="Soprano",
                source_staff="system 1 staff 1",
                measures=[
                    Measure(
                        index=0,
                        source=Source(page=1, bbox=(50, 90, 600, 160), system=0, staff=0),
                        repeat_start=True,
                        volta=1,
                        clef="treble",
                        events=[
                            Event(
                                kind="note",
                                duration=Fraction(3, 8),
                                pitch=Pitch("F", 4, 0),
                                onset=Fraction(0),
                                measure=0,
                                voice="1",
                                accidental="n",
                                dots=1,
                                tie_start=True,
                                confidence=0.92,
                                source=Source(page=1, bbox=(120, 110, 145, 135), system=0, staff=0, component=7),
                                tuplet=(3, 2),
                                graces=[Pitch("E", 4, 0)],
                                fermata=True,
                                lyrics=["A-", "Ma-"],
                            ),
                            Event(
                                kind="rest",
                                duration=Fraction(1, 4),
                                pitch=None,
                                onset=Fraction(3, 8),
                                measure=0,
                                voice="1",
                            ),
                        ],
                    )
                ],
            )
        ],
        diagnostics=[
            Diagnostic("INFO_TEST", "info", "All good", Source(page=1), measure=0),
        ],
        selection={"mode": "satb"},
        meter_source="printed",
        notation="modern",
    )

    encoded = json.dumps(serialize_score(rich))
    restored = deserialize_score(json.loads(encoded))
    assert restored == rich


def test_mobile_session_ir_export_load_preserves_edits(tmp_path: Path):
    png_bytes = _make_satb_png(tmp_path)
    session_a = MobileSession()
    session_a.recognize_images(
        [png_bytes],
        options={"voice": "satb", "notation": "modern", "lyrics_mode": "off", "title": "Saved Hymn"},
    )
    session_a.apply_edit({"op": "set_pitch", "event_id": "v0-m0-e0", "pitch": "A4"})
    session_a.apply_edit({"op": "set_lyric", "event_id": "v0-m0-e0", "text": "Glo-"})
    session_a.apply_edit({"op": "set_tempo", "tempo_bpm": 116.0})

    ir_json = session_a.export_ir_json()

    # Restore into a fresh session without running OMR
    session_b = MobileSession()
    restored_payload = session_b.load_ir_json(ir_json)
    assert restored_payload["title"] == "Saved Hymn"
    assert restored_payload["tempo_bpm"] == 116.0
    assert restored_payload["events"]["v0-m0-e0"]["pitch"] == "A4"
    assert restored_payload["events"]["v0-m0-e0"]["lyrics"] == ["Glo-"]
    assert "Glo-" in restored_payload["abc"]
    assert len(restored_payload["pages"]) == 1

    # Further hand-tweak works immediately on the restored session
    edited_again = session_b.apply_edit({"op": "nudge_pitch", "event_id": "v0-m0-e0", "diatonic_steps": 1})
    assert edited_again["events"]["v0-m0-e0"]["pitch"] == "B4"

    # Module-level singleton export_ir_json / load_ir_json round-trip
    recognize_images_json(
        [png_bytes],
        options_json=json.dumps({"voice": "satb", "lyrics_mode": "off", "title": "Module IR"}),
    )
    apply_edit_json(json.dumps({"op": "set_lyric", "event_id": "v0-m0-e0", "text": "Ky-"}))
    mod_ir = export_ir_json()
    reloaded = json.loads(load_ir_json(mod_ir, tempo_bpm=88.0))
    assert reloaded["title"] == "Module IR"
    assert reloaded["tempo_bpm"] == 88.0
    assert reloaded["events"]["v0-m0-e0"]["lyrics"] == ["Ky-"]
