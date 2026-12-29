#!/usr/bin/env python3
"""Benchmark SATB polyphony OMR & MusicXML 4.0 export against external corpora.

Corpora expected under ``--sources-dir`` (default: ``$MUSIC_READER_SOURCES`` or
``C:\\Users\\jsilv\\musicus-data\\sources``):

- ``mutopia-bach-satb/``: Mutopia Project Bach SATB PDFs paired with ``.mid`` ground truth
  (both 4-staff open score and 2-staff grand-staff chorales).
- ``taize/``: Four Taize SATB score directories containing ``score.png``.

Usage::

    python tools/bench_satb.py
    python tools/bench_satb.py --only mutopia
    python tools/bench_satb.py --only taize --debug-dir /tmp/satb_dbg
"""
from __future__ import annotations

import argparse
import os
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from music_reader.backends import RecognitionOptions, get_backend
from music_reader.debug import annotate
from music_reader.export.musicxml import export_musicxml
from music_reader.pdfinput import Document

DEFAULT_SOURCES_DIR = Path(
    os.environ.get("MUSIC_READER_SOURCES", r"C:\Users\jsilv\musicus-data\sources")
)


def parse_midi_events(path: Path) -> list[list[tuple[int, int]]]:
    """Parse a Standard MIDI File into non-empty note-on tracks ``[(tick, midi_pitch), ...]``."""
    data = path.read_bytes()
    if data[:4] != b"MThd":
        return []
    _fmt, ntrks, _div = struct.unpack(">HHH", data[8:14])
    pos = 14
    tracks: list[list[tuple[int, int]]] = []
    for _ in range(ntrks):
        if pos + 8 > len(data) or data[pos : pos + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        end = pos + tlen
        notes: list[tuple[int, int]] = []
        tick = 0
        running = 0
        while pos < end:
            delta = 0
            while pos < end:
                b = data[pos]
                pos += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += delta
            if pos >= end:
                break
            status = data[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running = status
            else:
                status = running
            if status == 0xFF:
                if pos + 1 >= end:
                    break
                pos += 1
                ln = 0
                while pos < end:
                    b = data[pos]
                    pos += 1
                    ln = (ln << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                pos += ln
            elif status in (0xF0, 0xF7):
                ln = 0
                while pos < end:
                    b = data[pos]
                    pos += 1
                    ln = (ln << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                pos += ln
            else:
                kind = status & 0xF0
                if kind in (0xC0, 0xD0):
                    pos += 1
                else:
                    if pos + 2 > end:
                        break
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    if kind == 0x90 and d2 > 0:
                        notes.append((tick, d1))
        if notes:
            tracks.append(notes)
        pos = end
    return tracks


def split_two_voice_track(evs: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Split a grand-staff 2-voice MIDI track into upper and lower voice pitch sequences."""
    by_tick: dict[int, list[int]] = defaultdict(list)
    for t, p in evs:
        by_tick[t].append(p)
    multi = sum(1 for ps in by_tick.values() if len(ps) >= 2)
    if multi < max(3, 0.25 * len(by_tick)):
        return [p for _, p in evs], []
    top, bot = [], []
    for t in sorted(by_tick):
        ps = sorted(by_tick[t])
        top.append(ps[-1])
        bot.append(ps[0])
    return top, bot


def levenshtein_sim(a: list[int], b: list[int]) -> float:
    """Normalized Levenshtein similarity in [0, 1]."""
    if not a or not b:
        return 0.0
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return 1.0 - dp[m] / max(n, m)


def run_mutopia(
    mutopia_dir: Path,
    backend,
    max_pages: int = 2,
    debug_dir: Path | None = None,
) -> None:
    print("=== 1. MUTOPIA BACH CHORALES (2-STAFF & 4-STAFF SATB + MUSICXML) ===")
    if not mutopia_dir.is_dir():
        print(f"  [skip] Directory not found: {mutopia_dir}")
        return
    pdfs = sorted(mutopia_dir.glob("*.pdf"))
    if not pdfs:
        print(f"  [skip] No PDF files in {mutopia_dir}")
        return

    out_dbg = (debug_dir / "mutopia") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    satb_rows = []
    for pdf_p in pdfs:
        mid_p = pdf_p.with_suffix(".mid")
        if not mid_p.exists():
            continue
        doc = Document(pdf_p)
        if max_pages > 0 and len(doc) > max_pages:
            continue
        tracks = parse_midi_events(mid_p)
        gt_voices: list[list[int]] = []
        if len(tracks) == 4:
            gt_voices = [
                [p for _, p in tr]
                for tr in sorted(
                    tracks, key=lambda t: float(np.median([p for _, p in t])), reverse=True
                )
            ]
        elif len(tracks) == 2:
            t_sorted = sorted(
                tracks, key=lambda t: float(np.median([p for _, p in t])), reverse=True
            )
            s_gt, a_gt = split_two_voice_track(t_sorted[0])
            t_gt, b_gt = split_two_voice_track(t_sorted[1])
            gt_voices = [s_gt, a_gt, t_gt, b_gt] if (a_gt and b_gt) else [s_gt, t_gt]

        res = backend.recognize(doc, RecognitionOptions(voice="satb"))
        sc = res.score
        xml = export_musicxml(sc)
        ET.fromstring(xml)
        errs = [d for d in sc.diagnostics if d.severity == "error"]
        if len(gt_voices) == 4 and len(sc.voices) == 4:
            vs = []
            for v, gt in zip(sc.voices, gt_voices):
                omr = [e.pitch.midi for e in v.events() if e.kind == "note" and e.pitch]
                vs.append((v.label, levenshtein_sim(omr, gt), len(omr), len(gt)))
            satb_rows.append((pdf_p.stem, len(tracks), vs, len(errs)))
            vstr = " ".join(f"{lb[0]}={s:.3f}({no}/{ng})" for lb, s, no, ng in vs)
            print(
                f"  {pdf_p.stem:20s} | trk={len(tracks)} key={sc.key.fifths:+d} "
                f"meter={str(sc.meter):5s}({sc.meter_source:8s}) | errs={len(errs):2d} | {vstr}"
            )
            if out_dbg:
                imgs = annotate(res)
                if imgs:
                    cv2.imwrite(str(out_dbg / f"{pdf_p.stem}_p1.png"), imgs[0])
        else:
            print(
                f"  [non-4v] {pdf_p.stem:18s} | trk={len(tracks)} gt_v={len(gt_voices)} "
                f"omr_v={len(sc.voices)} errs={len(errs)}"
            )

    if satb_rows:
        all_v = [s for _, _, vs, _ in satb_rows for _, s, _, _ in vs]
        print(
            f"\n  MUTOPIA 4-VOICE SATB SUMMARY ({len(satb_rows)} chorales): "
            f"Overall Mean={np.mean(all_v):.4f}, Total errs={sum(e for _, _, _, e in satb_rows)}"
        )
        print(
            "  (Note: trk=4 MIDIs are exact per-voice; trk=2 MIDIs expand repeats and duplicate held notes.)"
        )
        for lb in ("Soprano", "Alto", "Tenor", "Bass"):
            vals = [s for _, _, vs, _ in satb_rows for l, s, _, _ in vs if l == lb]
            print(f"    {lb:8s}: Mean={np.mean(vals):.4f}")


def run_taize(taize_dir: Path, backend, debug_dir: Path | None = None) -> None:
    print("\n=== 2. TAIZE SATB (4-VOICE VALIDATION + MUSICXML 4.0) ===")
    if not taize_dir.is_dir():
        print(f"  [skip] Directory not found: {taize_dir}")
        return
    pieces = sorted(p for p in taize_dir.iterdir() if p.is_dir() and (p / "score.png").exists())
    if not pieces:
        print(f"  [skip] No score.png folders found in {taize_dir}")
        return

    out_dbg = (debug_dir / "taize") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    tot_errs = 0
    for piece_dir in pieces:
        piece = piece_dir.name
        res = backend.recognize(Document(piece_dir / "score.png"), RecognitionOptions(voice="satb"))
        sc = res.score
        xml = export_musicxml(sc)
        root = ET.fromstring(xml)
        parts = root.findall("part")
        errs = [d for d in sc.diagnostics if d.severity == "error"]
        tot_errs += len(errs)
        print(
            f"\n--- {piece} | key={sc.key.fifths:+d} | meter={sc.meter}({sc.meter_source}) | "
            f"voices={len(sc.voices)} | xml_parts={len(parts)} | errs={len(errs)} ---"
        )
        for v in sc.voices:
            durs = [str(m.duration) for m in v.measures if m.events]
            print(f"  [{v.id}:{v.label}] bars={len(durs)} durs={durs}")
        for d in errs[:6]:
            print(f"  ERR m={d.measure}: {d.code} - {d.message}")
        if out_dbg:
            imgs = annotate(res)
            if imgs:
                cv2.imwrite(str(out_dbg / f"{piece}_p1.png"), imgs[0])

    print(f"\n  TAIZE SUMMARY ({len(pieces)} pieces): Total errors={tot_errs}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SATB polyphony OMR against external corpora.")
    parser.add_argument(
        "--sources-dir",
        type=Path,
        default=DEFAULT_SOURCES_DIR,
        help="Root directory containing external benchmark corpora (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="mutopia,taize",
        help="Comma-separated subset of benchmarks to run: mutopia,taize",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=2,
        help="Max pages for Mutopia PDFs (default: 2; 0 = include all multi-page scores)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="classical",
        help="OMR backend name (default: classical)",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save annotated debug PNGs",
    )
    args = parser.parse_args()

    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    backend = get_backend(args.backend)

    if "mutopia" in selected:
        run_mutopia(args.sources_dir / "mutopia-bach-satb", backend, args.max_pages, args.debug_dir)
    if "taize" in selected:
        run_taize(args.sources_dir / "taize", backend, args.debug_dir)


if __name__ == "__main__":
    main()
