#!/usr/bin/env python3
"""Benchmark SATB polyphony OMR & MusicXML 4.0 export against external corpora.

Corpora expected under ``--sources-dir`` (default: ``$MUSIC_READER_SOURCES`` or
``C:\\Users\\jsilv\\musicus-data\\sources``):

- ``mutopia-bach-satb/``: Mutopia Project Bach SATB PDFs paired with ``.mid`` ground truth
  (both 4-staff open score and 2-staff grand-staff chorales).
- ``taize/``: Four Taize SATB score directories containing ``score.png``.
- ``satb-open/``: Public-domain SATB scores (PDF or PNG, 4-staff open-score and 2-staff
  grand-staff) paired with exact per-voice MusicXML (``.musicxml``/``.xml``/``.mxl``) or
  Humdrum ``**kern`` (``.krn``) ground truth.

Usage::

    python tools/bench_satb.py
    python tools/bench_satb.py --only mutopia
    python tools/bench_satb.py --only open --debug-dir /tmp/satb_dbg
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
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

        res = backend.recognize(doc, RecognitionOptions(voice="satb", lyrics_mode="off"))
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
        res = backend.recognize(Document(piece_dir / "score.png"), RecognitionOptions(voice="satb", lyrics_mode="off"))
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


_STEP_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _load_musicxml_root(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as zf:
            xml_name = next(
                n for n in zf.namelist()
                if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF")
            )
            return ET.fromstring(zf.read(xml_name))
    return ET.fromstring(path.read_bytes())


def parse_musicxml_satb(path: Path) -> tuple[list[list[int]], dict]:
    """Parse exact per-voice sounding MIDI pitch lists ``[S, A, T, B]`` and metadata from MusicXML/MXL."""
    root = _load_musicxml_root(path)
    parts = root.findall("part")
    streams: list[tuple[int, int, str, float, list[int]]] = []
    for pi, part in enumerate(parts):
        # Collect per-(staff, voice) note lists, preserving <chord/> stacks at each onset so
        # homophonic chords written in voice 1 of a 2-voice staff split cleanly into top & bottom voices.
        raw_sv: dict[tuple[str, str], list[tuple[int, int, list[int]]]] = {}
        for mi, m in enumerate(part.findall("measure")):
            pos_by_sv: dict[tuple[str, str], int] = {}
            t = 0
            last_dur = 0
            for el in m:
                tag = el.tag
                if tag == "backup":
                    t -= int(el.findtext("duration") or "0")
                elif tag == "forward":
                    t += int(el.findtext("duration") or "0")
                elif tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = int(el.findtext("duration") or "0")
                    is_chord = el.find("chord") is not None
                    onset = (t - last_dur) if is_chord else t
                    if not is_chord:
                        t += dur
                        last_dur = dur
                    if el.find("rest") is not None:
                        continue
                    p_el = el.find("pitch")
                    if p_el is None:
                        continue
                    step = p_el.findtext("step") or "C"
                    octv = int(p_el.findtext("octave") or "4")
                    alter = int(round(float(p_el.findtext("alter") or "0")))
                    midi = (octv + 1) * 12 + _STEP_SEMI[step] + alter
                    st = el.findtext("staff") or "1"
                    vc = el.findtext("voice") or "1"
                    key = (st, vc)
                    lst = raw_sv.setdefault(key, [])
                    if is_chord and lst and lst[-1][0] == mi and lst[-1][1] == onset:
                        lst[-1][2].append(midi)
                    else:
                        lst.append((mi, onset, [midi]))
        # Group voices by staff inside this part
        by_staff: dict[str, list[tuple[str, list[tuple[int, int, list[int]]]]]] = defaultdict(list)
        for (st, vc), evs in sorted(raw_sv.items()):
            if len(evs) >= 5:
                by_staff[st].append((vc, evs))
        for st, vlist in sorted(by_staff.items()):
            if len(vlist) == 2:
                # Merge homophonic <chord/> onsets written only in one voice into both top & bottom streams
                (vc1, ev1), (vc2, ev2) = vlist
                onsets1 = {(mi, on) for mi, on, _ in ev1}
                onsets2 = {(mi, on) for mi, on, _ in ev2}
                top_evs: list[tuple[int, int, int]] = []
                bot_evs: list[tuple[int, int, int]] = []
                for mi, on, ps in ev1:
                    if len(ps) >= 2 and (mi, on) not in onsets2:
                        top_evs.append((mi, on, max(ps)))
                        bot_evs.append((mi, on, min(ps)))
                    else:
                        top_evs.append((mi, on, max(ps)))
                for mi, on, ps in ev2:
                    if len(ps) >= 2 and (mi, on) not in onsets1:
                        top_evs.append((mi, on, max(ps)))
                        bot_evs.append((mi, on, min(ps)))
                    else:
                        bot_evs.append((mi, on, min(ps)))
                top_evs.sort(key=lambda x: (x[0], x[1]))
                bot_evs.sort(key=lambda x: (x[0], x[1]))
                top_p = [p for _, _, p in top_evs]
                bot_p = [p for _, _, p in bot_evs]
                streams.append((pi, int(st), vc1, float(np.median(top_p)), top_p))
                streams.append((pi, int(st), vc2, float(np.median(bot_p)), bot_p))
            else:
                for vc, evs in vlist:
                    ps = [max(p_list) for _, _, p_list in evs]
                    streams.append((pi, int(st), vc, float(np.median(ps)), ps))
    streams.sort(key=lambda x: (x[0], x[1], -x[3]))
    fifths = root.findtext(".//attributes/key/fifths")
    beats = root.findtext(".//attributes/time/beats")
    btype = root.findtext(".//attributes/time/beat-type")
    meas = len(parts[0].findall("measure")) if parts else 0
    meta = {
        "key_fifths": int(fifths) if fifths is not None else 0,
        "meter": f"{beats}/{btype}" if beats and btype else None,
        "measures": meas,
    }
    return [s[4] for s in streams], meta


def _kern_token_to_midi(tok: str) -> int | None:
    if not tok or tok == "." or "r" in tok or tok.startswith(("*", "!", "=")):
        return None
    m = re.search(r"([A-Ga-g])\1*(#+|-+)?", tok)
    if not m:
        return None
    raw = m.group(0)
    acc = raw.count("#") - raw.count("-")
    letters = re.sub(r"[#-]+", "", raw)
    ch = letters[0]
    if ch.isupper():
        octv = 4 - len(letters)
    else:
        octv = 3 + len(letters)
    return (octv + 1) * 12 + _STEP_SEMI[ch.upper()] + acc


def parse_kern_satb(path: Path) -> tuple[list[list[int]], dict]:
    """Parse exact per-voice MIDI pitch lists ``[S, A, T, B]`` from a 4-spine Humdrum ``**kern`` file."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    kern_cols: list[int] = []
    voices: list[list[int]] = []
    measures = 0
    for ln in lines:
        if not ln or ln.startswith("!"):
            continue
        cols = ln.split("\t")
        if not kern_cols and any(c == "**kern" for c in cols):
            kern_cols = [i for i, c in enumerate(cols) if c == "**kern"]
            voices = [[] for _ in kern_cols]
            continue
        if not kern_cols:
            continue
        if cols[0].startswith("="):
            measures += 1
            continue
        if cols[0].startswith("*"):
            continue
        for vi, ci in enumerate(kern_cols):
            if ci < len(cols):
                p = _kern_token_to_midi(cols[ci].split()[0])
                if p is not None:
                    voices[vi].append(p)
    # Humdrum **kern stores spines lowest-to-highest (B, T, A, S); sort highest-to-lowest -> [S, A, T, B]
    voices = [v for v in voices if v]
    voices.sort(key=lambda v: float(np.median(v)), reverse=True)
    return voices, {"key_fifths": None, "meter": None, "measures": measures}


def _discover_open_items(open_dir: Path) -> list[dict]:
    manifest_p = open_dir / "manifest.json"
    if manifest_p.exists():
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        out = []
        for it in data.get("items", []):
            sp = open_dir / it["score_file"]
            tp = open_dir / it["truth_file"]
            if sp.exists() and tp.exists():
                out.append({**it, "score_path": sp, "truth_path": tp})
        return out
    out = []
    for sp in sorted(list(open_dir.glob("*.pdf")) + list(open_dir.glob("*.png"))):
        for ext in (".musicxml", ".xml", ".mxl", ".krn"):
            tp = sp.with_suffix(ext)
            if tp.exists():
                out.append({"id": sp.stem, "layout": "?", "score_path": sp, "truth_path": tp})
                break
    return out


def run_open(open_dir: Path, backend, debug_dir: Path | None = None) -> None:
    print("\n=== 3. SATB-OPEN PUBLIC-DOMAIN CORPUS (EXACT MUSICXML / KERN TRUTH) ===")
    if not open_dir.is_dir():
        print(f"  [skip] Directory not found: {open_dir}")
        return
    items = _discover_open_items(open_dir)
    if not items:
        print(f"  [skip] No paired score + MusicXML/kern files in {open_dir}")
        return

    out_dbg = (debug_dir / "open") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    rows = []
    key_ok = 0
    key_tot = 0
    meter_ok = 0
    meter_tot = 0
    for it in items:
        eid = it["id"]
        layout = it.get("layout", "?")
        tp: Path = it["truth_path"]
        sp: Path = it["score_path"]
        if tp.suffix.lower() == ".krn":
            gt_voices, meta = parse_kern_satb(tp)
        else:
            gt_voices, meta = parse_musicxml_satb(tp)

        res = backend.recognize(Document(sp), RecognitionOptions(voice="satb", lyrics_mode="off"))
        sc = res.score
        xml = export_musicxml(sc)
        ET.fromstring(xml)
        errs = [d for d in sc.diagnostics if d.severity == "error"]

        if meta.get("key_fifths") is not None:
            key_tot += 1
            if sc.key.fifths == meta["key_fifths"]:
                key_ok += 1
        if meta.get("meter"):
            meter_tot += 1
            if sc.meter is not None and str(sc.meter) == meta["meter"]:
                meter_ok += 1

        if len(gt_voices) == 4 and len(sc.voices) == 4:
            vs = []
            for v, gt in zip(sc.voices, gt_voices):
                omr = [e.pitch.midi for e in v.events() if e.kind == "note" and e.pitch]
                vs.append((v.label, levenshtein_sim(omr, gt), len(omr), len(gt)))
            rows.append((eid, layout, vs, len(errs)))
            vstr = " ".join(f"{lb[0]}={s:.3f}({no}/{ng})" for lb, s, no, ng in vs)
            gt_k = f"{meta['key_fifths']:+d}" if meta.get("key_fifths") is not None else "?"
            gt_m = meta.get("meter") or "?"
            print(
                f"  {eid:24s} | {layout:7s} | key={sc.key.fifths:+d}({gt_k}) "
                f"meter={str(sc.meter):4s}({gt_m:4s}) | errs={len(errs):2d} | {vstr}"
            )
            if out_dbg:
                imgs = annotate(res)
                if imgs:
                    cv2.imwrite(str(out_dbg / f"{eid}_p1.png"), imgs[0])
        else:
            rows.append((eid, layout, [("S", 0.0, 0, len(gt_voices[0]) if gt_voices else 0)], len(errs)))
            print(
                f"  [mismatch] {eid:18s} | {layout:7s} | gt_v={len(gt_voices)} "
                f"omr_v={len(sc.voices)} errs={len(errs)}"
            )
            if out_dbg:
                imgs = annotate(res)
                if imgs:
                    cv2.imwrite(str(out_dbg / f"{eid}_p1.png"), imgs[0])

    if rows:
        all_v = [s for _, _, vs, _ in rows for _, s, _, _ in vs]
        tot_e = sum(e for _, _, _, e in rows)
        print(
            f"\n  SATB-OPEN SUMMARY ({len(rows)} scores): "
            f"Overall Mean={np.mean(all_v):.4f}, Key={key_ok}/{key_tot}, "
            f"Meter={meter_ok}/{meter_tot}, Total errs={tot_e}"
        )
        for lay in ("4-staff", "2-staff"):
            sub = [s for _, l, vs, _ in rows if l == lay for _, s, _, _ in vs]
            if sub:
                n_lay = sum(1 for _, l, _, _ in rows if l == lay)
                e_lay = sum(e for _, l, _, e in rows if l == lay)
                print(f"    {lay:8s} ({n_lay:2d} scores): Mean={np.mean(sub):.4f}, errs={e_lay}")
        for lb in ("Soprano", "Alto", "Tenor", "Bass"):
            vals = [s for _, _, vs, _ in rows for l, s, _, _ in vs if l == lb]
            if vals:
                print(f"    {lb:8s}: Mean={np.mean(vals):.4f}")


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
        default="mutopia,taize,open",
        help="Comma-separated subset of benchmarks to run: mutopia,taize,open",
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
    if "open" in selected:
        run_open(args.sources_dir / "satb-open", backend, args.debug_dir)


if __name__ == "__main__":
    main()
