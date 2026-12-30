#!/usr/bin/env python3
"""Benchmark Gregorian chant OMR against external corpora (never committed to git).

Corpora expected under ``--sources-dir`` (default: ``$MUSIC_READER_SOURCES`` or
``C:\\Users\\jsilv\\musicus-data\\sources``):

- ``gregobase-liber/``: GregoBase vector PDFs paired with exact ``.gabc`` ground truth.
- ``liber-usualis-1903/``: Scanned pages (``lu1903_*.jpg``) from the 1903 *Liber Usualis*.
- ``nikkolan-psalmit/Nikkolan psalmit.pdf``: 4-line chant vs 5-line modern antiphon pairs (pp. 9-110).

Usage::

    python tools/bench_chant.py
    python tools/bench_chant.py --only gregobase,liber
    python tools/bench_chant.py --only nikkola --debug-dir /tmp/chant_dbg
"""
from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from music_reader.assemble import CLEF_BASE
from music_reader.backends import RecognitionOptions, get_backend
from music_reader.debug import annotate
from music_reader.ir import Pitch
from music_reader.pdfinput import Document

DEFAULT_SOURCES_DIR = Path(
    os.environ.get("MUSIC_READER_SOURCES", r"C:\Users\jsilv\musicus-data\sources")
)

# GABC pitch letters: a=-3, b=-2, c=-1, d=0 (line 1) .. j=6 (line 4) .. m=9
GABC_POS = {ch: i - 3 for i, ch in enumerate("abcdefghijklm")}


def parse_gabc_pitches(gabc_text: str) -> tuple[list[int], list[str], list[str]]:
    """Parse exact MIDI pitch sequence, pitch names, and clefs from a Gregorio GABC file."""
    body = gabc_text.split("%%", 1)[1] if "%%" in gabc_text else gabc_text
    body = re.sub(r"%[^\n]*", "", body)
    clef = "c4"
    key_b_flat = False
    active_acc: dict[int, int] = {}
    midis: list[int] = []
    names: list[str] = []
    clefs: list[str] = []

    for m in re.finditer(r"\(([^)]*)\)", body):
        tok = re.sub(r"\[[^\]]*\]", "", m.group(1))
        i = 0
        n = len(tok)
        while i < n:
            ch = tok[i]
            mc = re.match(r"([cf])(b?)([1-4])", tok[i:])
            if mc:
                clef = f"{mc.group(1)}{mc.group(3)}"
                key_b_flat = bool(mc.group(2))
                clefs.append(f"{mc.group(1)}{mc.group(2)}{mc.group(3)}")
                active_acc.clear()
                i += mc.end()
                continue
            if ch in (",", ";", ":"):
                if ch in (";", ":"):
                    active_acc.clear()
                i += 1
                continue
            if ch in ("z", "Z", " ", "\t", "\n", "\r", "/", "!", "@"):
                i += 1
                continue
            if ch.lower() in GABC_POS:
                pos = GABC_POS[ch.lower()]
                nxt = tok[i + 1] if i + 1 < n else ""
                if nxt == "+":
                    # Manual custos
                    i += 2
                    continue
                if nxt == "x":
                    active_acc[CLEF_BASE[clef] + pos] = -1
                    i += 2
                    continue
                if nxt == "y":
                    active_acc[CLEF_BASE[clef] + pos] = 0
                    i += 2
                    continue
                if nxt == "#":
                    active_acc[CLEF_BASE[clef] + pos] = 1
                    i += 2
                    continue
                d = CLEF_BASE[clef] + pos
                if d in active_acc:
                    alt = active_acc[d]
                elif key_b_flat and (d % 7 == 6):
                    alt = -1
                else:
                    alt = 0
                p = Pitch.from_diatonic(d, alt)
                midis.append(p.midi)
                names.append(str(p))
                i += 1
                while i < n and tok[i] in "~<>vVsSwWoOq'_rR.0123456789":
                    i += 1
                continue
            i += 1
    return midis, names, clefs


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


def best_shift_sim(a: list[int], b: list[int]) -> tuple[float, int]:
    """Check common transposition shifts to distinguish clef errors from note errors."""
    best, best_sh = levenshtein_sim(a, b), 0
    for sh in (-12, -7, -5, -4, -3, -2, 2, 3, 4, 5, 7, 12):
        s = levenshtein_sim([x + sh for x in a], b)
        if s > best:
            best, best_sh = s, sh
    return best, best_sh


def transposition_invariant_sim(a: list[int], b: list[int]) -> float:
    """Best pitch-sequence similarity across shifts in [-15, +15] semitones."""
    if not a or not b:
        return 0.0
    best = 0.0
    shifts = sorted({x - y for x in a[:8] for y in b[:8] if -15 <= x - y <= 15})
    for sh in shifts:
        sim = levenshtein_sim([x - sh for x in a], b)
        if sim > best:
            best = sim
    return best


def run_gregobase(gb_dir: Path, backend, debug_dir: Path | None = None) -> None:
    print("=== 1. GREGOBASE LIBER USUALIS (VECTOR PDF vs EXACT GABC) ===")
    if not gb_dir.is_dir():
        print(f"  [skip] Directory not found: {gb_dir}")
        return
    pdfs = sorted(gb_dir.glob("*.pdf"))
    if not pdfs:
        print(f"  [skip] No PDF files in {gb_dir}")
        return

    out_dbg = (debug_dir / "gregobase") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    rows = []
    for pdf_path in pdfs:
        gabc_path = pdf_path.with_suffix(".gabc")
        if not gabc_path.exists():
            continue
        gabc_txt = gabc_path.read_text(encoding="utf-8", errors="ignore")
        m_name = re.search(r"^name:\s*(.+?);", gabc_txt, re.M)
        name = m_name.group(1).strip() if m_name else pdf_path.stem
        gt_midis, _gt_names, gt_clefs = parse_gabc_pitches(gabc_txt)
        if len(gt_midis) < 5:
            continue
        doc = Document(pdf_path)
        res = backend.recognize(doc, RecognitionOptions(notation="auto", lyrics_mode="off"))
        sc = res.score
        omr_midis = [
            e.pitch.midi for e in sc.melody.events() if e.kind == "note" and e.pitch
        ] if sc.melody else []
        staves4 = [
            st for p in sc.pages for sys in p.systems for st in sys.staves if len(st.lines) == 4
        ]
        staves_all = [
            st for p in sc.pages for sys in p.systems for st in sys.staves
        ]
        exact_sim = levenshtein_sim(omr_midis, gt_midis)
        shift_sim, sh = best_shift_sim(omr_midis, gt_midis)
        clefs_det = [(st.clef, st.clef_confirmed) for st in staves4]
        rows.append((pdf_path.stem, name, exact_sim, shift_sim, sh, len(gt_midis), len(omr_midis)))
        print(
            f"  {pdf_path.stem} | exact={exact_sim:.3f} (sh={sh:+d}:{shift_sim:.3f}) | "
            f"gt={len(gt_midis):3d} omr={len(omr_midis):3d} | "
            f"st4={len(staves4)}/{len(staves_all)} | gt_clef={gt_clefs[:2]} det={clefs_det[:2]} | {name[:32]}"
        )
        if out_dbg and exact_sim < 0.88:
            imgs = annotate(res)
            if imgs:
                cv2.imwrite(str(out_dbg / f"{pdf_path.stem}_p1.png"), imgs[0])

    if rows:
        ex_vals = [r[2] for r in rows]
        sh_vals = [r[3] for r in rows]
        print(f"\n  GREGOBASE SUMMARY ({len(rows)} chants):")
        print(
            f"    Exact pitch sim:   Mean={np.mean(ex_vals):.4f}, Median={np.median(ex_vals):.4f}, "
            f"Min={min(ex_vals):.4f}, >=0.90={sum(v >= 0.90 for v in ex_vals)}, "
            f"<0.80={sum(v < 0.80 for v in ex_vals)}"
        )
        print(
            f"    Shifted pitch sim: Mean={np.mean(sh_vals):.4f}, Median={np.median(sh_vals):.4f}"
        )


def run_liber_scans(lu_dir: Path, backend, debug_dir: Path | None = None) -> None:
    print("\n=== 2. 1903 LIBER USUALIS SCANNED PAGES (ARCHIVE.ORG) ===")
    if not lu_dir.is_dir():
        print(f"  [skip] Directory not found: {lu_dir}")
        return
    images = sorted(list(lu_dir.glob("*.jpg")) + list(lu_dir.glob("*.png")))
    if not images:
        print(f"  [skip] No scan images in {lu_dir}")
        return

    out_dbg = (debug_dir / "liber_scans") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    tot_st4 = 0
    tot_conf = 0
    tot_notes = 0
    music_pages = 0
    for img_path in images:
        doc = Document(img_path)
        res = backend.recognize(doc, RecognitionOptions(notation="auto", lyrics_mode="off"))
        sc = res.score
        staves4 = [
            st for p in sc.pages for sys in p.systems for st in sys.staves if len(st.lines) == 4
        ]
        staves_all = [
            st for p in sc.pages for sys in p.systems for st in sys.staves
        ]
        notes = [e for e in sc.melody.events() if e.kind == "note"] if sc.melody else []
        clefs = [(st.clef, st.clef_confirmed) for st in staves4]
        conf_n = sum(1 for _, ok in clefs if ok)
        if staves4:
            music_pages += 1
            tot_st4 += len(staves4)
            tot_conf += conf_n
            tot_notes += len(notes)
        print(
            f"  {img_path.name:20s} | notation={sc.notation:6s} | "
            f"st4={len(staves4)}/{len(staves_all)} | conf={conf_n}/{len(staves4)} | "
            f"notes={len(notes):3d} | clefs={clefs[:6]}"
        )
        if out_dbg:
            imgs = annotate(res)
            if imgs:
                cv2.imwrite(str(out_dbg / f"{img_path.stem}_ann.png"), imgs[0])

    pct = 100.0 * tot_conf / max(1, tot_st4)
    print(
        f"\n  1903 LIBER SCANS SUMMARY ({music_pages} music pages / {len(images)} total): "
        f"Confirmed clefs={tot_conf}/{tot_st4} ({pct:.1f}%), Notes={tot_notes}"
    )


def run_nikkola(nikkola_dir: Path, backend, debug_dir: Path | None = None) -> None:
    print("\n=== 3. NIKKOLAN PSALMIT (4-LINE CHANT vs 5-LINE MODERN ANTIPHONS) ===")
    pdf_path = nikkola_dir / "Nikkolan psalmit.pdf"
    if not pdf_path.exists():
        print(f"  [skip] PDF not found: {pdf_path}")
        return

    out_dbg = (debug_dir / "nikkola") if debug_dir else None
    if out_dbg:
        out_dbg.mkdir(parents=True, exist_ok=True)

    doc = Document(pdf_path)
    clef_counts: Counter[tuple[str, bool]] = Counter()
    sims: list[tuple[int, float, int, int]] = []
    for pg in range(9, len(doc) + 1):
        res = backend.recognize(doc, RecognitionOptions(pages=[pg], lyrics_mode="off"))
        s = res.score
        st4 = [st for p in s.pages for sys in p.systems for st in sys.staves if len(st.lines) == 4]
        st5 = [st for p in s.pages for sys in p.systems for st in sys.staves if len(st.lines) == 5]
        for st in st4:
            clef_counts[(st.clef, st.clef_confirmed)] += 1
        if len(st4) >= 2 and len(st5) >= 2 and s.melody:
            s5_sys = {
                sys.index for p in s.pages for sys in p.systems
                if sys.staves and len(sys.staves[0].lines) == 5
            }
            s4_sys = {
                sys.index for p in s.pages for sys in p.systems
                if sys.staves and len(sys.staves[0].lines) == 4
            }
            s5_ant = sorted(s5_sys)[:-1]
            s4_ant = sorted(s4_sys)[:-1]
            m5 = [
                e.pitch.midi for e in s.melody.events()
                if e.kind == "note" and e.pitch and e.source and e.source.system in s5_ant
            ]
            m4 = [
                e.pitch.midi for e in s.melody.events()
                if e.kind == "note" and e.pitch and e.source and e.source.system in s4_ant
            ]
            if len(m5) >= 6 and len(m4) >= 6:
                sims.append((pg, transposition_invariant_sim(m5, m4), len(m5), len(m4)))

    conf_n = sum(v for (_c, ok), v in clef_counts.items() if ok)
    tot_n = sum(clef_counts.values())
    print(f"  4-line clefs: {dict(clef_counts)}")
    print(f"  Confirmed 4-line clefs: {conf_n}/{tot_n} ({100.0 * conf_n / max(1, tot_n):.1f}%)")
    if sims:
        vals = [x[1] for x in sims]
        print(f"  Antiphon 4-line vs 5-line pitch similarity ({len(sims)} pages):")
        print(
            f"    Mean={np.mean(vals):.4f}, Median={np.median(vals):.4f}, "
            f">=0.95={sum(v >= 0.95 for v in vals)}, >=0.90={sum(v >= 0.90 for v in vals)}, "
            f"<0.85={sum(v < 0.85 for v in vals)}"
        )
        print("  Lowest 10 pages:")
        for pg, sim, n5, n4 in sorted(sims, key=lambda x: x[1])[:10]:
            print(f"    p{pg:03d}: sim={sim:.3f} n_mod={n5:2d} n_chant={n4:2d}")
            if out_dbg and sim < 0.88:
                res = backend.recognize(doc, RecognitionOptions(pages=[pg], lyrics_mode="off"))
                imgs = annotate(res)
                if imgs:
                    cv2.imwrite(str(out_dbg / f"p{pg:03d}.png"), imgs[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gregorian chant OMR against external corpora.")
    parser.add_argument(
        "--sources-dir",
        type=Path,
        default=DEFAULT_SOURCES_DIR,
        help="Root directory containing external benchmark corpora (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="gregobase,liber,nikkola",
        help="Comma-separated subset of benchmarks to run: gregobase,liber,nikkola",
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

    if "gregobase" in selected:
        run_gregobase(args.sources_dir / "gregobase-liber", backend, args.debug_dir)
    if "liber" in selected:
        run_liber_scans(args.sources_dir / "liber-usualis-1903", backend, args.debug_dir)
    if "nikkola" in selected:
        run_nikkola(args.sources_dir / "nikkolan-psalmit", backend, args.debug_dir)


if __name__ == "__main__":
    main()
