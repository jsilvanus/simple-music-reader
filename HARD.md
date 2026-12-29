# Benchmarks & Hard Cases

All external score corpora live **outside git** under `C:\Users\jsilv\musicus-data\sources\` (override with `--sources-dir` or `$MUSIC_READER_SOURCES`). Never commit PDFs, scanned pages, or MIDIs into this repository.

Baseline recorded at commit `e2301c2` (`pytest -q`: `347 passed, 3 skipped`).

## 1. Monophonic Hymns — Virsikirja (751 hymns)

- **Corpus**: `C:\Users\jsilv\musicus-data\sources\virsikirja\`
- **Command**: `python tools/compare_hymns.py --workers 6`
- **Baseline**:
  - Mean similarity: `0.9827` (median `1.0000`, `621` exact `1.000` matches, `5` `MEASURE_OVERFULL` errors across 4 hymns — all 4 score `1.000` on pitch)
  - Remaining `< 0.80` hymns: **14** (**0** with OMR errors — all **14** have `0` OMR errors)

### Clean OMR (`0` Errors) — Audio Reference / Alignment Ceiling (14 hymns)

All remaining `< 0.80` hymns produce `0` OMR errors; their similarity reflects `liturgos-musicus` YIN pitch-tracking, transposition/octave differences, stanza/repeat-count mismatches, or accompaniment differences rather than OMR failures:
- `virsikirja-168` / `317` / `523` / `576` / `731` (`0.660`), `virsikirja-940` (`0.700`), `virsikirja-384` (`0.705`), `virsikirja-968b` (`0.707`), `virsikirja-156` (`0.729`), `virsikirja-557` (`0.735`), `virsikirja-564` (`0.784`), `virsikirja-553` (`0.792`), `virsikirja-515` / `814` (`0.795`).

*(Previously `< 0.80` hymns now at `0.80+`: `virsikirja-473` `0.534 -> 0.906`, `virsikirja-908` `0.640 -> 0.875`, `virsikirja-961` `0.660 -> 0.935`, `virsikirja-952` `0.667 -> 1.000`, `virsikirja-074` `0.681 -> 1.000`, `virsikirja-955` `0.703 -> 1.000`, `virsikirja-415` `0.765 -> 1.000`, `virsikirja-979` `0.771 -> 0.844`, `virsikirja-904` `0.775 -> 0.800`, `virsikirja-514` `0.789 -> 0.80+`.)*

## 2. SATB Polyphony — Mutopia Bach & Taizé

- **Corpora**:
  - `C:\Users\jsilv\musicus-data\sources\mutopia-bach-satb\` — 10 public-domain Bach `.pdf` + `.mid` pairs from Mutopia Project (4-staff open score `bwv-264`, 2-staff grand-staff chorales `bwv_269`, `Nun_komm.28`, `O_Haupt_voll_Blut`, keyboard works `BWV-510/511/512/691`, plus multi-page `bach_BWV_230_Lobet_den_Herrn_alle_Heiden`, `spiritus_domini_bach`).
  - `C:\Users\jsilv\musicus-data\sources\taize\` — 4 SATB pieces (`taize-alleluia`, `taize-sfinte-dumnezeule`, `taize-bogoroditse-dievo-1`, `taize-bogoroditse-dievo-2`).
- **Command**: `python tools/bench_satb.py`
- **Baseline**:
  - **Mutopia 4-staff open score (`bwv-264`, exact 4-track MIDI)**: `0` errors, `S=1.000 (31/31)`, `A=0.978 (44/45)`, `T=1.000 (40/40)`, `B=1.000 (33/33)` (`148/149` exact notes; valid MusicXML 4.0).
  - **Mutopia 2-staff grand-staff chorales (`bwv_269`, `Nun_komm.28`, `O_Haupt_voll_Blut`)**: `0`, `0`, and `1` OMR error respectively (`1` total across all 4 short SATB chorales; valid MusicXML 4.0). *(Note: 2-track Mutopia MIDIs expand repeats and duplicate held notes when split by onset tick, so error counts + per-measure checks are the cleanest metric on 2-staff chorales.)*
  - **Taizé SATB (all 4 pieces, 4 voices + valid MusicXML 4.0)**: `taize-sfinte-dumnezeule`: `0` errors; `taize-bogoroditse-dievo-1` & `-2`: `0` errors; `taize-alleluia`: `3` errors (`14` aligned bars across S/A/T/B — Alto m6 parenthesized cue note, Alto m10, Bass m4).
- **Open items**:
  - `taize-alleluia` remaining 3 measure errors (parenthesized cue note in Alto m6, Alto m10, Bass m4).
  - `O_Haupt_voll_Blut` remaining 1 error; multi-page choir + continuo scores (`--max-pages 0`).

## 3. Gregorian Chant — GregoBase, 1903 *Liber Usualis* Scans, Nikkolan psalmit

- **Corpora**:
  - `C:\Users\jsilv\musicus-data\sources\gregobase-liber\` — 30 public-domain GregorioTeX `.pdf` + exact `.gabc` ground-truth pairs from `gregobase.selapa.net`.
  - `C:\Users\jsilv\musicus-data\sources\liber-usualis-1903\` — 10 scanned pages (`lu1903_leaf*.jpg`) from Internet Archive `liberusualismiss00cath` (9 music pages / 67 4-line staves + 1 text-only page `leaf1080`).
  - `C:\Users\jsilv\musicus-data\sources\nikkolan-psalmit\Nikkolan psalmit.pdf` — 110 pages / 97 paired 4-line chant vs 5-line modern antiphon pages (247 4-line staves, pp. 9–110).
- **Commands**:
  - `python tools/bench_chant.py --only gregobase,liber` (fast, ~15 s)
  - `python tools/bench_chant.py` (includes full 110-page `Nikkolan psalmit.pdf`)
- **Baseline**:
  - **GregoBase *Liber Usualis* (30 chants vs exact GABC)**: Mean `0.9209`, Median `0.9249`, `>= 0.90`: `25/30`, `< 0.80`: `0/30` (min `0.866`).
  - **1903 *Liber Usualis* scans (9 music pages / 67 staves)**: Confirmed clefs `53/67 (79.1%)` (`100%` on `leaf0110`, `leaf0580`, `leaf0720`), `1746` recognized notes.
  - **`Nikkolan psalmit.pdf` (97 paired antiphons / 247 4-line staves)**: Confirmed clefs `247/247 (100.0%)`, Mean `0.9458`, Median `0.9615`, `>= 0.95`: `57`, `>= 0.90`: `78`.
- **Open items**:
  - Remaining `14/67` vintage 1903 scan clefs (heavy bleed-through, faded ink, ornate initial caps — needs local adaptive binarization / page-bleed suppression).
  - Remaining ~8% GregoBase pitch delta (tight compound neumes such as climacus/torculus resupinus, horizontal episema / mora dot duration semantics).
  - Camera-phone photo robustness (perspective warp, uneven lighting, curved pages).
