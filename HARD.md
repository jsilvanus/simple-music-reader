# Benchmarks & Hard Cases

All external score corpora live **outside git** under `C:\Users\jsilv\musicus-data\sources\` (override with `--sources-dir` or `$MUSIC_READER_SOURCES`). Never commit PDFs, scanned pages, or MIDIs into this repository.

Baseline recorded at commit `HEAD` (`pytest -q`: `365 passed, 3 skipped`; Virsikirja baseline from `e2301c2`).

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

## 2. SATB Polyphony — `satb-open` (MusicXML), Mutopia Bach & Taizé

- **Corpora**:
  - `C:\Users\jsilv\musicus-data\sources\satb-open\` — 22 public-domain SATB scores pairing PDF or scanned PNG sheet music with exact 4-voice MusicXML (`.musicxml`/`.mxl`) ground truth: 11 four-staff open-score SATB (`albert_arien_1_01` MuseScore PDF + 9 CPDL LilyPond scores + `belknap_acton_scan.png`) and 11 two-staff grand-staff SATB (8 `Chorale-Corpus` Bach chorales + 2 CPDL 2-staff scores + `bach_B001_scan.png`).
  - `C:\Users\jsilv\musicus-data\sources\mutopia-bach-satb\` — 10 public-domain Bach `.pdf` + `.mid` pairs from Mutopia Project (4-staff open score `bwv-264`, 2-staff grand-staff chorales `bwv_269`, `Nun_komm.28`, `O_Haupt_voll_Blut`, keyboard works `BWV-510/511/512/691`, plus multi-page `bach_BWV_230_Lobet_den_Herrn_alle_Heiden`, `spiritus_domini_bach`).
  - `C:\Users\jsilv\musicus-data\sources\taize\` — 4 SATB pieces (`taize-alleluia`, `taize-sfinte-dumnezeule`, `taize-bogoroditse-dievo-1`, `taize-bogoroditse-dievo-2`).
- **Command**: `python tools/bench_satb.py` (or `--only open`, `--only mutopia`, `--only taize`)
- **Baseline**:
  - **`satb-open` (22 scores vs exact MusicXML)**: Mean **`0.9884`** (4-staff **`0.9933`**, 2-staff **`0.9834`**), Key **`22/22`**, Meter **`22/22`**, Total errors **`5`** (`S=0.9939`, `A=0.9793`, `T=0.9923`, `B=0.9879`; valid MusicXML 4.0).
  - **Mutopia 4-staff open score (`bwv-264`, exact 4-track MIDI)**: `0` errors, `S=1.000 (31/31)`, `A=0.978 (44/45)`, `T=1.000 (40/40)`, `B=1.000 (33/33)` (`148/149` exact notes; valid MusicXML 4.0).
  - **Mutopia 2-staff grand-staff chorales (`bwv_269`, `Nun_komm.28`, `O_Haupt_voll_Blut`)**: **`0` errors across all 4 short SATB chorales** (`Nun_komm.28` printed `4/4` meter detected; valid MusicXML 4.0). *(Note: 2-track Mutopia MIDIs expand repeats and duplicate held notes when split by onset tick, so `satb-open` MusicXML + error counts are the cleanest pitch metric on 2-staff chorales.)*
  - **Taizé SATB (all 4 pieces, 4 voices + valid MusicXML 4.0)**: **`0` errors across all 4 pieces** (`taize-alleluia`: `0` errors; `taize-sfinte-dumnezeule`: `0` errors; `taize-bogoroditse-dievo-1` & `-2`: `0` errors).
- **Open items**:
  - `satb-open` remaining 5 measure errors across 22 scores and multi-page choir + continuo scores (`--max-pages 0`).

## 3. Gregorian Chant — GregoBase, 1903 *Liber Usualis* Scans, Nikkolan psalmit

- **Corpora**:
  - `C:\Users\jsilv\musicus-data\sources\gregobase-liber\` — 30 public-domain GregorioTeX `.pdf` + exact `.gabc` ground-truth pairs from `gregobase.selapa.net`.
  - `C:\Users\jsilv\musicus-data\sources\liber-usualis-1903\` — 10 scanned pages (`lu1903_leaf*.jpg`) from Internet Archive `liberusualismiss00cath` (9 music pages / 67 4-line staves + 1 text-only page `leaf1080`).
  - `C:\Users\jsilv\musicus-data\sources\nikkolan-psalmit\Nikkolan psalmit.pdf` — 110 pages / 97 paired 4-line chant vs 5-line modern antiphon pages (247 4-line staves, pp. 9–110).
- **Commands**:
  - `python tools/bench_chant.py --only gregobase,liber` (fast, ~15 s)
  - `python tools/bench_chant.py` (includes full 110-page `Nikkolan psalmit.pdf`)
- **Baseline**:
  - **GregoBase *Liber Usualis* (30 chants vs exact GABC)**: Mean `0.9952`, Median `0.9983`, Min `0.9827`, `>= 0.90`: `30/30` (`15/30` exact `1.000`), `< 0.80`: `0/30`.
  - **1903 *Liber Usualis* scans (9 music pages / 67 staves)**: Confirmed clefs `62/67 (92.5%)` (`62/63 = 98.4%` of physically visible clefs; `100%` on 6/9 pages), `1788` recognized notes, `leaf1080` text page: `0/0`.
  - **`Nikkolan psalmit.pdf` (97 paired antiphons / 247 4-line staves)**: Confirmed clefs `247/247 (100.0%)`, Mean `0.9539`, Median `0.9615`, `>= 0.95`: `61`, `>= 0.90`: `85`, `< 0.85`: `3`.
- **Open items**:
  - 1903 scan `leaf0165` s5 half-clipped C4 clef in dark gutter shadow (needs local illumination-normalized binarization near dark edges; the other 4 unconfirmed staves have absent/cropped clefs in the scans themselves).
  - GregoBase remaining ~0.48% (~24 / 5,130 notes): rare 2-note vertical-column quilisma/liquescent edge cases (`gb_0075`, `gb_0600`, `gb_1000`, `gb_1700`) and deep ledger lines (`a..` in `gb_0600`).
  - `Nikkolan psalmit` lowest 3 pages (`p062`, `p011`, `p040`, `< 0.85`).
  - Camera-phone photo robustness (perspective warp, uneven lighting, curved pages).
