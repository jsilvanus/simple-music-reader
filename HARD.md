# Hard Cases (Virsikirja < 0.80 Benchmark)

Benchmark snapshot from `tools/compare_hymns.py --workers 8` across 751 evaluated Virsikirja hymns:
- Mean similarity: `0.9716` (median `1.0000`, `553` exact `1.000` matches, `319` `MEASURE_OVERFULL` errors)
- Remaining `< 0.80` hymns: **24** (`1` in `0.50–0.60`, `10` in `0.60–0.70`, `13` in `0.70–0.80`)

These 24 remaining sub-`0.80` hymns fall into two distinct groups:

## 1. OMR Edge Cases with `MEASURE_OVERFULL` Errors (9 hymns)

| Hymn | Sim | Audio / Score Notes | Errors | Observed Root Cause |
| :--- | :---: | :---: | :---: | :--- |
| `virsikirja-473` | 0.534 | 41 / 51 | 1 | Unbarred 4-part choral notation; repeated `F#4` notes merged in audio reference. |
| `virsikirja-961` | 0.660 | 40 / 57 | 2 | Two phantom standalone holes (`C55(1)` in m13, `A44(1)` in m16) from white pockets between a flag/rest, barline, and staff lines; `m13` `7/4`, `m16` `13/8` against `3/4` (actually `6/8`). |
| `virsikirja-952` | 0.667 | 38 / 69 | 4 | Antiphonal I/II layout with changing meters (`5/4`, `7/8`, `2/4`, `3/4`). |
| `virsikirja-074` | 0.681 | 65 / 59 | 2 | False mid-staff key change (`key=3`) in `m16` (`s4`), plus `3/2` measures (`m15`, `m16`) against `4/4`. |
| `virsikirja-384` | 0.683 | 59 / 55 | 2 | `m2` holds `17/16` (`A44(3/16)`) and `m5` holds `5/4` against `4/4`. |
| `virsikirja-955` | 0.703 | 25 / 30 | 3 | Mixed/irregular meter bars triggering `MEASURE_OVERFULL` (3 errors). |
| `virsikirja-415` | 0.765 | 19 / 29 | 2 | `m6` (`Bb44(7/8)`) and `m7` (`F44(7/8) G44(7/8)`) over-dotted (`9/4`, `7/4` against `6/4`). |
| `virsikirja-979` | 0.771 | 47 / 55 | 1 | `m10` holds `11/8` (`G#44(1/12) F#44(1/12) F#44(1/12)`) due to false unbracketed triplet / overfull bar. |
| `virsikirja-564` | 0.784 | 60 / 63 | 2 | `m10` holds `17/16` (`F44(3/16)`) and `m15` holds `3/2` (`C55(1/2) C55(1/2)`) against `4/4`. |

## 2. Clean OMR (`0` Errors) — Audio Reference / Alignment Ceiling (15 hymns)

These hymns already produce `0` OMR errors; their `< 0.80` similarity reflects `liturgos-musicus` YIN pitch-tracking, transposition/octave differences, stanza/repeat-count mismatches, or accompaniment differences rather than OMR failures:

| Hymn | Sim | Audio / Score Notes | Notes |
| :--- | :---: | :---: | :--- |
| `virsikirja-908` | 0.640 | 61 / 101 | 0 errors; audio/score length & repeat mismatch. |
| `virsikirja-168` | 0.654 | 53 / 38 | 0 errors; audio/transpose mismatch (37/38 notes + `:|` read). |
| `virsikirja-317` | 0.654 | 53 / 38 | 0 errors; same melody/audio mismatch as `168`. |
| `virsikirja-523` | 0.654 | 53 / 38 | 0 errors; same melody/audio mismatch as `168`. |
| `virsikirja-576` | 0.654 | 53 / 38 | 0 errors; same melody/audio mismatch as `168`. |
| `virsikirja-731` | 0.654 | 53 / 38 | 0 errors; same melody/audio mismatch as `168`. |
| `virsikirja-940` | 0.700 | 19 / 30 | 0 errors; audio note count / repeat mismatch. |
| `virsikirja-156` | 0.705 | 58 / 54 | 0 errors; audio/YIN alignment mismatch. |
| `virsikirja-968b` | 0.707 | 43 / 50 | 0 errors; audio/YIN alignment mismatch. |
| `virsikirja-557` | 0.714 | 53 / 53 | 0 errors; audio/YIN pitch-tracking mismatch. |
| `virsikirja-904` | 0.775 | 37 / 51 | 0 errors; audio/score length mismatch. |
| `virsikirja-514` | 0.789 | 37 / 46 | 0 errors; audio/score length mismatch. |
| `virsikirja-553` | 0.792 | 62 / 42 | 0 errors (`exp=60` with `:|` repeat); DTW/YIN ceiling. |
| `virsikirja-515` | 0.795 | 42 / 50 | 0 errors; audio/score length mismatch. |
| `virsikirja-814` | 0.795 | 41 / 50 | 0 errors; audio/score length mismatch. |
