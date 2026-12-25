# Hard Cases (Virsikirja < 0.80 Benchmark)

Benchmark snapshot from `tools/compare_hymns.py --workers 8` across 751 evaluated Virsikirja hymns:
- Mean similarity: `0.9783` (median `1.0000`, `598` exact `1.000` matches, `213` `MEASURE_OVERFULL` errors)
- Remaining `< 0.80` hymns: **18** (only **2** with OMR errors; **16** with `0` OMR errors)

## 1. Remaining `< 0.80` Hymns with `MEASURE_OVERFULL` Errors (2 hymns)

| Hymn | Sim | Errors | Observed Root Cause |
| :--- | :---: | :---: | :--- |
| `virsikirja-473` | 0.534 | 1 | Unbarred 4-part choral notation; repeated `F#4` notes merged in audio reference. |
| `virsikirja-955` | 0.703 | 3 | Mixed/irregular meter bars triggering `MEASURE_OVERFULL`. |

## 2. Clean OMR (`0` Errors) — Audio Reference / Alignment Ceiling (16 hymns)

These hymns produce `0` OMR errors; their `< 0.80` similarity reflects `liturgos-musicus` YIN pitch-tracking, transposition/octave differences, stanza/repeat-count mismatches, or accompaniment differences rather than OMR failures:
- `virsikirja-908` (`0.640`), `virsikirja-168` / `317` / `523` / `576` / `731` (`0.654`), `virsikirja-940` (`0.700`), `virsikirja-156` (`0.705`), `virsikirja-384` (`0.705`), `virsikirja-968b` (`0.707`), `virsikirja-557` (`0.714`), `virsikirja-904` (`0.775`), `virsikirja-564` (`0.784`), `virsikirja-514` (`0.789`), `virsikirja-553` (`0.792`), `virsikirja-515` / `814` (`0.795`).

*(Previously `< 0.80` hymns now at `0.80+`: `virsikirja-961` `0.660 -> 0.935`, `virsikirja-074` `0.681 -> 1.000`, `virsikirja-979` `0.771 -> 0.844`, `virsikirja-415` `0.765 -> 1.000`, `virsikirja-952` `0.667 -> 0.820`.)*
