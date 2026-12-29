# Hard Cases (Virsikirja < 0.80 Benchmark)

Benchmark snapshot from `tools/compare_hymns.py --workers 6` across 751 evaluated Virsikirja hymns:
- Mean similarity: `0.9826` (median `1.0000`, `620` exact `1.000` matches, `5` `MEASURE_OVERFULL` errors across 4 hymns — all 4 score `1.000` on pitch)
- Remaining `< 0.80` hymns: **14** (**0** with OMR errors — all **14** have `0` OMR errors)

## 1. Clean OMR (`0` Errors) — Audio Reference / Alignment Ceiling (14 hymns)

All remaining `< 0.80` hymns produce `0` OMR errors; their similarity reflects `liturgos-musicus` YIN pitch-tracking, transposition/octave differences, stanza/repeat-count mismatches, or accompaniment differences rather than OMR failures:
- `virsikirja-168` / `317` / `523` / `576` / `731` (`0.660`), `virsikirja-940` (`0.700`), `virsikirja-384` (`0.705`), `virsikirja-968b` (`0.707`), `virsikirja-156` (`0.729`), `virsikirja-557` (`0.735`), `virsikirja-564` (`0.784`), `virsikirja-553` (`0.792`), `virsikirja-515` / `814` (`0.795`).

*(Previously `< 0.80` hymns now at `0.80+`: `virsikirja-473` `0.534 -> 0.906`, `virsikirja-908` `0.640 -> 0.875`, `virsikirja-961` `0.660 -> 0.935`, `virsikirja-952` `0.667 -> 1.000`, `virsikirja-074` `0.681 -> 1.000`, `virsikirja-955` `0.703 -> 1.000`, `virsikirja-415` `0.765 -> 1.000`, `virsikirja-979` `0.771 -> 0.844`, `virsikirja-904` `0.775 -> 0.800`, `virsikirja-514` `0.789 -> 0.80+`.)*
