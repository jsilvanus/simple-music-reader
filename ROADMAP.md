# Roadmap

Ordered by what most improves *useful melodies from real church PDFs*.

1. **Run on real material.** Virsikirja PNG scores (751 hymns) benchmarked against `liturgos-musicus` audio (`0.965` mean / `1.000` median similarity) and `jpkirja.doc` crops documented in [KIRKKOKASIKIRJA.md](KIRKKOKASIKIRJA.md). Still needed: a local corpus of real **vector** church PDFs (with `.expected.abc` pairs for `test_real_pdfs.py`) to verify embedded music fonts.
2. ~~**Read the time signature.**~~ Done (stacked digits including `6/4`, `6/8`, `9/8`, `12/8`, `C`, `C|`, and mid-system time signatures; reconciles printed vs. inferred meter).
3. ~~**Slanted beams, beam groups of 3+, sixteenth beams, grace notes, triplets**~~ Done (single grace notes and 3:2 triplets; other tuplets and beamed grace notes are not)
   in `cv/symbols.py`.
4. ~~**Voices in one staff.**~~ Done for stacked heads (`--voice`, soprano/alto splitting).
5. ~~**Better melody-staff choice.**~~ Done in `backends/classical.py` (scores candidate staves by clef, lyric density below the staff, pitch range, and stem direction).
6. **Vector-first backend.** `VectorBackend` (`backends/vector.py` + `backends/smufl.py`, optional `pymupdf` extra) is implemented and verified on generated vector PDFs, with automatic fallback to `ClassicalBackend` on raster/image pages. Next: test on real church vector PDFs and mirror repeats/voltas/fermatas in `VectorBackend`.
7. **External OMR backends** (Audiveris, homr) behind `backends/base.py`, with a **MusicXML reader** into the IR. Decide the
   licensing story first (both are AGPL-3.0, see OMR.md); running them as separate processes is the usual route.
8. **Repeats, voltas, D.C./D.S., fermatas** (done in `ClassicalBackend`, IR, ABC/MusicXML export, and `Voice.expanded_events()`); **remaining:** mid-system key changes, mid-system clef changes, and minor-key detection.
9. **Lyrics alignment** (the crops already keep lyrics with the system; OCR of Finnish text and syllable alignment is
   separate work).
10. **Human correction UI** over the JSON (confidence and bounding boxes are already there).
11. **Packaging for anno-api**: a small HTTP/MCP wrapper or an npm script that calls `music-reader --bundle`, and a rule for
    where bundles are stored.
