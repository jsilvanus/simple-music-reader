"""music-reader command line."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .bundle import write_bundle
from .backends import BACKENDS, RecognitionOptions, get_backend
from .crops import write_crops
from .debug import write_debug
from .export import EXPORTERS, EXTENSIONS, export
from .export.midi import export_midi_bytes
from .pdfinput import Document


def _pages(text: str | None):
    if not text:
        return None
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="music-reader", description="Extract a melody from a sheet-music PDF.")
    p.add_argument("input", nargs="*", help="PDF or image file(s) (multiple inputs are combined in order)")
    p.add_argument("--ui", action="store_true", help="launch the local PDF-drop and correction web UI")
    p.add_argument("--port", type=int, default=8765, help="port for --ui (default: 8765)")
    p.add_argument("-o", "--output", help="output file (default: standard output)")
    p.add_argument("-f", "--format", default=None, choices=sorted(list(EXPORTERS) + ["midi"]), help="output format (default: abc, or from --output extension)")
    p.add_argument("--debug", metavar="DIR", help="write annotated page images, debug.pdf and diagnostics.txt to DIR")
    p.add_argument("--crops", metavar="DIR", help="write one image per detected system (notation as printed) and crops.json to DIR")
    p.add_argument("--crop-dpi", type=float, help="resolution of the system crops (re-renders vector PDFs)")
    p.add_argument("--bundle", metavar="DIR", help="write melody.abc, melody.musicxml, melody.json, score.json, crops/ and manifest.json to DIR (for anno-api)")
    p.add_argument("--staff", type=int, help="1-based staff within each system that carries the melody")
    p.add_argument("--voice", choices=["top", "bottom", "all", "satb"], default="top",
                   help="which voice to extract: top (default), bottom, or all/satb for multi-voice SATB output")
    p.add_argument("--meter", help="time signature, e.g. 3/4 (overrides the printed one that is read from the image)")
    p.add_argument("--key", help="key, e.g. G or Em (overrides the detected key signature)")
    p.add_argument("--title", help="title for the output")
    p.add_argument("--pages", help="pages to read, e.g. 1-3 or 1,3")
    p.add_argument("--dpi", type=float, help="render resolution (default: chosen from the staff size)")
    p.add_argument("--lyrics", help="path to a text file with lyrics to align to the melody")
    p.add_argument("--lyrics-mode", choices=["auto", "pdf", "ocr", "off"], default="auto",
                   help="automatic lyrics extraction mode: auto (PDF text then OCR), pdf, ocr, or off")
    p.add_argument("--verse", type=int, default=1, help="1-based verse number to align from --lyrics (default: 1)")
    p.add_argument("--backend", default="classical", choices=sorted(BACKENDS))
    p.add_argument("--camera", action="store_true", help="enable camera-photo preprocessing (wide tilt, perspective, shadow removal)")
    p.add_argument("--notation", choices=["auto", "modern", "chant"], default="auto",
                   help="notation style: auto (default), modern, or chant")
    p.add_argument("--strict", action="store_true", help="exit with status 2 if any error-level diagnostic remains")
    p.add_argument("--version", action="version", version=f"music-reader {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.ui:
        from .ui import serve_ui
        serve_ui(port=args.port)
        return 0
    if not args.input:
        sys.stderr.write("error: input file is required unless --ui is given\n")
        return 2
    fmt = args.format
    if fmt is None and args.output:
        ext = Path(args.output).suffix.lstrip(".").lower()
        if ext in ("mid", "midi"):
            fmt = "midi"
        else:
            fmt = next((n for n, e in EXTENSIONS.items() if e == ext), None)
    fmt = fmt or "abc"
    doc = Document(args.input[0] if len(args.input) == 1 else args.input)
    lyrics_text = Path(args.lyrics).read_text(encoding="utf-8") if args.lyrics else None
    opts = RecognitionOptions(staff=args.staff, meter=args.meter, key=args.key, title=args.title or Path(args.input[0]).stem,
                              dpi=args.dpi, pages=_pages(args.pages), voice=args.voice,
                              lyrics_text=lyrics_text, lyrics_verse=args.verse, lyrics_mode=args.lyrics_mode,
                              camera=args.camera, notation=args.notation)
    result = get_backend(args.backend).recognize(doc, opts)
    if fmt == "midi":
        midi_data = export_midi_bytes(result.score, title=opts.title)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(midi_data)
        else:
            sys.stdout.buffer.write(midi_data)
    else:
        text = export(result.score, fmt, title=opts.title)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    if args.debug:
        write_debug(result, args.debug)
    if args.crops:
        write_crops(result, doc, args.crops, dpi=args.crop_dpi)
    if args.bundle:
        write_bundle(result, doc, args.bundle, title=opts.title, crop_dpi=args.crop_dpi or 300)
    for d in result.score.diagnostics:
        if d.severity != "info":
            print(d, file=sys.stderr)
    return 2 if args.strict and result.score.has_errors() else 0


if __name__ == "__main__":
    raise SystemExit(main())
