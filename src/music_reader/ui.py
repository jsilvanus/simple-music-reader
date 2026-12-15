"""Local browser UI (ROADMAP #10): drop a PDF/image, inspect annotated pages, edit notes/meter/key/lyrics, and export."""
from __future__ import annotations

import base64
from dataclasses import fields as dataclass_fields
from fractions import Fraction
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
from typing import Any
import webbrowser

import cv2

from .backends import BACKENDS, RecognitionOptions, get_backend
from .debug import annotate
from .export import export
from .ir import Event, KeySignature, Measure, Meter, Pitch, Score, Voice
from .pdfinput import Document

_PITCH_RE = re.compile(r"^([A-Ga-g])(#|b|n)?(\d)$")
_ALTER_MAP = {"#": 1, "b": -1, "n": 0, None: 0}


def _parse_pitch(text: str) -> Pitch:
    m = _PITCH_RE.match(text.strip())
    if not m:
        raise ValueError(f"Invalid pitch: {text!r}")
    step, acc, octv = m.groups()
    return Pitch(step.upper(), int(octv), _ALTER_MAP[acc])


def score_to_payload(score: Score, pages_b64: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Serialize a Score into the JSON structure consumed by the correction UI."""
    voice = score.melody
    events_out = []
    if voice is not None:
        for m in voice.measures:
            for idx, ev in enumerate(m.events):
                events_out.append({
                    "measure": m.index + 1,
                    "index": idx,
                    "kind": ev.kind,
                    "pitch": str(ev.pitch) if ev.pitch else "",
                    "duration": str(ev.duration),
                    "confidence": round(float(ev.confidence), 3),
                    "lyrics": list(ev.lyrics),
                    "repeat_start": bool(m.repeat_start and idx == 0),
                    "repeat_end": bool(m.repeat_end and idx == len(m.events) - 1),
                    "fermata": bool(ev.fermata),
                    "bbox": list(ev.source.bbox) if ev.source and ev.source.bbox else None,
                    "page": ev.source.page if ev.source else 1,
                })
    return {
        "title": score.metadata.get("title", "Untitled"),
        "meter": str(score.meter) if score.meter else "",
        "key": f"{score.key.tonic}{'m' if score.key.mode == 'minor' else ''}",
        "needs_review": any(d.severity != "info" for d in score.diagnostics),
        "diagnostics": [{"severity": d.severity, "code": d.code, "message": d.message} for d in score.diagnostics],
        "events": events_out,
        "abc": export(score, "abc"),
        "musicxml": export(score, "musicxml"),
        "melody_json": export(score, "melody"),
        "pages": pages_b64 or [],
    }


def payload_to_score(data: dict[str, Any]) -> Score:
    """Rebuild a Score IR from edited UI rows so ABC/MusicXML/JSON stay valid."""
    meter = Meter.parse(data["meter"]) if data.get("meter") else None
    key = KeySignature.parse(data["key"]) if data.get("key") else KeySignature(0)
    measures_map: dict[int, Measure] = {}
    for row in data.get("events", []):
        m_idx = max(0, int(row.get("measure", 1)) - 1)
        m = measures_map.setdefault(m_idx, Measure(m_idx))
        if row.get("repeat_start"):
            m.repeat_start = True
        if row.get("repeat_end"):
            m.repeat_end = True
        kind = row.get("kind", "note")
        dur = Fraction(str(row.get("duration", "1/4")))
        pitch = _parse_pitch(row["pitch"]) if kind == "note" and row.get("pitch") else None
        lyrics = [str(s) for s in row.get("lyrics", []) if str(s) != ""]
        m.events.append(Event(
            kind="note" if pitch is not None else "rest",
            duration=dur,
            pitch=pitch,
            onset=m.duration,
            measure=m_idx,
            confidence=float(row.get("confidence", 1.0)),
            lyrics=lyrics,
            fermata=bool(row.get("fermata", False)),
        ))
    voice = Voice("1", "melody", [measures_map[k] for k in sorted(measures_map)])
    return Score(voices=[voice], key=key, meter=meter, metadata={"title": data.get("title", "Untitled")})


def recognize_bytes(filename: str, raw: bytes, opts_dict: dict[str, Any]) -> dict[str, Any]:
    """Run recognition on uploaded PDF/image bytes and return the UI payload."""
    suffix = Path(filename or "upload.pdf").suffix or ".pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        p = Path(td) / f"input{suffix}"
        p.write_bytes(raw)
        doc = Document(p)
        valid_fields = {f.name for f in dataclass_fields(RecognitionOptions)}
        kw: dict[str, Any] = {
            "title": opts_dict.get("title") or Path(filename).stem or "Untitled",
            "voice": opts_dict.get("voice") or "top",
        }
        if opts_dict.get("meter"):
            kw["meter"] = opts_dict["meter"]
        if opts_dict.get("key"):
            kw["key"] = opts_dict["key"]
        if opts_dict.get("lyrics"):
            kw["lyrics_text"] = opts_dict["lyrics"]
        if "camera" in valid_fields and opts_dict.get("camera"):
            kw["camera"] = True
        backend_name = opts_dict.get("backend") or "classical"
        res = get_backend(backend_name).recognize(doc, RecognitionOptions(**kw))
        pages_b64 = []
        for idx, bgr in enumerate(annotate(res), start=1):
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                h, w = bgr.shape[:2]
                pages_b64.append({
                    "page": idx,
                    "width": w,
                    "height": h,
                    "data_url": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
                })
        return score_to_payload(res.score, pages_b64)


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>simple-music-reader | Review &amp; Correction UI</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f7f8fa;
      --surface: #ffffff;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #59636e;
      --accent: #0969da;
      --warn: #9a6700;
      --err: #cf222e;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0d1117;
        --surface: #161b22;
        --border: #30363d;
        --text: #e6edf3;
        --muted: #8b949e;
        --accent: #4493f8;
        --warn: #d29922;
        --err: #f85149;
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    header, main { max-inline-size: 1200px; margin-inline: auto; padding: 1rem 1.25rem; }
    header { border-block-end: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: baseline; justify-content: space-between; }
    h1 { font-size: 1.35rem; margin: 0; }
    h2 { font-size: 1.05rem; margin: 0 0 0.75rem; }
    .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; margin-block-end: 1rem; }
    .dropzone { border: 2px dashed var(--border); border-radius: 8px; padding: 1.25rem; text-align: center; cursor: pointer; transition: border-color 0.15s; }
    .dropzone.active { border-color: var(--accent); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.75rem; margin-block: 0.75rem; }
    .field { display: flex; flex-direction: column; gap: 0.25rem; }
    label { font-size: 0.875rem; font-weight: 600; }
    input, select, textarea, button { font: inherit; font-size: max(1rem, 1em); padding: 0.45rem 0.6rem; border: 1px solid var(--border); border-radius: 6px; background: var(--surface); color: var(--text); min-height: 40px; }
    button { cursor: pointer; background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
    button[type="button"].secondary { background: transparent; color: var(--text); border-color: var(--border); }
    button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [tabindex="0"]:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
    .actions { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-block-start: 0.75rem; }
    .status { font-size: 0.9rem; color: var(--muted); min-height: 1.4em; margin-block-start: 0.5rem; }
    .split { display: grid; grid-template-columns: 1fr; gap: 1rem; }
    @media (min-width: 900px) { .split { grid-template-columns: 1.1fr 1fr; } }
    .table-wrapper { overflow: auto; max-inline-size: 100%; max-block-size: min(520px, 70vh); container-type: inline-size; border: 1px solid var(--border); border-radius: 6px; }
    table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem; }
    thead { position: sticky; inset-block-start: 0; z-index: 1; background: var(--surface); }
    th, td { padding: 0.4rem 0.5rem; border-block-end: 1px solid var(--border); text-align: start; }
    td input { width: 100%; min-height: 34px; padding: 0.25rem 0.4rem; font-size: 0.9rem; }
    .low-conf { color: var(--err); font-weight: 700; }
    img.preview { max-width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; display: block; margin-block-end: 0.75rem; }
    pre { overflow: auto; max-block-size: 280px; background: var(--bg); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border); font-size: 0.85rem; }
    ul.diags { margin: 0; padding-inline-start: 1.25rem; font-size: 0.9rem; }
    .diag-error { color: var(--err); }
    .diag-warning { color: var(--warn); }
  </style>
</head>
<body>
  <header>
    <h1>simple-music-reader</h1>
    <span>Drop a PDF or image, review notes, and export corrected ABC / MusicXML / JSON</span>
  </header>
  <main>
    <section class="panel" aria-labelledby="upload-heading">
      <h2 id="upload-heading">1. Input Score</h2>
      <form id="recognize-form">
        <div id="dropzone" class="dropzone" tabindex="0" role="button" aria-label="Drop a PDF or image file here, or press Enter to choose a file">
          <p>Drop a sheet-music PDF, PNG, or JPG here, or choose a file below.</p>
          <label for="file-input">Score file</label>
          <input id="file-input" name="file" type="file" accept=".pdf,.png,.jpg,.jpeg">
        </div>
        <div class="grid">
          <div class="field">
            <label for="backend-select">Backend</label>
            <select id="backend-select" name="backend">
              <option value="classical">classical</option>
              <option value="vector">vector</option>
            </select>
          </div>
          <div class="field">
            <label for="voice-select">Voice</label>
            <select id="voice-select" name="voice">
              <option value="top">top</option>
              <option value="bottom">bottom</option>
            </select>
          </div>
          <div class="field">
            <label for="meter-input">Meter override</label>
            <input id="meter-input" name="meter" type="text" placeholder="e.g. 4/4">
          </div>
          <div class="field">
            <label for="key-input">Key override</label>
            <input id="key-input" name="key" type="text" placeholder="e.g. G or Em">
          </div>
        </div>
        <div class="field">
          <label for="lyrics-input">Optional lyrics (for forced alignment)</label>
          <textarea id="lyrics-input" name="lyrics" rows="2" placeholder="Paste Finnish lyrics text..."></textarea>
        </div>
        <div class="actions">
          <button id="run-btn" type="submit">Recognize Score</button>
        </div>
        <div id="status" class="status" role="status" aria-live="polite"></div>
      </form>
    </section>

    <section id="results-section" class="panel" hidden aria-labelledby="results-heading">
      <h2 id="results-heading">2. Review &amp; Correct</h2>
      <div class="grid">
        <div class="field">
          <label for="edit-meter">Recognized meter</label>
          <input id="edit-meter" type="text">
        </div>
        <div class="field">
          <label for="edit-key">Recognized key</label>
          <input id="edit-key" type="text">
        </div>
      </div>
      <div class="split">
        <div>
          <h3>Annotated Page(s)</h3>
          <div id="pages-container"></div>
          <h3>Diagnostics</h3>
          <ul id="diags-list" class="diags"></ul>
        </div>
        <div>
          <h3>Notes &amp; Lyrics</h3>
          <div class="table-wrapper" tabindex="0" role="region" aria-label="Recognized notes table">
            <table>
              <thead>
                <tr>
                  <th>Bar</th>
                  <th>Pitch</th>
                  <th>Dur</th>
                  <th>Lyric</th>
                  <th>Conf</th>
                </tr>
              </thead>
              <tbody id="notes-tbody"></tbody>
            </table>
          </div>
          <div class="actions">
            <button id="apply-btn" type="button">Apply Edits &amp; Regenerate</button>
            <button id="dl-abc" type="button" class="secondary">Download ABC</button>
            <button id="dl-xml" type="button" class="secondary">Download MusicXML</button>
            <button id="dl-json" type="button" class="secondary">Download JSON</button>
          </div>
        </div>
      </div>
      <details>
        <summary>ABC &amp; MusicXML Output</summary>
        <pre id="abc-out" tabindex="0" role="region" aria-label="ABC output"><code></code></pre>
        <pre id="xml-out" tabindex="0" role="region" aria-label="MusicXML output"><code></code></pre>
      </details>
    </section>
  </main>

  <script>
    let currentFile = null;
    let currentPayload = null;
    const fileInput = document.getElementById('file-input');
    const dropzone = document.getElementById('dropzone');
    const statusEl = document.getElementById('status');
    const resultsEl = document.getElementById('results-section');
    const form = document.getElementById('recognize-form');

    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('active'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('active'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('active');
      if (e.dataTransfer.files.length) {
        currentFile = e.dataTransfer.files[0];
        statusEl.textContent = 'Selected: ' + currentFile.name;
      }
    });
    fileInput.addEventListener('change', () => {
      if (fileInput.files.length) {
        currentFile = fileInput.files[0];
        statusEl.textContent = 'Selected: ' + currentFile.name;
      }
    });

    function renderPayload(p) {
      currentPayload = p;
      resultsEl.hidden = false;
      document.getElementById('edit-meter').value = p.meter || '';
      document.getElementById('edit-key').value = p.key || '';

      const pagesDiv = document.getElementById('pages-container');
      pagesDiv.replaceChildren();
      for (const pg of p.pages || []) {
        const img = document.createElement('img');
        img.className = 'preview';
        img.src = pg.data_url;
        img.width = pg.width;
        img.height = pg.height;
        img.alt = 'Annotated score page ' + pg.page;
        pagesDiv.appendChild(img);
      }

      const diagsUl = document.getElementById('diags-list');
      diagsUl.replaceChildren();
      for (const d of p.diagnostics || []) {
        const li = document.createElement('li');
        li.className = 'diag-' + d.severity;
        li.textContent = '[' + d.code + '] ' + d.message;
        diagsUl.appendChild(li);
      }

      const tbody = document.getElementById('notes-tbody');
      tbody.replaceChildren();
      (p.events || []).forEach((ev, idx) => {
        const tr = document.createElement('tr');
        const tdBar = document.createElement('td');
        tdBar.textContent = String(ev.measure);
        const tdPitch = document.createElement('td');
        const inPitch = document.createElement('input');
        inPitch.type = 'text';
        inPitch.value = ev.kind === 'rest' ? 'rest' : ev.pitch;
        inPitch.setAttribute('aria-label', 'Pitch row ' + (idx + 1));
        inPitch.addEventListener('input', () => {
          const v = inPitch.value.trim();
          ev.kind = v.toLowerCase() === 'rest' || v === '' ? 'rest' : 'note';
          ev.pitch = ev.kind === 'note' ? v : '';
        });
        tdPitch.appendChild(inPitch);

        const tdDur = document.createElement('td');
        const inDur = document.createElement('input');
        inDur.type = 'text';
        inDur.value = ev.duration;
        inDur.setAttribute('aria-label', 'Duration row ' + (idx + 1));
        inDur.addEventListener('input', () => { ev.duration = inDur.value.trim(); });
        tdDur.appendChild(inDur);

        const tdLyr = document.createElement('td');
        const inLyr = document.createElement('input');
        inLyr.type = 'text';
        inLyr.value = (ev.lyrics || [])[0] || '';
        inLyr.setAttribute('aria-label', 'Lyric row ' + (idx + 1));
        inLyr.addEventListener('input', () => { ev.lyrics = inLyr.value ? [inLyr.value] : []; });
        tdLyr.appendChild(inLyr);

        const tdConf = document.createElement('td');
        tdConf.textContent = ev.confidence.toFixed(2);
        if (ev.confidence < 0.6) tdConf.className = 'low-conf';

        tr.append(tdBar, tdPitch, tdDur, tdLyr, tdConf);
        tbody.appendChild(tr);
      });

      document.querySelector('#abc-out code').textContent = p.abc || '';
      document.querySelector('#xml-out code').textContent = p.musicxml || '';
    }

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!currentFile) { statusEl.textContent = 'Please select or drop a PDF/image first.'; return; }
      statusEl.textContent = 'Recognizing ' + currentFile.name + '...';
      const buf = await currentFile.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = '';
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      const resp = await fetch('/api/recognize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: currentFile.name,
          data_base64: btoa(bin),
          backend: document.getElementById('backend-select').value,
          voice: document.getElementById('voice-select').value,
          meter: document.getElementById('meter-input').value.trim(),
          key: document.getElementById('key-input').value.trim(),
          lyrics: document.getElementById('lyrics-input').value,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) { statusEl.textContent = 'Error: ' + (data.error || resp.statusText); return; }
      renderPayload(data);
      statusEl.textContent = 'Done (' + data.events.length + ' events, needs_review=' + data.needs_review + ').';
    });

    document.getElementById('apply-btn').addEventListener('click', async () => {
      if (!currentPayload) return;
      currentPayload.meter = document.getElementById('edit-meter').value.trim();
      currentPayload.key = document.getElementById('edit-key').value.trim();
      const resp = await fetch('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(currentPayload),
      });
      const data = await resp.json();
      if (!resp.ok) { statusEl.textContent = 'Error: ' + (data.error || resp.statusText); return; }
      currentPayload.abc = data.abc;
      currentPayload.musicxml = data.musicxml;
      currentPayload.melody_json = data.melody_json;
      document.querySelector('#abc-out code').textContent = data.abc;
      document.querySelector('#xml-out code').textContent = data.musicxml;
      statusEl.textContent = 'Regenerated ABC, MusicXML, and JSON.';
    });

    function downloadText(name, text) {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
      a.download = name;
      a.click();
    }
    document.getElementById('dl-abc').addEventListener('click', () => currentPayload && downloadText('melody.abc', currentPayload.abc));
    document.getElementById('dl-xml').addEventListener('click', () => currentPayload && downloadText('melody.musicxml', currentPayload.musicxml));
    document.getElementById('dl-json').addEventListener('click', () => currentPayload && downloadText('melody.json', currentPayload.melody_json));
  </script>
</body>
</html>
"""


class UIHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            raw = _HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            data = json.loads(body.decode("utf-8"))
            if self.path == "/api/recognize":
                raw = base64.b64decode(data["data_base64"])
                self._send_json(HTTPStatus.OK, recognize_bytes(data.get("filename", "upload.pdf"), raw, data))
            elif self.path == "/api/export":
                score = payload_to_score(data)
                self._send_json(HTTPStatus.OK, {
                    "abc": export(score, "abc"),
                    "musicxml": export(score, "musicxml"),
                    "melody_json": export(score, "melody"),
                })
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet test/CLI output


def serve_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), UIHandler)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"simple-music-reader UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
