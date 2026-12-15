"""Tests for the local PDF-drop and correction UI."""
import base64
from http.server import ThreadingHTTPServer
import json
import threading
import urllib.request

from music_reader.ui import UIHandler
from tests.synth import StaffSpec, SystemSpec, parse_measures, render_pdf


def test_ui_serve_recognize_and_export(tmp_path):
    pdf = tmp_path / "sample.pdf"
    render_pdf(pdf, [[SystemSpec([StaffSpec(parse_measures("E4q F4q G4q A4q"))])]], sp=5.0)
    raw_b64 = base64.b64encode(pdf.read_bytes()).decode("ascii")

    server = ThreadingHTTPServer(("127.0.0.1", 0), UIHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "simple-music-reader" in html
        assert "<main>" in html

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recognize",
            data=json.dumps({"filename": "sample.pdf", "data_base64": raw_b64, "backend": "classical"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert len(res["events"]) == 4
        assert len(res["pages"]) == 1

        # Edit pitch of first event and regenerate ABC/MusicXML
        res["events"][0]["pitch"] = "C5"
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/export",
            data=json.dumps(res).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res2 = json.loads(urllib.request.urlopen(req2).read().decode("utf-8"))
        assert "c" in res2["abc"] or "C5" in res2["musicxml"]
        assert "<step>C</step>" in res2["musicxml"]
    finally:
        server.shutdown()
        server.server_close()
