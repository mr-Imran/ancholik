"""Local web UI for the translator. Runs offline; only listens on this computer.

    python src/app.py [--port 7860] [--no-browser]

Uses only the standard library for the server, so there is nothing extra to install.
"""
import argparse
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from translate import DEFAULT_MODEL, Translator

UI_FILE = Path(__file__).resolve().parent / "ui.html"
MAX_CHARS = 5000
# The model was trained on single sentences, so longer text is split at
# sentence-ending punctuation and translated piece by piece.
_SENTENCE_END = re.compile(r"(?<=[।?!])\s+")


def translate_text(translator: Translator, lock: threading.Lock, text: str, dialect: str) -> str:
    """Translate free text, keeping its line breaks."""
    lines = text.split("\n")
    pieces = [[s for s in _SENTENCE_END.split(line.strip()) if s] for line in lines]
    flat = [s for line in pieces for s in line]
    with lock:  # one translation at a time on the GPU
        done = iter(translator.translate(flat, dialect)) if flat else iter(())
    return "\n".join(" ".join(next(done) for _ in line) for line in pieces)


def make_handler(translator: Translator, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, {"dialects": translator.dialects, "target": translator.target,
                                 "device": translator.device, "max_chars": MAX_CHARS})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/translate":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_CHARS * 8:
                    return self._json(413, {"error": f"Text is too long (limit {MAX_CHARS} characters)."})
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                text, dialect = data.get("text", ""), data.get("dialect") or translator.target
                if not isinstance(text, str) or not isinstance(dialect, str):
                    raise ValueError
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "Bad request."})
            if dialect not in translator.dialects:
                return self._json(400, {"error": f"Unknown dialect: {dialect}"})
            if len(text) > MAX_CHARS:
                return self._json(413, {"error": f"Text is too long (limit {MAX_CHARS} characters)."})
            try:
                self._json(200, {"translation": translate_text(translator, lock, text, dialect)})
            except Exception as e:  # keep the server alive and tell the page what happened
                self._json(500, {"error": f"Translation failed: {e}"})

        def log_message(self, fmt, *args):  # quiet: one line per translation is enough
            if self.command == "POST":
                sys.stderr.write(f"{self.log_date_time_string()}  {fmt % args}\n")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = ap.parse_args()

    print("Loading the model...", flush=True)
    translator = Translator(args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(translator, threading.Lock()))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Ready on {translator.device}. Open {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
