"""Web UI for the translator.

    python src/app.py [--port 7860] [--no-browser]     local: offline, this computer only
    python src/app.py --public [--threads 2]           hosted demo: open to the network

Uses only the standard library for the server, so there is nothing extra to install.
"""
import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from translate import DEFAULT_MODEL, Translator

UI_FILE = Path(__file__).resolve().parent / "ui.html"
MAX_CHARS = 5000
# Limits for --public, where strangers share one small CPU.
PUBLIC_MAX_CHARS = 1000
PUBLIC_PER_MINUTE = 20   # requests per visitor
PUBLIC_MAX_WAITING = 6   # requests allowed to wait for the model at once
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
    # The model tends to drop the closing ।/?/!, so put the original one back.
    fixed = (out if out[-1:] in "।?!" or src[-1] not in "।?!" else out + src[-1] for src, out in zip(flat, done))
    return "\n".join(" ".join(next(fixed) for _ in line) for line in pieces)


class Limiter:
    """Per-visitor request rate and a cap on how many requests may wait for the model."""

    def __init__(self, per_minute: int, max_waiting: int):
        self.per_minute, self.max_waiting = per_minute, max_waiting
        self.hits: dict[str, deque] = {}
        self.waiting = 0
        self.guard = threading.Lock()

    def enter(self, client: str) -> str | None:
        """Returns an error message, or None when the request may go ahead (then call leave())."""
        now = time.monotonic()
        with self.guard:
            if len(self.hits) > 5000:  # forget visitors who have gone quiet
                self.hits = {c: q for c, q in self.hits.items() if q and now - q[-1] < 60}
            q = self.hits.setdefault(client, deque())
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return "Too many requests. Please wait a minute and try again."
            if self.waiting >= self.max_waiting:
                return "The demo is busy right now. Please try again in a moment."
            q.append(now)
            self.waiting += 1
        return None

    def leave(self) -> None:
        with self.guard:
            self.waiting -= 1


def make_handler(translator: Translator, lock: threading.Lock, max_chars: int = MAX_CHARS,
                 limiter: Limiter | None = None):
    public = limiter is not None

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # drop connections that stall instead of holding a thread forever

        def _client(self) -> str:
            # Behind the host's proxy the socket address is the proxy, so use the forwarded one.
            # It can be faked, which only dodges the per-visitor limit; the waiting cap still holds.
            forwarded = self.headers.get("X-Forwarded-For", "") if public else ""
            return forwarded.split(",")[0].strip()[:64] or self.client_address[0]

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, {"dialects": translator.dialects, "target": translator.target,
                                 "device": translator.device, "max_chars": max_chars, "public": public})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/translate":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > max_chars * 8:
                    return self._json(413, {"error": f"Text is too long (limit {max_chars} characters)."})
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                text, dialect = data.get("text", ""), data.get("dialect") or translator.target
                if not isinstance(text, str) or not isinstance(dialect, str):
                    raise ValueError
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "Bad request."})
            if dialect not in translator.dialects:
                return self._json(400, {"error": f"Unknown dialect: {dialect}"})
            if len(text) > max_chars:
                return self._json(413, {"error": f"Text is too long (limit {max_chars} characters)."})
            busy = limiter.enter(self._client()) if limiter else None
            if busy:
                return self._json(429, {"error": busy})
            try:
                self._json(200, {"translation": translate_text(translator, lock, text, dialect)})
            except Exception as e:  # keep the server alive and tell the page what happened
                print(f"translation failed: {e!r}", file=sys.stderr, flush=True)
                self._json(500, {"error": "Translation failed." if public else f"Translation failed: {e}"})
            finally:
                if limiter:
                    limiter.leave()

        def log_message(self, fmt, *args):  # quiet: one line per translation is enough
            if self.command == "POST":
                sys.stderr.write(f"{self.log_date_time_string()}  {fmt % args}\n")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    ap.add_argument("--public", action="store_true",
                    help="hosted demo: listen on all addresses, with a shorter text limit and rate limits")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for the model (default: let torch decide)")
    args = ap.parse_args()

    print("Loading the model...", flush=True)
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    translator = Translator(args.model)
    if args.public:
        handler = make_handler(translator, threading.Lock(), PUBLIC_MAX_CHARS,
                               Limiter(PUBLIC_PER_MINUTE, PUBLIC_MAX_WAITING))
        server = ThreadingHTTPServer(("0.0.0.0", args.port), handler)
        print(f"Ready on {translator.device}, serving publicly on port {args.port}.", flush=True)
    else:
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
