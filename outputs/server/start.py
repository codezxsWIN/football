#!/usr/bin/env python3
"""One command for the whole app:  npm start   (or: python server/start.py)

  http://localhost:8000   the Touchline page (static files)
  http://localhost:8001   the analysis job server (Open Clip uploads here)
"""
from __future__ import annotations

import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import touchline_server  # noqa: E402


class NoCacheHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *_args):
        pass


def main() -> int:
    static = ThreadingHTTPServer(("127.0.0.1", 8000), partial(NoCacheHandler, directory=str(ROOT)))
    jobs = touchline_server.make_server("127.0.0.1", 8001, ROOT / "analyses")
    threading.Thread(target=jobs.serve_forever, daemon=True).start()
    print("Touchline page  http://localhost:8000")
    print("Analysis server http://localhost:8001  (jobs in outputs/analyses)")
    print("Ctrl+C to stop.")
    if "--open" in sys.argv:
        webbrowser.open("http://localhost:8000")
    try:
        static.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
