"""Local HTTP server for serving mock benchmark sites."""

from __future__ import annotations

import asyncio
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

SITES_DIR = Path(__file__).resolve().parent
DEFAULT_PORT = 8421


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # suppress request logs during benchmarks


def _run_server(port: int) -> HTTPServer:
    handler = partial(QuietHandler, directory=str(SITES_DIR))
    server = HTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class SiteServer:
    """Manages a local HTTP server for mock sites.

    Usage:
        server = SiteServer(port=8421)
        server.start()
        url = server.url_for("flight_booking")  # http://127.0.0.1:8421/flight_booking/index.html
        server.stop()
    """

    def __init__(self, port: int = DEFAULT_PORT) -> None:
        self.port = port
        self._server: HTTPServer | None = None

    def start(self) -> None:
        if self._server is None:
            self._server = _run_server(self.port)

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None

    def url_for(self, site_name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{site_name}/index.html"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"
