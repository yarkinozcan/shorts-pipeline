"""Tiny read-only file server for the app's page and the Shorts videos.

Bound to 127.0.0.1 on a random free port; every URL starts with a random token, so other local programs cannot
guess paths. Only ``<data>/review`` and ``<data>/work`` are served (never the database, logs or config), plus the
app's own static UI files under ``/<token>/ui/``. HTTP Range is supported so ``<video>`` can seek.
"""
from __future__ import annotations

import hmac
import mimetypes
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

SERVED_SUBDIRS = ("review", "work")
CHUNK = 256 * 1024
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


class FileServer:
    def __init__(self, data_dir: Path, ui_dir: Path | None = None, host: str = "127.0.0.1", port: int = 0):
        self.data_dir = Path(data_dir).resolve()
        self.ui_dir = Path(ui_dir).resolve() if ui_dir else None
        self.token = secrets.token_urlsafe(16)
        owner = self

        class Handler(_Handler):
            server_owner = owner

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}"

    def start(self) -> "FileServer":
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="file-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def url_for(self, path: str | Path) -> str | None:
        """URL for a file under the data dir (review/ or work/), else None."""
        try:
            rel = Path(path).resolve().relative_to(self.data_dir)
        except (ValueError, OSError):
            return None
        if not rel.parts or rel.parts[0] not in SERVED_SUBDIRS:
            return None
        return self.base_url + "/" + "/".join(quote(p) for p in rel.parts)

    def resolve(self, url_path: str) -> Path | None:
        """Map a request path to a file, or None when the token is wrong or the path escapes the served roots."""
        parts = [unquote(p) for p in urlsplit(url_path).path.split("/") if p != ""]
        if not parts or not hmac.compare_digest(parts[0].encode(), self.token.encode()):
            return None
        rest = parts[1:]
        if not rest or any(p in (".", "..") or "\\" in p or "/" in p or "\x00" in p or ":" in p for p in rest):
            return None
        if rest[0] == "ui":
            if self.ui_dir is None or len(rest) < 2:
                return None
            root, sub = self.ui_dir, rest[1:]
        elif rest[0] in SERVED_SUBDIRS:
            root, sub = self.data_dir, rest
        else:
            return None
        try:
            p = root.joinpath(*sub).resolve()
            p.relative_to(root)  # also catches symlinks pointing outside
        except (ValueError, OSError):
            return None
        return p if p.is_file() else None


class _Handler(BaseHTTPRequestHandler):
    server_owner: FileServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *a) -> None:  # silent
        pass

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost")

    def _plain(self, code: int, msg: str = "") -> None:
        body = msg.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self) -> None:
        self._serve(head=True)

    def do_GET(self) -> None:
        self._serve(head=False)

    def _serve(self, head: bool) -> None:
        if not self._host_ok():
            return self._plain(403, "forbidden")
        path = self.server_owner.resolve(self.path)
        if path is None:
            return self._plain(404, "not found")
        try:
            size = path.stat().st_size
        except OSError:
            return self._plain(404, "not found")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = _RANGE.match(rng.strip())
            if not m or (m.group(1) == "" and m.group(2) == ""):
                return self._plain(416, "bad range")
            a, b = m.groups()
            if a == "":  # suffix: last N bytes
                n = int(b)
                start, end = max(size - n, 0), size - 1
            else:
                start = int(a)
                end = min(int(b), size - 1) if b else size - 1
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        length = end - start + 1 if size else 0
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head or not size:
            return
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(CHUNK, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
