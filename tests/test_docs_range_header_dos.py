"""Security properties for documentation file responses.

An unauthenticated client must not be able to pin the server's event loop by
sending a Range header of many disjoint byte ranges. These tests drive the
HTTP apps built by server.py and server_landing_page.py, which are the
processes that also serve MCP, and they speak HTTP to that app through
Uvicorn the way a remote client does.

The work of handling the header has to stay close to linear in the number of
ranges. A fix may reject an expensive header, ignore Range on these routes,
or parse ranges in linear or n-log-n time. The tests do not require a
particular status code or error body.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.chdir(ROOT)
# Placeholder so server.py can import without a real provider credential.
os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-not-a-secret")

import server_landing_page  # noqa: E402
import uvicorn  # noqa: E402

# A few disjoint ranges are ordinary. Many more, still legal for the file,
# must not cost quadratically more.
FEW_RANGES = 800
MANY_RANGES = 9000
# Quadratic growth is about (many/few) times linear. n log n stays under 2x
# linear for these sizes, so 2.5x linear is room for that and for timer noise.
LINEAR_GROWTH_SLACK = 2.5

ROUTES = (
    ("/", ROOT / "docs" / "index.html"),
    ("/favicon.ico", ROOT / "docs" / "favicon.ico"),
    (
        "/_next/static/chunks/684-18619fb1f715dad2.js",
        ROOT / "docs" / "_next" / "static" / "chunks" / "684-18619fb1f715dad2.js",
    ),
)


def _install_import_stubs() -> None:
    """Let server.py finish its search-index startup without a provider call.

    The documentation routes do not use that index. The stubs replace only
    the index construction that runs at import, so the HTTP app under test
    is still the one server.py registers.
    """

    def module(name: str, **attrs: object) -> types.ModuleType:
        existing = sys.modules.get(name)
        if existing is None:
            existing = types.ModuleType(name)
            sys.modules[name] = existing
        for key, value in attrs.items():
            setattr(existing, key, value)
        return existing

    class Document:
        def __init__(self, page_content: str = "", metadata: dict | None = None):
            self.page_content = page_content
            self.metadata = metadata or {}

    class FakeVectorStore:
        def similarity_search(self, *args: object, **kwargs: object) -> list:
            return []

        def save_local(self, *args: object, **kwargs: object) -> None:
            return None

        @classmethod
        def load_local(cls, *args: object, **kwargs: object) -> "FakeVectorStore":
            return cls()

        @classmethod
        def from_documents(cls, *args: object, **kwargs: object) -> "FakeVectorStore":
            return cls()

    class OpenAIEmbeddings:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    class Github:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

    module("langchain")
    module("langchain.schema", Document=Document)
    module("langchain_community")
    module("langchain_community.vectorstores", FAISS=FakeVectorStore)
    module("langchain_openai", OpenAIEmbeddings=OpenAIEmbeddings)
    module("github", Github=Github)


def _load_server_module():
    _install_import_stubs()
    import server

    return server


def disjoint_range_header(file_size: int, count: int) -> tuple[str, int]:
    """Build a bytes Range of non-adjacent single-byte ranges inside the file.

    Adjacent ranges are merged in one pass. A gap between them forces the
    nested merge in Starlette 0.46.2 to scan every range already accepted.
    """
    count = min(count, file_size // 2)
    if count < 1:
        raise ValueError(f"file of {file_size} bytes cannot satisfy a byte range")
    parts = [f"{start}-{start}" for start in range(0, count * 2, 2)]
    return "bytes=" + ",".join(parts), len(parts)


def _status_line_time(port: int, path: str, range_header: str | None, timeout: float) -> tuple[int, float]:
    """Return (status, seconds until the status line) for one HTTP/1.1 GET.

    Timing stops at the status line, which FileResponse emits only after it
    has finished parsing the Range header.
    """
    connection = socket.create_connection(("127.0.0.1", port), timeout=5)
    connection.settimeout(timeout)
    lines = [
        f"GET {path} HTTP/1.1",
        "Host: localhost",
        "Connection: close",
    ]
    if range_header is not None:
        lines.append(f"Range: {range_header}")
    payload = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
    started = time.perf_counter()
    try:
        connection.sendall(payload)
        buffer = b""
        while b"\r\n" not in buffer:
            chunk = connection.recv(4096)
            if not chunk:
                break
            buffer += chunk
    finally:
        connection.close()
    elapsed = time.perf_counter() - started
    if not buffer.startswith(b"HTTP/"):
        raise AssertionError(f"no HTTP status from {path!r}: {buffer[:120]!r}")
    status = int(buffer.split()[1])
    return status, elapsed


class _Server:
    def __init__(self, app: object) -> None:
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        self.port = probe.getsockname()[1]
        probe.close()
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
            lifespan="on",
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.perf_counter() + 10
        while time.perf_counter() < deadline:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("documentation server did not accept connections")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


class DocsRangeHeaderTests(unittest.TestCase):
    server_app: _Server
    landing_app: _Server

    @classmethod
    def setUpClass(cls) -> None:
        server = _load_server_module()
        # Same app factory the process uses for streamable HTTP.
        cls.server_app = _Server(server.mcp.http_app())
        cls.landing_app = _Server(server_landing_page.mcp.http_app())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server_app.stop()
        cls.landing_app.stop()

    def test_server_py_routes_do_not_pin_the_worker_on_disjoint_ranges(self) -> None:
        self._assert_routes_stay_responsive(self.server_app, "server.py")

    def test_landing_page_routes_do_not_pin_the_worker_on_disjoint_ranges(self) -> None:
        self._assert_routes_stay_responsive(self.landing_app, "server_landing_page.py")

    def _assert_routes_stay_responsive(self, server: _Server, origin: str) -> None:
        for path, file_path in ROUTES:
            with self.subTest(origin=origin, path=path):
                self._assert_one_route(server.port, path, file_path.stat().st_size, origin)

    def _assert_one_route(self, port: int, path: str, file_size: int, origin: str) -> None:
        # No Authorization header: these routes are public in the shipped app.
        status, _ = _status_line_time(port, path, None, timeout=5)
        self.assertEqual(
            status,
            200,
            f"{origin} {path} refused an unauthenticated GET with status {status}",
        )

        few_header, few_count = disjoint_range_header(file_size, FEW_RANGES)
        many_header, many_count = disjoint_range_header(file_size, MANY_RANGES)
        self.assertGreater(many_count, few_count * 4)

        few_samples = [
            _status_line_time(port, path, few_header, timeout=10)[1] for _ in range(3)
        ]
        few_samples.sort()
        few_wall = few_samples[1]

        attack: dict[str, tuple[int, float]] = {}

        def run_attack() -> None:
            attack["result"] = _status_line_time(port, path, many_header, timeout=60)

        worker = threading.Thread(target=run_attack)
        worker.start()
        time.sleep(0.05)
        # A second public document request issued while the range request is
        # outstanding. It has to be served without waiting out that parse.
        try:
            other_status, other_wall = _status_line_time(port, "/favicon.ico", None, timeout=30)
        finally:
            worker.join(timeout=60)
        self.assertIn("result", attack, f"{origin} {path} range request did not finish")
        _many_status, many_wall = attack["result"]

        allowed = few_wall * (many_count / few_count) * LINEAR_GROWTH_SLACK
        self.assertLess(
            many_wall,
            allowed,
            (
                f"{origin} {path} spent {many_wall:.3f}s on {many_count} disjoint ranges "
                f"after {few_wall:.3f}s on {few_count} ranges; linear work would finish "
                f"in about {allowed:.3f}s. The request occupied the worker before the "
                f"status line was sent."
            ),
        )
        self.assertEqual(other_status, 200)
        self.assertLess(
            other_wall,
            max(0.3, many_wall * 0.4),
            (
                f"{origin} {path} range request kept another documentation GET waiting "
                f"{other_wall:.3f}s (range request status at {many_wall:.3f}s)"
            ),
        )


if __name__ == "__main__":
    unittest.main()
