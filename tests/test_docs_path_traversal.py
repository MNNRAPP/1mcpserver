"""Security tests for documentation file hosting.

The public docs routes must only return files that stay inside the docs
directory. These tests start the real FastMCP HTTP apps and send raw HTTP
requests, so path segments are not normalized by an HTTP client.

They fail while parent-directory segments, encoded parent segments, absolute
paths, or a symlink that leaves the docs directory can still be read.

Run:

    .venv/bin/python -m unittest tests.test_docs_path_traversal -v
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parent.parent
INSIDE = b"inside-docs-file"
ASSET = b"inside-next-asset"
OUTSIDE = b"outside-docs-secret-marker"
REJECTED = (400, 403, 404)
# Obvious placeholders. These are not credentials.
PLACEHOLDER_OPENAI = "placeholder-not-a-real-key"
PLACEHOLDER_GITHUB = "placeholder-not-a-real-token"


def install_embedding_stub() -> None:
    """Replace the import-time embedding client so server.py can load offline.

    server.py builds a vector index before it registers routes. That startup
    path is not the behavior under test. The stub is an Embeddings object of
    the index width so the import finishes and the real routes stay in place.
    """
    import faiss
    import langchain_openai
    from langchain_core.embeddings import Embeddings

    width = faiss.read_index(str(REPO_ROOT / "db" / "faiss_index" / "index.faiss")).d

    class StubEmbeddings(Embeddings):
        def __init__(self, *args, **kwargs):
            pass

        def embed_documents(self, texts):
            return [[0.0] * width for _ in texts]

        def embed_query(self, text):
            return [0.0] * width

    langchain_openai.OpenAIEmbeddings = StubEmbeddings


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def raw_get(port: int, target: str) -> tuple[int, bytes]:
    """Send one HTTP/1.1 GET whose request target is used exactly as given."""
    request = (
        f"GET {target} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.settimeout(10)
        sock.sendall(request)
        chunks = []
        while True:
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                break
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0]
    status = int(status_line.split(b" ", 2)[1])
    return status, body


class ServerThread:
    def __init__(self, app):
        self.port = free_port()
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
            lifespan="on",
        )
        self.server = uvicorn.Server(config)
        self.server.install_signal_handlers = lambda: None
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                return
            time.sleep(0.05)
        raise RuntimeError("HTTP server did not start")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


def serve_until_stopped(module_name: str, port: int) -> None:
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))
    if module_name == "server":
        install_embedding_stub()
        import server as module
    elif module_name == "server_landing_page":
        import server_landing_page as module
    else:
        raise SystemExit(f"unknown module {module_name}")
    app = module.mcp.http_app(transport="streamable-http")
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    server.run()


class DocumentationPathTraversalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(REPO_ROOT)
        install_embedding_stub()
        import server as server_mod
        import server_landing_page as landing_mod

        cls.modules = {
            "server.py": server_mod,
            "server_landing_page.py": landing_mod,
        }
        cls.servers = {}
        for name, module in cls.modules.items():
            running = ServerThread(module.mcp.http_app(transport="streamable-http"))
            running.start()
            cls.servers[name] = running

    @classmethod
    def tearDownClass(cls):
        for running in cls.servers.values():
            running.stop()

    def setUp(self):
        self._original_docs = {
            name: module.DOCS_DIR for name, module in self.modules.items()
        }
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.docs = root / "docs"
        self.docs.mkdir()
        (self.docs / "hello.txt").write_bytes(INSIDE)
        next_dir = self.docs / "_next"
        next_dir.mkdir()
        (next_dir / "asset.txt").write_bytes(ASSET)
        self.secret = root / "secret.txt"
        self.secret.write_bytes(OUTSIDE)
        for module in self.modules.values():
            module.DOCS_DIR = self.docs

    def tearDown(self):
        for name, module in self.modules.items():
            module.DOCS_DIR = self._original_docs[name]
        self._tmp.cleanup()

    def assert_outside_rejected(self, status: int, body: bytes):
        self.assertFalse(
            OUTSIDE in body,
            "response body contained a file from outside the docs directory",
        )
        self.assertIn(status, REJECTED)

    def test_file_inside_docs_is_served(self):
        for name, running in self.servers.items():
            with self.subTest(module=name, route="catch-all"):
                status, body = raw_get(running.port, "/hello.txt")
                self.assertEqual(status, 200)
                self.assertEqual(body, INSIDE)
            with self.subTest(module=name, route="_next"):
                status, body = raw_get(running.port, "/_next/asset.txt")
                self.assertEqual(status, 200)
                self.assertEqual(body, ASSET)

    def test_parent_segments_on_catch_all_are_rejected(self):
        target = "/" + os.path.relpath(self.secret, self.docs)
        for name, running in self.servers.items():
            with self.subTest(module=name, target=target):
                status, body = raw_get(running.port, target)
                self.assert_outside_rejected(status, body)

    def test_percent_encoded_parent_segments_on_catch_all_are_rejected(self):
        relative = os.path.relpath(self.secret, self.docs)
        encoded = "/" + relative.replace("..", "%2e%2e")
        dot_slash = "/" + relative.replace("../", "..%2f")
        for name, running in self.servers.items():
            for target in (encoded, dot_slash):
                with self.subTest(module=name, target=target):
                    status, body = raw_get(running.port, target)
                    self.assert_outside_rejected(status, body)

    def test_absolute_path_on_catch_all_is_rejected(self):
        absolute = self.secret.resolve().as_posix()
        targets = ("/" + absolute, "/%2f" + absolute.lstrip("/"))
        for name, running in self.servers.items():
            for target in targets:
                with self.subTest(module=name, target=target):
                    status, body = raw_get(running.port, target)
                    self.assert_outside_rejected(status, body)

    def test_parent_segments_on_next_route_are_rejected(self):
        relative = os.path.relpath(self.secret, self.docs / "_next")
        target = "/_next/" + relative
        encoded = "/_next/" + relative.replace("..", "%2e%2e")
        for name, running in self.servers.items():
            for path in (target, encoded):
                with self.subTest(module=name, target=path):
                    status, body = raw_get(running.port, path)
                    self.assert_outside_rejected(status, body)

    def test_symlink_out_of_docs_is_rejected(self):
        (self.docs / "escape_link").symlink_to(self.secret)
        (self.docs / "_next" / "escape_link").symlink_to(self.secret)
        for name, running in self.servers.items():
            for target in ("/escape_link", "/_next/escape_link"):
                with self.subTest(module=name, target=target):
                    status, body = raw_get(running.port, target)
                    self.assert_outside_rejected(status, body)

    def test_second_lookup_cannot_swap_symlink_after_check(self):
        """A check that resolves the path, then opens it again, must not follow a retargeted link.

        The symlink starts inside the docs directory. On the second stat or
        lstat of that link, the test points it at the outside file. Serving
        the outside file means the opened path is not the path that was checked.
        """
        for name, running in self.servers.items():
            for route, link_parent, target in (
                ("catch-all", self.docs, "/checked_link"),
                ("_next", self.docs / "_next", "/_next/checked_link"),
            ):
                with self.subTest(module=name, route=route):
                    link = link_parent / "checked_link"
                    if link.exists() or link.is_symlink():
                        link.unlink()
                    link.symlink_to(self.docs / "hello.txt")
                    with retarget_on_second_lookup(link, self.secret):
                        status, body = raw_get(running.port, target)
                    self.assertNotIn(OUTSIDE, body)
                    if status == 200:
                        self.assertEqual(body, INSIDE)
                    else:
                        self.assertIn(status, REJECTED)

    def test_process_environment_is_not_readable(self):
        docs = REPO_ROOT / "docs"
        relative = os.path.relpath("/proc/self/environ", docs)
        next_relative = os.path.relpath("/proc/self/environ", docs / "_next")
        targets = (
            "/" + relative,
            "/" + relative.replace("..", "%2e%2e"),
            "/_next/" + next_relative,
        )
        for module_name in ("server", "server_landing_page"):
            port = free_port()
            env = clean_server_env()
            err_file = tempfile.TemporaryFile()
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--serve", module_name, str(port)],
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
            )
            try:
                self.assertTrue(_wait_until_listening(port, proc), _process_output(err_file))
                for target in targets:
                    with self.subTest(module=module_name, target=target):
                        status, body = raw_get(port, target)
                        self.assertFalse(
                            b"OPENAI_API_KEY=" in body or b"GITHUB_TOKEN=" in body,
                            "response body contained the process environment",
                        )
                        self.assertIn(status, REJECTED)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                err_file.close()


@contextmanager
def retarget_on_second_lookup(link: Path, new_target: Path):
    """After the first stat/lstat of `link`, point it at `new_target` before the next one."""
    link_name = link.name
    state = {"count": 0}
    real_stat = os.stat
    real_lstat = os.lstat

    def note(path) -> None:
        try:
            name = os.path.basename(os.fspath(path))
        except TypeError:
            return
        if name != link_name:
            return
        state["count"] += 1
        if state["count"] == 2:
            os.unlink(path)
            os.symlink(new_target, path)

    def hooked_stat(path, *, dir_fd=None, follow_symlinks=True):
        note(path)
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def hooked_lstat(path, *, dir_fd=None):
        note(path)
        return real_lstat(path, dir_fd=dir_fd)

    os.stat = hooked_stat
    os.lstat = hooked_lstat
    try:
        yield
    finally:
        os.stat = real_stat
        os.lstat = real_lstat


def clean_server_env() -> dict[str, str]:
    kept = {}
    for key in ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR"):
        if key in os.environ:
            kept[key] = os.environ[key]
    kept["OPENAI_API_KEY"] = PLACEHOLDER_OPENAI
    kept["GITHUB_TOKEN"] = PLACEHOLDER_GITHUB
    kept["PYTHONPATH"] = str(REPO_ROOT)
    return kept


def _wait_until_listening(port: int, proc: subprocess.Popen, timeout: float = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _process_output(err_file) -> str:
    try:
        err_file.seek(0)
        err = err_file.read().decode("utf-8", "replace")
    except Exception:
        err = ""
    return err[-2000:]


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--serve":
        serve_until_stopped(sys.argv[2], int(sys.argv[3]))
    else:
        unittest.main()
