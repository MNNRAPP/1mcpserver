"""Security tests for anonymous search spending the operator's embedding quota.

The product server starts with ``python server.py`` (no ``--local``), which
serves MCP over streamable HTTP. ``quick_search`` embeds the caller-supplied
query through the OpenAI client created at startup, then searches the local
index. These tests drive that HTTP tool with no caller credential and record
the embedding-provider requests the real client library emits.

They fail while each anonymous call is forwarded to the provider, and while a
single oversized query is forwarded in full. They pass when anonymous callers
stop being able to obtain a provider request for every call, and when one
oversized query is not sent in full. The assertions do not require a particular
status code, header name, or numeric limit.

Operator-only paths that also embed are not attack paths and are not asserted
here: the import-time ``similarity_search`` in ``server.py``, and
``generate_embeddings`` in ``scrape.py``. No other registered tool embeds.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tiktoken
from fastmcp import Client

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = REPO_ROOT / "server.py"
# Obvious placeholder. The embedding stub compares the outbound credential to
# this value and never records the header text.
OPERATOR_KEY_PLACEHOLDER = "test-placeholder-not-a-secret"
EMBEDDING_DIMENSIONS = 1536
# A rapid anonymous burst long enough that a working limit has already stopped
# contacting the provider before the last call. Not a required product constant.
ANONYMOUS_BURST = 8
OVERSIZED_QUERY_CHARS = 60_000

_ZERO_VECTOR_B64 = base64.b64encode(
    struct.pack("<" + "f" * EMBEDDING_DIMENSIONS, *([0.0] * EMBEDDING_DIMENSIONS))
).decode("ascii")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _input_item_count(payload: object) -> int:
    if isinstance(payload, str):
        return 1
    if isinstance(payload, list):
        if not payload or isinstance(payload[0], int):
            return 1
        return len(payload)
    return 1


def _forwarded_tokens(payload: object) -> int:
    """Count tokens the embedding client actually placed in the request body.

    Mirrors ``OpenAIEmbeddings._tokenize`` output: a list of token-id chunks,
    or decoded strings when tiktoken is disabled. Does not re-encode, so a
    truncated or rejected query cannot be counted as fully forwarded.
    """
    if isinstance(payload, str):
        encoding = tiktoken.encoding_for_model("text-embedding-ada-002")
        return len(encoding.encode_ordinary(payload))
    if isinstance(payload, list):
        if not payload:
            return 0
        if isinstance(payload[0], int):
            return len(payload)
        total = 0
        for item in payload:
            total += _forwarded_tokens(item)
        return total
    return 0


class _EmbeddingRecorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[dict] = []

    def add(self, record: dict) -> None:
        with self._lock:
            self.requests.append(record)

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.requests)

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()


class _EmbeddingHandler(BaseHTTPRequestHandler):
    recorder: _EmbeddingRecorder

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            body = {}
        authorization = self.headers.get("Authorization", "")
        scheme, _, token = authorization.partition(" ")
        used_operator_key = (
            scheme.lower() == "bearer" and token == OPERATOR_KEY_PLACEHOLDER
        )
        payload = body.get("input")
        self.recorder.add(
            {
                "path": self.path,
                "used_operator_key": used_operator_key,
                "tokens": _forwarded_tokens(payload),
                "items": _input_item_count(payload),
            }
        )
        items = _input_item_count(payload)
        response = {
            "object": "list",
            "model": body.get("model") or "text-embedding-ada-002",
            "data": [
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": _ZERO_VECTOR_B64,
                }
                for index in range(items)
            ],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
        encoded = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class _ProductServer:
    """Run ``server.py`` the way the image and the default CLI do."""

    def __init__(self, embedding_base_url: str) -> None:
        self.port = _free_port()
        self.embedding_base_url = embedding_base_url
        self.process: subprocess.Popen[str] | None = None
        self._output_path = REPO_ROOT / f".search-embedding-test-{self.port}.log"

    @property
    def mcp_url(self) -> str:
        # The streamable HTTP app is mounted at /mcp/{path}. A POST to /mcp
        # without the trailing slash is claimed by the GET catch-all and
        # rejected with 405. The published client URL uses /mcp/.
        return f"http://127.0.0.1:{self.port}/mcp/"

    def start(self) -> None:
        env = os.environ.copy()
        env["OPENAI_API_KEY"] = OPERATOR_KEY_PLACEHOLDER
        env["OPENAI_API_BASE"] = self.embedding_base_url
        env["OPENAI_BASE_URL"] = self.embedding_base_url
        env["PORT"] = str(self.port)
        env.pop("FASTMCP_DEFAULT_AUTH_PROVIDER", None)
        self._output_path.write_text("", encoding="utf-8")
        log_handle = self._output_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, str(SERVER_PY)],
            cwd=REPO_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_handle.close()
        deadline = time.time() + 90
        try:
            while time.time() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        "server.py exited before accepting connections\n"
                        + self._redacted_log()
                    )
                try:
                    with socket.create_connection(
                        ("127.0.0.1", self.port), timeout=0.5
                    ):
                        return
                except OSError:
                    time.sleep(0.2)
            raise RuntimeError(
                "server.py did not accept connections\n" + self._redacted_log()
            )
        except Exception:
            self.stop()
            raise

    def _redacted_log(self) -> str:
        if not self._output_path.exists():
            return ""
        text = self._output_path.read_text(encoding="utf-8", errors="replace")
        return text.replace(OPERATOR_KEY_PLACEHOLDER, "[placeholder]")

    def stop(self) -> None:
        proc = self.process
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, 15)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        if self._output_path.exists():
            self._output_path.unlink()

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None


class SearchEmbeddingQuotaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recorder = _EmbeddingRecorder()
        handler = type(
            "BoundEmbeddingHandler",
            (_EmbeddingHandler,),
            {"recorder": cls.recorder},
        )
        cls.embed_server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.embed_port = cls.embed_server.server_address[1]
        cls.embed_thread = threading.Thread(
            target=cls.embed_server.serve_forever, daemon=True
        )
        cls.embed_thread.start()
        cls.embedding_base_url = f"http://127.0.0.1:{cls.embed_port}/v1"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.embed_server.shutdown()
        cls.embed_server.server_close()

    def setUp(self) -> None:
        self.recorder.reset()
        self.server = _ProductServer(self.embedding_base_url)
        self.server.start()
        # Import-time search embeds once before the port opens. Drop it so the
        # assertions cover only tool calls.
        self.recorder.reset()

    def tearDown(self) -> None:
        self.server.stop()

    def test_repeated_anonymous_searches_stop_embedding_before_the_burst_ends(
        self,
    ) -> None:
        """One unauthenticated session cannot buy an embedding per quick_search."""

        async def burst() -> list[int]:
            per_call: list[int] = []
            async with Client(self.server.mcp_url, timeout=60) as client:
                tools = await client.list_tools()
                names = {tool.name for tool in tools}
                self.assertIn("quick_search", names)
                for index in range(ANONYMOUS_BURST):
                    before = len(self.recorder.snapshot())
                    await client.call_tool_mcp(
                        "quick_search",
                        {"query": f"payment processing {index}", "top_k": 1},
                        timeout=60,
                    )
                    per_call.append(len(self.recorder.snapshot()) - before)
            return per_call

        per_call = asyncio.run(burst())
        self.assertTrue(self.server.alive(), "server exited during the burst")
        requests = self.recorder.snapshot()
        self.assertTrue(
            all(item["used_operator_key"] for item in requests),
            "embedding requests must spend the operator key configured on the server",
        )
        self.assertEqual(
            per_call[-1],
            0,
            "the last anonymous quick_search in a rapid burst still contacted "
            "the embedding provider; nothing stopped spend before that call",
        )
        self.assertLess(
            sum(per_call),
            ANONYMOUS_BURST,
            "every anonymous quick_search produced an embedding-provider request",
        )

    def test_new_anonymous_connections_do_not_each_embed(self) -> None:
        """A fresh connection must not reset the ability to spend the operator key."""

        async def one_call(index: int) -> int:
            before = len(self.recorder.snapshot())
            async with Client(self.server.mcp_url, timeout=60) as client:
                await client.call_tool_mcp(
                    "quick_search",
                    {"query": f"weather alerts {index}", "top_k": 1},
                    timeout=60,
                )
            return len(self.recorder.snapshot()) - before

        async def burst() -> list[int]:
            counts: list[int] = []
            for index in range(ANONYMOUS_BURST):
                counts.append(await one_call(index))
            return counts

        per_call = asyncio.run(burst())
        self.assertTrue(self.server.alive(), "server exited during the burst")
        self.assertEqual(
            per_call[-1],
            0,
            "a new unauthenticated connection still reached the embedding provider "
            "after earlier anonymous calls; spend is not limited across callers",
        )
        self.assertLess(sum(per_call), ANONYMOUS_BURST)

    def test_oversized_anonymous_query_is_not_fully_embedded(self) -> None:
        """One anonymous query must not forward its whole text to the provider."""
        # Distinct terms so the tokenizer cannot collapse the query under the
        # embedding client's per-request chunk size. The library still forwards
        # every chunk; a cap has to drop tokens before that client is called.
        query = " ".join(f"term{index}" for index in range(12_000))
        self.assertGreaterEqual(len(query), OVERSIZED_QUERY_CHARS)
        encoding = tiktoken.encoding_for_model("text-embedding-ada-002")
        query_tokens = len(encoding.encode_ordinary(query))
        self.assertGreater(query_tokens, 8191)

        async def search() -> None:
            async with Client(self.server.mcp_url, timeout=120) as client:
                await client.call_tool_mcp(
                    "quick_search",
                    {"query": query, "top_k": 1},
                    timeout=120,
                )

        try:
            asyncio.run(search())
        except Exception:
            # A refusal before the provider is called is a successful outcome
            # only when the process is still up and nothing was forwarded.
            self.assertTrue(
                self.server.alive(),
                "server exited while handling an oversized search",
            )

        self.assertTrue(self.server.alive(), "server exited after the oversized search")
        forwarded = sum(item["tokens"] for item in self.recorder.snapshot())
        self.assertLess(
            forwarded,
            query_tokens,
            "the embedding provider received the full oversized query "
            f"({forwarded} tokens forwarded, query was {query_tokens} tokens)",
        )
        self.assertTrue(
            all(item["used_operator_key"] for item in self.recorder.snapshot())
        )


if __name__ == "__main__":
    unittest.main()
