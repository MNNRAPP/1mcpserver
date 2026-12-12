"""Bounds on the result count passed into FAISS by the discovery search.

FAISS Index.search (faiss 1.11.0 class_wrappers.replacement_search) allocates
neighbor distance and label buffers of shape (n, k) from the caller's k before
it searches. These tests fail while quick_search and vector_store_search pass
that k through unchanged. They pass once both functions reject a non-positive
count before any search, and every count that reaches Index.search is at most
MAX_RESULT_COUNT.

Run from the repository root:

    .venv/bin/python -m unittest tests.test_uncapped_search_result_count -v
"""

from __future__ import annotations

import json
import os
import unittest

os.environ.setdefault("OPENAI_API_KEY", "placeholder")

import langchain_openai
from langchain_core.embeddings import Embeddings
from mcp import types as mcp_types

# The shipped index is 1536-d (db/faiss_index at this commit). The stand-in
# only replaces the embedding request; it does not touch the result count.
_INDEX_DIMENSION = 1536


class _OfflineEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.0] * _INDEX_DIMENSION for _ in texts]

    def embed_query(self, text: str):
        return [0.0] * _INDEX_DIMENSION


langchain_openai.OpenAIEmbeddings = _OfflineEmbeddings

import server  # noqa: E402

MAX_RESULT_COUNT = 20
QUERY = "weather"


class _SearchGuard:
    """Record the k that reaches the real FAISS Index.search, and refuse to
    allocate when that k is outside the allowed range.
    """

    def __init__(self):
        self.calls: list[int] = []
        self._original = server.vector_store.index.search

    def install(self) -> None:
        original = self._original
        calls = self.calls

        def wrapped(x, k, *args, **kwargs):
            calls.append(k)
            if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > MAX_RESULT_COUNT:
                raise RuntimeError(f"unbounded result count reached FAISS search: {k}")
            return original(x, k, *args, **kwargs)

        server.vector_store.index.search = wrapped

    def reset(self) -> None:
        self.calls.clear()


def _decode_tool_payload(message: dict) -> mcp_types.CallToolRequest:
    """Same transforms the streamable HTTP server applies to a tools/call body
    before the tool handler runs: json.loads, JSONRPCMessage validation, then
    ClientRequest validation.
    """
    raw = json.loads(json.dumps(message))
    parsed = mcp_types.JSONRPCMessage.model_validate(raw)
    validated = mcp_types.ClientRequest.model_validate(
        parsed.root.model_dump(by_alias=True, mode="json", exclude_none=True)
    )
    request = validated.root
    if not isinstance(request, mcp_types.CallToolRequest):
        raise AssertionError(f"expected CallToolRequest, got {type(request)}")
    return request


async def _call_quick_search_tool(top_k: int | None) -> mcp_types.CallToolResult:
    arguments: dict = {"query": QUERY}
    if top_k is not None:
        arguments["top_k"] = top_k
    request = _decode_tool_payload(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "quick_search", "arguments": arguments},
        }
    )
    handler = server.mcp._mcp_server.request_handlers[mcp_types.CallToolRequest]
    outcome = await handler(request)
    result = outcome.root
    if not isinstance(result, mcp_types.CallToolResult):
        raise AssertionError(f"expected CallToolResult, got {type(result)}")
    return result


def _result_rows(result: mcp_types.CallToolResult) -> list:
    if result.isError:
        return []
    text = result.content[0].text
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise AssertionError(f"expected a list payload, got {type(parsed)}")
    return parsed


class UncappedSearchResultCountTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = _SearchGuard()
        cls.guard.install()

    def setUp(self):
        self.guard.reset()

    def assert_search_count_bounded(self):
        for k in self.guard.calls:
            self.assertNotIsInstance(k, bool)
            self.assertIsInstance(k, int)
            self.assertGreaterEqual(k, 1)
            self.assertLessEqual(
                k,
                MAX_RESULT_COUNT,
                f"FAISS search received k={k}, above the maximum of {MAX_RESULT_COUNT}",
            )

    def test_vector_store_search_rejects_non_positive_before_faiss(self):
        for top_k in (0, -1, -100):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                with self.assertRaises(Exception):
                    server.vector_store_search(QUERY, top_k)
                self.assertEqual(
                    self.guard.calls,
                    [],
                    f"non-positive top_k={top_k} reached FAISS search: {self.guard.calls}",
                )

    def test_vector_store_search_does_not_pass_oversized_count_to_faiss(self):
        for top_k in (21, 100, 200_000, 50_000_000):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                try:
                    docs = server.vector_store_search(QUERY, top_k)
                except Exception:
                    docs = None
                self.assert_search_count_bounded()
                if docs is not None:
                    self.assertLessEqual(len(docs), MAX_RESULT_COUNT)

    def test_quick_search_rejects_non_positive_before_faiss(self):
        for top_k in (0, -1, -100):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                with self.assertRaises(Exception):
                    server.quick_search(QUERY, top_k)
                self.assertEqual(
                    self.guard.calls,
                    [],
                    f"non-positive top_k={top_k} reached FAISS search: {self.guard.calls}",
                )

    def test_quick_search_does_not_pass_oversized_count_to_faiss(self):
        for top_k in (21, 100, 200_000, 50_000_000):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                try:
                    rows = server.quick_search(QUERY, top_k)
                except Exception:
                    rows = None
                self.assert_search_count_bounded()
                if rows is not None:
                    self.assertLessEqual(len(rows), MAX_RESULT_COUNT)

    async def test_mcp_tools_call_rejects_non_positive_before_faiss(self):
        for top_k in (0, -1, -100):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                result = await _call_quick_search_tool(top_k)
                self.assertTrue(result.isError)
                self.assertEqual(
                    self.guard.calls,
                    [],
                    f"non-positive top_k={top_k} reached FAISS search: {self.guard.calls}",
                )

    async def test_mcp_tools_call_does_not_pass_oversized_count_to_faiss(self):
        for top_k in (21, 100, 200_000, 50_000_000):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                result = await _call_quick_search_tool(top_k)
                self.assert_search_count_bounded()
                if not result.isError:
                    self.assertLessEqual(len(_result_rows(result)), MAX_RESULT_COUNT)

    async def test_mcp_tools_call_default_count_is_capped(self):
        result = await _call_quick_search_tool(None)
        self.assertFalse(result.isError)
        self.assert_search_count_bounded()
        rows = _result_rows(result)
        self.assertGreater(len(rows), 0)
        self.assertLessEqual(len(rows), MAX_RESULT_COUNT)
        self.assertTrue(self.guard.calls)

    def test_in_range_count_still_searches_and_returns_that_many(self):
        for top_k in (1, 20):
            with self.subTest(top_k=top_k):
                self.guard.reset()
                rows = server.quick_search(QUERY, top_k)
                docs = server.vector_store_search(QUERY, top_k)
                self.assertEqual(self.guard.calls, [top_k, top_k])
                self.assertEqual(len(rows), top_k)
                self.assertEqual(len(docs), top_k)


if __name__ == "__main__":
    unittest.main()
