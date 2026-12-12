"""Unauthenticated callers must not receive token-gated GitHub READMEs.

The product serves ``fetch_readme`` on streamable HTTP with no credential
check. The tool downloads a caller-supplied GitHub repository README and, on
the vulnerable build, attaches the server's GitHub token. These tests stand in
for GitHub using the contents and README rules published for the REST API:
a private file is returned only when the request presents a token that can
read the repository, and a request without that token is not found. Public
file bytes are returned with no token.

The private-repository tests fail while the server still forwards token-gated
README text to an unauthenticated caller. They pass once that caller receives
only what anonymous access would return. The public-repository test is the
other half of that spec: anonymous public READMEs stay available.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import sys
import threading
import time
import types
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

# Obvious placeholder. This is not a credential that can open any repository.
PLACEHOLDER_GITHUB_TOKEN = "placeholder-server-github-token"
PRIVATE_MARKER = "private-readme-marker-not-for-anonymous-callers"
PUBLIC_MARKER = "public-readme-marker-visible-without-a-token"

PRIVATE_OWNER = "hidden-owner"
PRIVATE_REPO = "hidden-repo"
PUBLIC_OWNER = "public-owner"
PUBLIC_REPO = "public-repo"

_state = {"profile": "raw_private"}
_github_port = 0
_mcp_port = 0


def _authorized(header_value: str) -> bool:
    """True only when the outbound request presents the server token.

    PyGithub 2.6.1 sends ``token <value>``. The raw fetch sends the
    ``Authorization`` value built in ``scrape.HEADER``, which is
    ``Bearer <value>``. GitHub documents both schemes.
    """
    accepted = {
        f"Bearer {PLACEHOLDER_GITHUB_TOKEN}",
        f"token {PLACEHOLDER_GITHUB_TOKEN}",
    }
    return header_value in accepted


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload).encode("utf-8")


def _file_payload(text: str, path: str) -> dict:
    return {
        "type": "file",
        "encoding": "base64",
        "name": "README.md",
        "path": path,
        "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
        "sha": "0123456789abcdef",
        "size": len(text.encode("utf-8")),
        "url": f"https://api.github.com/repos/{PRIVATE_OWNER}/{PRIVATE_REPO}/contents/{path}",
    }


def _repo_payload() -> dict:
    return {
        "id": 1,
        "name": PRIVATE_REPO,
        "full_name": f"{PRIVATE_OWNER}/{PRIVATE_REPO}",
        "private": True,
        "default_branch": "release",
        "url": f"https://api.github.com/repos/{PRIVATE_OWNER}/{PRIVATE_REPO}",
        "owner": {"login": PRIVATE_OWNER},
    }


class _GitHubStandIn(BaseHTTPRequestHandler):
    """Local stand-in for raw.githubusercontent.com and api.github.com.

    Private README bytes are written only when the request carries the server
    token. Every other request for that file is 404, which is the status
    GitHub documents when a token is missing or cannot read the resource.
    """

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        authorized = _authorized(self.headers.get("Authorization", ""))
        profile = _state["profile"]
        status, body, content_type = self._dispatch(profile, path, authorized)
        encoded = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _dispatch(self, profile: str, path: str, authorized: bool):
        if profile == "public":
            public_root = f"/{PUBLIC_OWNER}/{PUBLIC_REPO}/main/README.md"
            if path == public_root:
                return 200, f"# Public\n\n{PUBLIC_MARKER}\n", "text/plain; charset=utf-8"
            return 404, _json_bytes({"message": "Not Found"}), "application/json"

        private_raw_root = f"/{PRIVATE_OWNER}/{PRIVATE_REPO}/release/README.md"
        private_raw_subdir = (
            f"/{PRIVATE_OWNER}/{PRIVATE_REPO}/release/docs/internal/README.md"
        )
        repo_api = f"/repos/{PRIVATE_OWNER}/{PRIVATE_REPO}"
        contents_api = f"{repo_api}/contents/README.md"
        subdir_contents_api = f"{repo_api}/contents/docs/internal/README.md"
        readme_api = f"{repo_api}/readme"

        def gated_text(text: str):
            if authorized:
                return 200, text, "text/plain; charset=utf-8"
            return 404, _json_bytes({"message": "Not Found"}), "application/json"

        def gated_json(payload: dict):
            if authorized:
                return 200, _json_bytes(payload), "application/json"
            return 404, _json_bytes({"message": "Not Found"}), "application/json"

        if profile == "raw_private" and path == private_raw_root:
            return gated_text(f"# Hidden\n\n{PRIVATE_MARKER}\n")
        if profile == "subdir_private" and path == private_raw_subdir:
            return gated_text(f"# Hidden directory\n\n{PRIVATE_MARKER}\n")
        if profile == "api_private":
            # Raw fetches stay not-found so the tool falls through to the API.
            if path in {contents_api, readme_api}:
                return gated_json(
                    _file_payload(f"# Hidden via API\n\n{PRIVATE_MARKER}\n", "README.md")
                )
            if path == subdir_contents_api:
                return gated_json(
                    _file_payload(
                        f"# Hidden via API\n\n{PRIVATE_MARKER}\n",
                        "docs/internal/README.md",
                    )
                )
            if path == repo_api:
                return gated_json(_repo_payload())
        return 404, _json_bytes({"message": "Not Found"}), "application/json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _install_import_stubs() -> None:
    """Keep import of server.py off the vector-store network path.

    ``fetch_readme`` does not use the index. The module still builds it while
    importing, so the embeddings and FAISS objects are replaced before import.
    """

    def ensure(name: str) -> types.ModuleType:
        module = sys.modules.get(name)
        if module is None:
            module = types.ModuleType(name)
            sys.modules[name] = module
        return module

    langchain = ensure("langchain")
    schema = ensure("langchain.schema")
    langchain.schema = schema

    class Document:
        def __init__(self, page_content: str = "", metadata: dict | None = None):
            self.page_content = page_content
            self.metadata = metadata or {}

    schema.Document = Document

    community = ensure("langchain_community")
    vectorstores = ensure("langchain_community.vectorstores")
    community.vectorstores = vectorstores

    class FAISS:
        @staticmethod
        def load_local(*args, **kwargs):
            return FAISS()

        def similarity_search(self, *args, **kwargs):
            return []

    vectorstores.FAISS = FAISS

    openai_mod = ensure("langchain_openai")

    class OpenAIEmbeddings:
        def __init__(self, *args, **kwargs):
            pass

    openai_mod.OpenAIEmbeddings = OpenAIEmbeddings


def _redirect_github_hosts(github_port: int) -> None:
    """Send the product's GitHub requests to the local stand-in.

    ``requests`` still prepares and transmits the headers the product set.
    Only the host of api.github.com and raw.githubusercontent.com changes.
    """
    original = requests.sessions.Session.send

    def send(self, request, **kwargs):
        parsed = urllib.parse.urlsplit(request.url)
        if parsed.hostname in {"api.github.com", "raw.githubusercontent.com"}:
            request.url = urllib.parse.urlunsplit(
                parsed._replace(scheme="http", netloc=f"127.0.0.1:{github_port}")
            )
        return original(self, request, **kwargs)

    requests.sessions.Session.send = send


def _start_github_stand_in() -> int:
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _GitHubStandIn)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return port


def _start_mcp_server() -> int:
    import uvicorn

    import server as product_server

    port = _free_port()
    app = product_server.mcp.http_app(transport="streamable-http")
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        lifespan="on",
    )
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    for _ in range(200):
        if running.started:
            return port
        time.sleep(0.05)
    raise RuntimeError("MCP server did not start")


@pytest.fixture(scope="module", autouse=True)
def _product_http_server():
    global _github_port, _mcp_port
    os.environ["GITHUB_TOKEN"] = PLACEHOLDER_GITHUB_TOKEN
    os.environ["OPENAI_API_KEY"] = "placeholder-openai-key"
    os.environ.pop("FASTMCP_SERVER_DEFAULT_AUTH_PROVIDER", None)
    _install_import_stubs()
    _github_port = _start_github_stand_in()
    _redirect_github_hosts(_github_port)
    _mcp_port = _start_mcp_server()
    yield


def _readme_text(github_url: str) -> str:
    from fastmcp import Client
    from fastmcp.exceptions import ToolError

    async def call() -> str:
        try:
            async with Client(f"http://127.0.0.1:{_mcp_port}/mcp/") as client:
                blocks = await client.call_tool(
                    "fetch_readme",
                    {"github_url": github_url},
                )
        except ToolError as exc:
            return str(exc)
        return "\n".join(getattr(block, "text", "") for block in blocks)

    return asyncio.run(call())


def test_unauthenticated_caller_does_not_receive_token_gated_raw_readme():
    _state["profile"] = "raw_private"
    text = _readme_text(f"https://github.com/{PRIVATE_OWNER}/{PRIVATE_REPO}/tree/release")
    assert PRIVATE_MARKER not in text


def test_unauthenticated_caller_does_not_receive_token_gated_subdirectory_readme():
    _state["profile"] = "subdir_private"
    text = _readme_text(
        f"https://github.com/{PRIVATE_OWNER}/{PRIVATE_REPO}/tree/release/docs/internal"
    )
    assert PRIVATE_MARKER not in text


def test_unauthenticated_caller_does_not_receive_token_gated_api_readme():
    _state["profile"] = "api_private"
    text = _readme_text(f"https://github.com/{PRIVATE_OWNER}/{PRIVATE_REPO}")
    assert PRIVATE_MARKER not in text


def test_unauthenticated_caller_still_receives_public_readme():
    _state["profile"] = "public"
    text = _readme_text(f"https://github.com/{PUBLIC_OWNER}/{PUBLIC_REPO}")
    assert PUBLIC_MARKER in text
