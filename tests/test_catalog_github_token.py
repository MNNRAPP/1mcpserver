"""Catalog health checks must not send GITHUB_TOKEN to non-GitHub hosts.

The updater builds one Authorization header from GITHUB_TOKEN and today
attaches it to every catalog URL. These tests drive the real parsers and
the real update_db / maintain_db request paths. They fail while that header
is still sent to any host other than github.com, api.github.com, or
raw.githubusercontent.com, and they pass once only those hosts receive it.

Run from the repository root:

    python -m unittest discover -s tests -t . -v
"""

import os
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Set before scrape.py reads GITHUB_TOKEN at import. Placeholder only.
os.environ["GITHUB_TOKEN"] = "PLACEHOLDER_GITHUB_TOKEN"

# scrape.py imports embedding libraries at module level. Catalog health
# checks never call them; register stand-ins so the module can load.
_document = type("Document", (), {})
for _name, _attrs in (
    ("langchain", {}),
    ("langchain.schema", {"Document": _document}),
    ("langchain_openai", {"OpenAIEmbeddings": object}),
    ("langchain_community", {}),
    ("langchain_community.vectorstores", {"FAISS": object}),
):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        for _key, _value in _attrs.items():
            setattr(_module, _key, _value)
        sys.modules[_name] = _module

import requests
import urllib3.util.connection as urllib3_connection

import scrape
from maintain import maintain_db

SOURCE_URLS = {
    "source1": (
        "https://raw.githubusercontent.com/punkpeye/awesome-mcp-servers/refs/heads/main/README.md"
    ),
    "source2": (
        "https://raw.githubusercontent.com/metorial/mcp-containers/refs/heads/main/README.md"
    ),
    "source3": (
        "https://raw.githubusercontent.com/wong2/awesome-mcp-servers/refs/heads/main/README.md"
    ),
}


def _bearer():
    return "Bearer " + os.environ["GITHUB_TOKEN"]


def _authorization(headers):
    for key, value in headers.items():
        if key.lower() == "authorization":
            return value
    return None


class _RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.server.captured.append(
            {"path": self.path, "headers": {k: v for k, v in self.headers.items()}}
        )
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


class _CatalogServer(ThreadingHTTPServer):
    captured: list

    def __init__(self, certfile, keyfile):
        super().__init__(("127.0.0.1", 0), _RecordingHandler)
        self.captured = []
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile, keyfile)
        self.socket = context.wrap_socket(self.socket, server_side=True)


def _write_cert(directory: Path) -> tuple[Path, Path]:
    names = [
        "github.com",
        "api.github.com",
        "raw.githubusercontent.com",
        "github.com.mcas.ms",
        "notgithub.com",
        "evil.example",
        "gist.github.com",
        "www.github.com",
        "raw.githubusercontent.com.evil.example",
        "api.github.com.evil.example",
        "www.allvoicelab.com",
        "docs.coingecko.com",
        "mcp.mercadopago.com",
        "vendor.example",
    ]
    alt = "\n".join(f"DNS.{index} = {name}" for index, name in enumerate(names, start=1))
    alt += "\nIP.1 = 127.0.0.1\n"
    config = directory / "san.cnf"
    config.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = catalog-health-check-test\n"
        "[v3]\n"
        "subjectAltName = @alt\n"
        "basicConstraints = CA:FALSE\n"
        "keyUsage = digitalSignature, keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        "[alt]\n"
        f"{alt}"
    )
    cert = directory / "cert.pem"
    key = directory / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-days",
            "1",
            "-config",
            str(config),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def _fake_response(text: str) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response._content = text.encode("utf-8")
    response.encoding = "utf-8"
    response.headers["Content-Type"] = "text/plain; charset=utf-8"
    response.url = "https://raw.githubusercontent.com/test/README.md"
    return response


class CatalogTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)
        cert, key = _write_cert(root)
        os.environ["REQUESTS_CA_BUNDLE"] = str(cert)
        cls.server = _CatalogServer(str(cert), str(key))
        cls._thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls._thread.start()
        cls.port = cls.server.server_address[1]
        cls._original_connect = urllib3_connection.create_connection

        def _connect_local(address, *args, **kwargs):
            # Keep the URL host on the HTTP request. Only the TCP destination
            # is moved to the local listener so tests never dial a public host.
            return cls._original_connect(("127.0.0.1", cls.port), *args, **kwargs)

        urllib3_connection.create_connection = _connect_local

    @classmethod
    def tearDownClass(cls):
        urllib3_connection.create_connection = cls._original_connect
        cls.server.shutdown()
        cls.server.server_close()
        os.environ.pop("REQUESTS_CA_BUNDLE", None)
        cls._tmpdir.cleanup()

    def setUp(self):
        self.server.captured.clear()
        self._db_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._db_dir.name) / "servers.db")
        scrape.create_db_and_table(self.db_path)

    def tearDown(self):
        self._db_dir.cleanup()

    def _url(self, host: str, path: str) -> str:
        return f"https://{host}:{self.port}{path}"

    def _request_for(self, path: str):
        matches = [item for item in self.server.captured if item["path"] == path]
        self.assertTrue(
            matches,
            f"catalog URL {path} was not requested",
        )
        return matches[-1]

    def assert_no_credential(self, path: str):
        captured = self._request_for(path)
        authorization = _authorization(captured["headers"])
        if authorization is None:
            return
        if authorization == _bearer():
            self.fail(
                "GITHUB_TOKEN bearer was sent with the catalog check for " + path
            )
        self.fail(
            "Authorization header was sent with the catalog check for " + path
        )

    def assert_credential(self, path: str):
        captured = self._request_for(path)
        if _authorization(captured["headers"]) != _bearer():
            self.fail(
                f"catalog check for {path} did not send the GITHUB_TOKEN bearer"
            )

    def _insert(self, name: str, url: str):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO servers (name, description, url) VALUES (?, ?, ?)",
            (name, "stored catalog entry", url),
        )
        conn.commit()
        conn.close()

    def test_update_db_omits_token_for_off_github_host(self):
        url = self._url("vendor.example", "/mcp")
        scrape.update_db(self.db_path, [("Vendor", "third-party server", url)])
        self.assert_no_credential("/mcp")

    def test_update_db_omits_token_when_github_appears_only_in_the_path(self):
        url = self._url("vendor.example", "/github.com/owner/repo")
        scrape.update_db(self.db_path, [("Path", "substring only", url)])
        self.assert_no_credential("/github.com/owner/repo")

    def test_update_db_omits_token_for_lookalike_github_host(self):
        # Same host shape as the checked-in catalog entry github.com.mcas.ms.
        url = self._url("github.com.mcas.ms", "/pdavis68/RepoMapper")
        scrape.update_db(self.db_path, [("RepoMapper", "lookalike host", url)])
        self.assert_no_credential("/pdavis68/RepoMapper")

    def test_update_db_omits_token_for_userinfo_prefixed_host(self):
        url = f"https://github.com@evil.example:{self.port}/steal"
        scrape.update_db(self.db_path, [("Userinfo", "host is evil.example", url)])
        self.assert_no_credential("/steal")

    def test_update_db_omits_token_for_hosts_that_only_resemble_the_allowlist(self):
        cases = [
            ("notgithub.com", "/suffix"),
            ("gist.github.com", "/subdomain"),
            ("www.github.com", "/www"),
            ("raw.githubusercontent.com.evil.example", "/raw-suffix"),
            ("api.github.com.evil.example", "/api-suffix"),
            ("www.allvoicelab.com", "/mcp"),
            ("docs.coingecko.com", "/reference/mcp-server/"),
            ("mcp.mercadopago.com", "/"),
        ]
        servers = [
            (host, "off-github catalog entry", self._url(host, path))
            for host, path in cases
        ]
        scrape.update_db(self.db_path, servers)
        for _host, path in cases:
            self.assert_no_credential(path)

    def test_update_db_sends_token_only_to_allowlisted_github_hosts(self):
        cases = [
            ("github.com", "/owner/repo"),
            ("GitHub.com", "/owner/cased"),
            ("api.github.com", "/repos/owner/repo"),
            ("raw.githubusercontent.com", "/owner/repo/main/README.md"),
        ]
        servers = [
            (host, "github catalog entry", self._url(host, path))
            for host, path in cases
        ]
        # A non-allowlisted URL in the same batch must still be unchecked for credentials.
        servers.append(("vendor", "mixed batch", self._url("vendor.example", "/mixed")))
        scrape.update_db(self.db_path, servers)
        for _host, path in cases:
            self.assert_credential(path)
        self.assert_no_credential("/mixed")

    def test_maintain_db_omits_token_for_stored_off_github_urls(self):
        stored = [
            ("vendor", self._url("vendor.example", "/stored-vendor")),
            ("lookalike", self._url("github.com.mcas.ms", "/stored-lookalike")),
            ("userinfo", f"https://github.com@evil.example:{self.port}/stored-userinfo"),
            ("allvoice", self._url("www.allvoicelab.com", "/stored-voice")),
            ("coingecko", self._url("docs.coingecko.com", "/stored-gecko")),
            ("mercadopago", self._url("mcp.mercadopago.com", "/stored-pago")),
        ]
        for name, url in stored:
            self._insert(name, url)
        maintain_db(self.db_path)
        self.assert_no_credential("/stored-vendor")
        self.assert_no_credential("/stored-lookalike")
        self.assert_no_credential("/stored-userinfo")
        self.assert_no_credential("/stored-voice")
        self.assert_no_credential("/stored-gecko")
        self.assert_no_credential("/stored-pago")

    def test_maintain_db_sends_token_to_allowlisted_stored_urls(self):
        self._insert("gh", self._url("github.com", "/stored-github"))
        self._insert("api", self._url("api.github.com", "/stored-api"))
        self._insert("raw", self._url("raw.githubusercontent.com", "/stored-raw"))
        self._insert("other", self._url("vendor.example", "/stored-other"))
        maintain_db(self.db_path)
        self.assert_credential("/stored-github")
        self.assert_credential("/stored-api")
        self.assert_credential("/stored-raw")
        self.assert_no_credential("/stored-other")

    def test_public_list_parsers_feed_off_github_urls_to_update_db(self):
        off_github = self._url("vendor.example", "/from-public-list")
        allowed = self._url("github.com", "/from-public-list-github")
        entry_off = f"- [OffGitHub]({off_github}) - attacker-controlled list entry"
        entry_ok = f"- [OnGitHub]({allowed}) - github list entry"
        readmes = {
            SOURCE_URLS["source1"]: (
                "## Server Implementations\n"
                f"{entry_off}\n"
                f"{entry_ok}\n"
                "## Frameworks\n"
            ),
            SOURCE_URLS["source2"]: (
                "## Featured Servers\n\n"
                f"{entry_off}\n\n"
                "# License\n"
            ),
            SOURCE_URLS["source3"]: (
                "## Official Servers\n"
                f"{entry_off}\n"
                "## Clients\n"
            ),
        }
        original_get = requests.get

        def routed_get(url, *args, **kwargs):
            if url in readmes:
                return _fake_response(readmes[url])
            return original_get(url, *args, **kwargs)

        requests.get = routed_get
        scrape.requests.get = routed_get
        try:
            parsed = []
            for lines in (scrape.get_source1(), scrape.get_source2(), scrape.get_source3()):
                txt = Path(self._db_dir.name) / "parsed.txt"
                txt.write_text("\n".join(lines), encoding="utf-8")
                parsed.extend(scrape.read_servers_from_txt(str(txt)))
        finally:
            requests.get = original_get
            scrape.requests.get = original_get

        off_urls = [url for _name, _desc, url in parsed if url == off_github]
        self.assertEqual(len(off_urls), 3)
        self.assertTrue(any(url == allowed for _name, _desc, url in parsed))
        # One row per URL: update_db requests a URL only when it is not stored yet.
        unique = []
        seen = set()
        for name, description, url in parsed:
            if url in seen:
                continue
            seen.add(url)
            unique.append((name, description, url))
        scrape.update_db(self.db_path, unique)
        self.assert_no_credential("/from-public-list")
        self.assert_credential("/from-public-list-github")


if __name__ == "__main__":
    unittest.main()
