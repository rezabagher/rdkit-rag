"""A local search server that keeps the index and embedding model loaded.

A search on its own takes about 0.05 s, but every `rdkit-rag search` run
first spends ~4 s importing PyTorch and loading the embedding model.
`rdkit-rag serve` does that once and answers searches over HTTP on
127.0.0.1. `search` and `ask` use a running server automatically and fall
back to searching in-process when there is none.

The server only listens on the loopback interface and only answers
JSON requests addressed to 127.0.0.1 or localhost without an Origin header,
so web pages open in a browser can't use it. Searches run one at a time; the
index is reloaded when its files change (after `rdkit-rag index`).

Pseudocode:

    SERVE:
        load the index and the embedding model once
        listen on 127.0.0.1 only
        ON a search request (query, number of results, mode):
            refuse it unless it is JSON, has no Origin header and is
                addressed to 127.0.0.1 or localhost
            IF the index files changed: reload the index
                (keep the loaded model IF the new index uses the same one)
            search, one request at a time
            reply with the results as JSON

    CONNECT:                                    (used by search and ask)
        IF RDKIT_RAG_SERVER is off or not a local address: no server
        ask the server which index folder it serves
        use it only IF it is this index; ELSE search in-process
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import Config
from .models import Chunk
from .retriever import CorruptIndexError, EmptyIndexError, Retriever, SearchResult

DEFAULT_PORT = 8765
HOST = "127.0.0.1"
# Host names a request may be addressed to. Anything else (a web page that
# points its own domain at 127.0.0.1, "DNS rebinding") is refused.
_LOCAL_NAMES = ("127.0.0.1", "localhost")

# How long the client waits for the server. Searches are fast once the
# server is up; the health check must not slow down a run without a server.
HEALTH_TIMEOUT = 0.5
SEARCH_TIMEOUT = 60.0
# A connection that sends nothing for this long is closed.
REQUEST_TIMEOUT = 5.0
MAX_REQUEST_BYTES = 64 * 1024
MAX_TOP_K = 1000

# Errors that are sent back to the client and raised there again.
_ERRORS: dict[str, type[Exception]] = {
    "EmptyIndexError": EmptyIndexError,
    "CorruptIndexError": CorruptIndexError,
    "ValueError": ValueError,
}


class ServerUnavailableError(Exception):
    pass


def result_to_dict(result: SearchResult) -> dict[str, Any]:
    return {
        "chunk": result.chunk.model_dump(),
        "score": result.score,
        "vector_rank": result.vector_rank,
        "keyword_rank": result.keyword_rank,
        "linked_from": result.linked_from,
        "python_names": result.python_names,
        "calls": result.calls.model_dump() if result.calls is not None else None,
    }


def result_from_dict(data: dict[str, Any]) -> SearchResult:
    calls = data.get("calls")
    return SearchResult(
        chunk=Chunk.model_validate(data["chunk"]),
        score=data["score"],
        vector_rank=data.get("vector_rank"),
        keyword_rank=data.get("keyword_rank"),
        linked_from=data.get("linked_from"),
        python_names=list(data.get("python_names") or []),
        calls=Chunk.model_validate(calls) if calls is not None else None,
    )


def _index_signature(config: Config) -> tuple[int | None, ...]:
    """Modification times of the index files; changes when it is rebuilt."""
    paths = (config.metadata_path, config.chunks_path, config.embeddings_path)
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in paths)


class SearchService:
    """Searches with a Retriever that is replaced when the index changes.
    The embedding model is kept across reloads if the index still uses it."""

    def __init__(self, config: Config, make_retriever: Callable[..., Retriever] = Retriever):
        self.config = config
        self._make_retriever = make_retriever
        self._signature = _index_signature(config)
        self.retriever = make_retriever(config)
        # Connections are handled in threads, searches one at a time.
        self._lock = threading.Lock()

    def _reload_if_changed(self) -> None:
        signature = _index_signature(self.config)
        if signature == self._signature:
            return
        service = self.retriever.loaded_embedding_service
        retriever = self._make_retriever(self.config)
        # Keep the loaded model unless the rebuilt index uses another one.
        if service is not None and retriever.embedding_model_name() == service.model_name:
            retriever = self._make_retriever(self.config, embedding_service=service)
        self.retriever = retriever
        self._signature = signature

    def warm_up(self) -> int:
        """Load everything a search needs; returns the number of chunks."""
        chunks = self.retriever.chunks
        self.retriever.search("warm up", top_k=1)
        return len(chunks)

    def search(self, query: str, top_k: int, mode: str) -> list[SearchResult]:
        with self._lock:
            self._reload_if_changed()
            return self.retriever.search(query, top_k=top_k, mode=mode)


def _handler(service: SearchService, quiet: bool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _is_local(self) -> bool:
            """Refuse requests from web pages: those addressed to another
            host name (DNS rebinding) or sent with an Origin header."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host in _LOCAL_NAMES and "Origin" not in self.headers:
                return True
            self._send(403, {"error": "Only local requests are served"})
            return False

        def do_GET(self) -> None:
            if not self._is_local():
                return
            if self.path != "/health":
                self._send(404, {"error": f"Unknown path {self.path}"})
                return
            self._send(200, {"data_dir": str(service.config.data_dir.resolve())})

        def do_POST(self) -> None:
            if not self._is_local():
                return
            if self.path != "/search":
                self._send(404, {"error": f"Unknown path {self.path}"})
                return
            # A JSON content type can't be sent by a web page without a CORS
            # preflight, which this server never answers.
            if self.headers.get_content_type() != "application/json":
                self._send(415, {"error": "Expected Content-Type: application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError(f"Content-Length must be 1-{MAX_REQUEST_BYTES}")
                request = json.loads(self.rfile.read(length))
                query = str(request["query"])
                top_k = int(request.get("top_k", 8))
                mode = str(request.get("mode", "hybrid"))
                if not 1 <= top_k <= MAX_TOP_K:
                    raise ValueError(f"top_k must be 1-{MAX_TOP_K}")
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self._send(400, {"error": f"Bad request: {e}", "type": "ValueError"})
                return

            start = time.perf_counter()
            try:
                results = service.search(query, top_k, mode)
            except tuple(_ERRORS.values()) as e:
                self._send(400, {"error": str(e), "type": type(e).__name__})
                return
            self._send(200, {"results": [result_to_dict(r) for r in results]})
            if not quiet:
                seconds = time.perf_counter() - start
                print(f"{mode} search in {seconds:.2f} s: {query}", flush=True)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # searches are reported in do_POST instead

    return Handler


def make_server(service: SearchService, port: int = DEFAULT_PORT, quiet: bool = False):
    """An HTTP server on 127.0.0.1 (port 0 picks a free port). Each
    connection gets a thread, so an idle one can't block the others."""
    server = ThreadingHTTPServer((HOST, port), _handler(service, quiet))
    server.daemon_threads = True
    return server


class SearchClient:
    """Searches through a running server. Has the same search() as
    Retriever, so `ask` and `eval` can use either."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        # The server is on localhost: never go through a proxy configured in
        # the environment (http_proxy, all_proxy, ...).
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path: str, payload: dict | None, timeout: float) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.url + path, data=data, headers={"Content-Type": "application/json"}
        )
        # Anything that isn't an rdkit-rag server answering with a JSON
        # object counts as no server.
        unavailable = (urllib.error.URLError, http.client.HTTPException, OSError, ValueError)
        try:
            try:
                with self._opener.open(request, timeout=timeout) as response:
                    status, body = response.status, json.loads(response.read())
            except urllib.error.HTTPError as e:
                status, body = e.code, json.loads(e.read())
        except unavailable as e:
            raise ServerUnavailableError(f"No search server at {self.url}: {e}") from e
        if not isinstance(body, dict):
            raise ServerUnavailableError(f"No search server at {self.url}: unexpected reply")
        return status, body

    def data_dir(self) -> str | None:
        """The server's index directory, or None if no server answers."""
        try:
            status, payload = self._request("/health", None, HEALTH_TIMEOUT)
        except ServerUnavailableError:
            return None
        data_dir = payload.get("data_dir")
        return data_dir if status == 200 and isinstance(data_dir, str) else None

    def search(self, query: str, top_k: int = 8, mode: str = "hybrid") -> list[SearchResult]:
        payload = {"query": query, "top_k": top_k, "mode": mode}
        status, response = self._request("/search", payload, SEARCH_TIMEOUT)
        if status != 200:
            error = _ERRORS.get(response.get("type", ""), ServerUnavailableError)
            raise error(str(response.get("error", f"Search server returned HTTP {status}")))
        try:
            return [result_from_dict(r) for r in response["results"]]
        except (KeyError, TypeError, ValueError) as e:
            raise ServerUnavailableError(f"Unexpected reply from {self.url}: {e}") from e


def server_url(port: int) -> str:
    return f"http://{HOST}:{port}"


def connect(config: Config) -> SearchClient | None:
    """A client for the search server, if one is running for this index.

    RDKIT_RAG_SERVER sets the URL (default http://127.0.0.1:8765); "off"
    disables the server. Only a loopback server is used, and only if it
    serves the same index directory as this configuration.
    """
    url = config.server_url.strip()
    if not url or url.lower() == "off":
        return None
    if urlsplit(url).hostname not in _LOCAL_NAMES:
        return None
    client = SearchClient(url)
    served = client.data_dir()
    if served is None or Path(served) != config.data_dir.resolve():
        return None
    return client
