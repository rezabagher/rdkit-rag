import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from rdkit_rag.config import Config
from rdkit_rag.models import Chunk
from rdkit_rag.retriever import EmptyIndexError, Retriever, SearchResult
from rdkit_rag.server import (
    SearchClient,
    SearchService,
    connect,
    make_server,
    result_from_dict,
    result_to_dict,
    server_url,
)
from rdkit_rag.store import save_chunks, save_embeddings


def _chunk(path: str, symbol: str, content: str) -> Chunk:
    return Chunk(
        id=f"{path}-{symbol}",
        file_path=path,
        language="C++",
        symbol_name=symbol,
        start_line=1,
        end_line=5,
        content=content,
    )


def _write_index(config: Config, chunks: list[Chunk]) -> None:
    save_chunks(chunks, config.chunks_path)
    save_embeddings(np.eye(len(chunks), DIM, dtype="float32"), config.embeddings_path)


DIM = 4


class FakeEmbeddings:
    model_name = "fake"

    def __init__(self):
        self.queries = 0

    def embed_query(self, text):
        self.queries += 1
        return np.ones(DIM, dtype="float32")


SSSR_CHUNKS = [
    _chunk("Code/GraphMol/FindRings.cpp", "MolOps::findSSSR", "int findSSSR() { rings(); }"),
    _chunk(
        "Code/GraphMol/Wrap/MolOps.cpp",
        "getSSSR",
        "VECT_INT_VECT getSSSR(ROMol &mol) {\n  MolOps::findSSSR(mol, rings);\n}",
    ),
    _chunk("Code/GraphMol/Wrap/MolOps.cpp", "wrap", 'python::def("GetSSSR", getSSSR);'),
]


@pytest.fixture
def running(tmp_path: Path):
    """A server on a free port for an index in tmp_path."""
    config = Config(data_dir=tmp_path, server_url="")
    _write_index(config, SSSR_CHUNKS)
    embeddings = FakeEmbeddings()

    def make_retriever(config, embedding_service=None):
        return Retriever(config, embedding_service=embedding_service or embeddings)

    service = SearchService(config, make_retriever)
    server = make_server(service, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    url = server_url(server.server_address[1])
    yield Config(data_dir=tmp_path, server_url=url), service, embeddings
    server.shutdown()
    server.server_close()


def test_results_survive_the_round_trip(running):
    config, _, _ = running
    client = connect(config)
    assert client is not None

    for mode in ("keyword", "hybrid"):
        remote = client.search("findSSSR getSSSR", top_k=3, mode=mode)
        local = Retriever(config, embedding_service=FakeEmbeddings()).search(
            "findSSSR getSSSR", top_k=3, mode=mode
        )
        assert remote == local
    wrapper = next(r for r in remote if r.chunk.symbol_name == "getSSSR")
    assert wrapper.python_names == ["GetSSSR"]
    assert wrapper.calls == SSSR_CHUNKS[0]


def test_result_dict_conversion_is_lossless():
    original = SearchResult(
        chunk=SSSR_CHUNKS[1],
        score=0.5,
        vector_rank=2,
        keyword_rank=None,
        linked_from="getSSSR in Docs/x.md",
        python_names=["GetSSSR"],
        calls=SSSR_CHUNKS[0],
    )
    assert result_from_dict(result_to_dict(original)) == original


def test_errors_are_raised_again_on_the_client(running, tmp_path: Path):
    config, _, _ = running
    client = connect(config)
    assert client is not None
    with pytest.raises(ValueError, match="Unknown search mode"):
        client.search("rings", mode="fuzzy")

    for name in ("chunks.jsonl", "embeddings.npy"):
        (tmp_path / name).unlink()
    with pytest.raises(EmptyIndexError):
        client.search("rings")


def test_the_server_reloads_a_rebuilt_index_and_keeps_the_model(running):
    config, service, embeddings = running
    client = connect(config)
    assert client is not None
    before = client.search("kekulize", 5, "keyword")
    assert "KekulizeFragment" not in {r.chunk.symbol_name for r in before}

    new = [_chunk("Code/GraphMol/Kekulize.cpp", "KekulizeFragment", "void kekulize() {}")]
    _write_index(config, [*SSSR_CHUNKS, *new])
    # Make sure the modification time changes even on coarse file systems.
    os.utime(config.chunks_path, ns=(1, 1))

    results = client.search("kekulize", 5, "hybrid")
    assert results[0].chunk.symbol_name == "KekulizeFragment"
    assert service.retriever.loaded_embedding_service is embeddings


def test_connect_only_uses_a_server_for_the_same_index(running, tmp_path: Path):
    config, _, _ = running
    assert connect(config) is not None
    other = Config(data_dir=tmp_path / "other", server_url=config.server_url)
    assert connect(other) is None


def test_requests_for_other_host_names_are_refused(running):
    config, _, _ = running
    request = urllib.request.Request(
        config.server_url + "/health", headers={"Host": "attacker.example:8765"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with pytest.raises(urllib.error.HTTPError) as error:
        opener.open(request, timeout=5)
    assert error.value.code == 403


@pytest.mark.parametrize("url", ["", "off", "OFF", "http://192.0.2.1:8765"])
def test_connect_can_be_disabled_and_ignores_remote_hosts(tmp_path: Path, url):
    assert connect(Config(data_dir=tmp_path, server_url=url)) is None


def test_connect_returns_none_quickly_when_no_server_runs(tmp_path: Path):
    # Port 9 (discard) is closed on a normal machine: connection refused.
    config = Config(data_dir=tmp_path, server_url="http://127.0.0.1:9")
    assert connect(config) is None
    assert SearchClient("http://127.0.0.1:9").data_dir() is None


def test_the_client_ignores_proxy_settings(running, monkeypatch):
    config, _, _ = running
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    client = connect(config)
    assert client is not None
    assert client.search("findSSSR", 1, "keyword")
