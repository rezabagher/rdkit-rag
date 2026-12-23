"""Tests for plain-English descriptions of code.

Pseudocode:

    CHECK the key ignores line numbers but changes with the code
    CHECK only implementation chunks get a description, placed before the
        code in the embedding text
    CHECK loading skips the header and a cut-off last line, local
        descriptions override shipped ones, and the shipped file installs
    CHECK describe skips described or repeated code, appends each
        description as it is written, and stops after repeated failures
    INDEX a small repository with descriptions:
        CHECK they are embedded but never stored as code or keyword-searched
        CHECK a new description re-embeds only its chunk
    RUN the describe command, with and without an index
"""

import gzip
import json
from pathlib import Path

import pytest
from test_indexer import FakeEmbeddingService
from typer.testing import CliRunner

from rdkit_rag import descriptions as desc
from rdkit_rag.cli import app
from rdkit_rag.config import Config
from rdkit_rag.descriptions import (
    available_descriptions,
    chunks_to_describe,
    description_key,
    generate_descriptions,
    load_descriptions,
    needs_description,
    shipped_descriptions_path,
    with_descriptions,
)
from rdkit_rag.embeddings import build_contextual_text
from rdkit_rag.indexer import run_index
from rdkit_rag.keyword import KeywordIndex
from rdkit_rag.models import Chunk
from rdkit_rag.ollama_client import OllamaClient, OllamaRequestError
from rdkit_rag.store import load_chunks, load_embeddings, load_metadata


def _chunk(path="Code/GraphMol/Crippen.cpp", content="double calcLogP() {}", start=10, lang="C++"):
    return Chunk(
        id=f"{path}:{start}",
        file_path=path,
        language=lang,
        symbol_name="calcLogP",
        start_line=start,
        end_line=start + content.count("\n"),
        content=content,
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def no_shipped(monkeypatch, tmp_path):
    """No shipped descriptions, so tests see only what they write."""
    missing = tmp_path / "shipped.jsonl.gz"
    monkeypatch.setattr(desc, "shipped_descriptions_path", lambda: missing)
    return missing


def test_the_key_ignores_line_numbers_but_not_the_code():
    chunk = _chunk()
    moved = _chunk(start=500)
    edited = _chunk(content="double calcLogP() { return 1; }")
    assert description_key(chunk) == description_key(moved)
    assert description_key(chunk) != description_key(edited)


@pytest.mark.parametrize(
    "chunk, expected",
    [
        (_chunk(), True),
        (_chunk(path="rdkit/Chem/Crippen.py", lang="Python"), True),
        (_chunk(path="Code/GraphMol/Crippen.h"), False),  # a header
        (_chunk(path="Docs/Book/GettingStarted.md", lang="Markdown"), False),
        (_chunk(path="Code/GraphMol/catch_crippen.cpp"), False),  # a test
    ],
)
def test_which_chunks_get_a_description(chunk, expected):
    assert needs_description(chunk) is expected


def test_the_description_is_embedded_before_the_code():
    plain = _chunk()
    described = plain.model_copy(update={"description": "Computes Crippen logP."})
    assert build_contextual_text(described) == build_contextual_text(plain).replace(
        "Content:\n\n", "Content:\n\nDescription: Computes Crippen logP.\n\n"
    )
    # Unchanged for chunks without one, so existing embeddings stay valid.
    assert build_contextual_text(plain).endswith("Content:\n\ndouble calcLogP() {}")


def test_loading_skips_headers_and_a_cut_off_last_line(tmp_path):
    shipped = tmp_path / "d.jsonl.gz"
    with gzip.open(shipped, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"model": "qwen3:1.7b"}) + "\n")
        f.write(json.dumps({"key": "a", "description": "A."}) + "\n")
    local = tmp_path / "d.jsonl"
    local.write_text(json.dumps({"key": "b", "description": "B."}) + '\n{"key": "c", "descr')

    assert load_descriptions(shipped) == {"a": "A."}
    assert load_descriptions(local) == {"b": "B."}
    assert load_descriptions(tmp_path / "missing.jsonl") == {}


def test_local_descriptions_override_the_shipped_ones(tmp_path, monkeypatch):
    shipped = tmp_path / "shipped.jsonl.gz"
    with gzip.open(shipped, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"key": "a", "description": "shipped"}) + "\n")
        f.write(json.dumps({"key": "b", "description": "shipped"}) + "\n")
    monkeypatch.setattr(desc, "shipped_descriptions_path", lambda: shipped)
    config = Config(data_dir=tmp_path / "data", use_descriptions=True)
    _write_jsonl(config.descriptions_path, [{"key": "b", "description": "local"}])

    assert available_descriptions(config) == {"a": "shipped", "b": "local"}
    off = Config(data_dir=tmp_path / "data", use_descriptions=False)
    assert available_descriptions(off) == {}


def test_descriptions_setting(monkeypatch):
    monkeypatch.setenv("RDKIT_RAG_DESCRIPTIONS", "off")
    assert not Config().use_descriptions
    monkeypatch.setenv("RDKIT_RAG_DESCRIPTIONS", "on")
    assert Config().use_descriptions


def test_the_shipped_file_is_installed_and_readable():
    path = shipped_descriptions_path()
    assert path.exists()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline())
    assert header["model"] and header["rdkit_commit"]
    assert len(load_descriptions(path)) == header["descriptions"] > 10_000


def test_only_implementation_chunks_get_their_description():
    code, header = _chunk(), _chunk(path="Code/GraphMol/Crippen.h")
    found = {description_key(code): "Code.", description_key(header): "Header."}
    described = with_descriptions([code, header], found)
    assert [c.description for c in described] == ["Code.", None]


def test_chunks_to_describe_skips_described_and_repeated_code():
    a, a_again, b = _chunk(), _chunk(start=99), _chunk(content="int other() {}")
    assert chunks_to_describe([a, a_again, b], {}) == [a, b]
    assert chunks_to_describe([a, b], {description_key(a): "Done."}) == [b]


class FakeOllama:
    def __init__(self, replies=None, failures=0):
        self.prompts: list[str] = []
        self.replies = replies or {}
        self.failures = failures

    def complete(self, prompt, max_tokens):
        if self.failures:
            self.failures -= 1
            raise OllamaRequestError("Server disconnected")
        self.prompts.append(prompt)
        return self.replies.get(len(self.prompts), "  Computes the\n Crippen logP.  ")


def test_generated_descriptions_are_appended_as_they_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(desc, "_RETRY_DELAY_SECONDS", 0)
    out = tmp_path / "descriptions.jsonl"
    out.write_text('{"key": "x", "description": "kept"}\n{"key": "cut')
    a, b = _chunk(), _chunk(content="int other() {}")
    client = FakeOllama(replies={2: ""}, failures=1)  # one dropped request
    done = []

    written = generate_descriptions([a, b], client, out, progress=done.append)

    assert written == 1  # an empty reply is not saved
    assert done == [1, 2]
    assert "File: Code/GraphMol/Crippen.cpp\nSymbol: calcLogP" in client.prompts[0]
    assert load_descriptions(out) == {
        "x": "kept",
        description_key(a): "Computes the Crippen logP.",
    }


def test_repeated_ollama_failures_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(desc, "_RETRY_DELAY_SECONDS", 0)
    with pytest.raises(OllamaRequestError):
        generate_descriptions([_chunk()], FakeOllama(failures=3), tmp_path / "d.jsonl")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "Code").mkdir(parents=True)
    (root / "Code" / "crippen.py").write_text(
        "def calc_logp(mol):\n    return 1.0\n\n\ndef calc_mr(mol):\n    return 2.0\n"
    )
    (root / "Docs").mkdir()
    (root / "Docs" / "guide.md").write_text("# LogP\n\nCompute logP.\n")
    return root


def _index(repo, config):
    service = FakeEmbeddingService()
    return run_index(repo, config, embedding_service=service), service


def test_indexing_embeds_descriptions_but_stores_and_searches_the_code(repo, tmp_path, no_shipped):
    config = Config(data_dir=tmp_path / "data", embedding_model="fake", use_descriptions=True)
    plain = Config(data_dir=tmp_path / "plain", embedding_model="fake", use_descriptions=False)
    _index(repo, plain)
    logp = next(c for c in load_chunks(plain.chunks_path) if c.symbol_name == "calc_logp")
    _write_jsonl(
        config.descriptions_path,
        [{"key": description_key(logp), "description": "Octanol-water partition."}],
    )

    result, service = _index(repo, config)

    assert result.chunks_described == 1
    assert load_metadata(config.metadata_path).chunks_described == 1
    assert sum("Description: Octanol-water partition." in t for t in service.embedded) == 1
    chunks = load_chunks(config.chunks_path)
    assert [c.content for c in chunks] == [c.content for c in load_chunks(plain.chunks_path)]
    # The keyword index is built from the code alone.
    keyword = KeywordIndex.load(config.keyword_weights_path, config.keyword_vocab_path)
    assert "octanol" not in keyword.vocab


def test_a_new_description_reembeds_only_its_chunk(repo, tmp_path, no_shipped):
    config = Config(data_dir=tmp_path / "data", embedding_model="fake", use_descriptions=True)
    _index(repo, config)
    before = load_embeddings(config.embeddings_path)
    chunks = load_chunks(config.chunks_path)
    logp = next(c for c in chunks if c.symbol_name == "calc_logp")

    _write_jsonl(config.descriptions_path, [{"key": description_key(logp), "description": "D."}])
    result, service = _index(repo, config)
    assert result.chunks_embedded == 1 and len(service.embedded) == 1

    # Turning descriptions off embeds that chunk without it again.
    off = Config(data_dir=config.data_dir, embedding_model="fake", use_descriptions=False)
    result, _ = _index(repo, off)
    assert result.chunks_embedded == 1
    assert (load_embeddings(config.embeddings_path) == before).all()


def test_describe_command(repo, tmp_path, monkeypatch, no_shipped):
    config = Config(data_dir=tmp_path / "data", embedding_model="fake", use_descriptions=True)
    _index(repo, config)
    monkeypatch.setenv("RDKIT_RAG_DATA_DIR", str(config.data_dir))
    monkeypatch.setenv("RDKIT_RAG_DESCRIPTIONS", "on")
    fake = FakeOllama()
    monkeypatch.setattr("rdkit_rag.cli._available_ollama", lambda config, model: fake)

    result = CliRunner().invoke(app, ["describe", "--limit", "1"])
    assert result.exit_code == 0, result.output
    assert "2 chunks have no description; describing 1" in result.output
    assert len(load_descriptions(config.descriptions_path)) == 1

    result = CliRunner().invoke(app, ["describe"])
    assert "1 chunks have no description; describing 1" in result.output
    assert f"rdkit-rag index {repo.resolve()}" in result.output

    result = CliRunner().invoke(app, ["describe"])
    assert "Every implementation chunk already has a description." in result.output


def test_describe_needs_an_index(tmp_path, monkeypatch):
    monkeypatch.setenv("RDKIT_RAG_DATA_DIR", str(tmp_path / "none"))
    result = CliRunner().invoke(app, ["describe"])
    assert result.exit_code == 1
    assert "run `rdkit-rag index <repo>` first" in result.output


def test_ollama_complete_sends_one_prompt_without_thinking():
    sent = {}

    class _Chat:
        def chat(self, **kwargs):
            sent.update(kwargs)
            return {"message": {"content": "<think>hmm</think> Computes logP."}}

    class _Client(OllamaClient):
        def _client(self):
            return _Chat()

    assert _Client("qwen3:1.7b").complete("Describe this.", max_tokens=100) == "Computes logP."
    assert sent["messages"] == [{"role": "user", "content": "Describe this."}]
    assert sent["think"] is False
    assert sent["options"] == {"temperature": 0, "num_predict": 100}
