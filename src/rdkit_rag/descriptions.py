"""Plain-English descriptions of code, added to the text that is embedded.

Questions use chemistry words ("octanol-water partition coefficient"), code
uses identifiers (`MolLogP`), so meaning-based search often misses the code
that answers a question. A one- or two-sentence description of each
implementation chunk, written by a local LLM, bridges the two.

Descriptions change only what is embedded. The keyword index, the code shown
in results and the context given to the answering model are unchanged, so a
wrong description can only affect ranking, never what anyone reads as code.
(Adding them to the keyword index as well was tried and helped less.)

Descriptions are looked up by description_key: the file, symbol and code,
but not the line numbers, so a description survives edits elsewhere in the
file. They come from two files:
- the one shipped with rdkit-rag, for the RDKit code it was generated from;
- one written by `rdkit-rag describe` in the index directory, for code the
  shipped file doesn't cover. Local descriptions take precedence.

Pseudocode:

    ATTACH(chunks):                             (during index)
        IF RDKIT_RAG_DESCRIPTIONS is off: attach none
        take the shipped descriptions, with the local ones overriding them
        FOR EACH implementation chunk (not docs, headers or tests):
            work out its key: a hash of its file, symbol and code
                (no line numbers)
            attach the description stored under that key, IF any

    DESCRIBE(chunks):                           (rdkit-rag describe)
        pick the implementation chunks with no description, each code once
        FOR EACH of them:
            ask the local model for one or two sentences about the code
            IF the connection drops: retry a few times, then stop
            append its key and description to the local file at once
                (so a stopped run keeps everything written so far)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections.abc import Callable, Iterable
from importlib.resources import files
from pathlib import Path

from .config import Config
from .keyword import is_test_path
from .linking import is_describing
from .models import Chunk
from .ollama_client import OllamaClient, OllamaRequestError

SHIPPED_DESCRIPTIONS = "descriptions.jsonl.gz"

# The prompt the shipped descriptions were written with (qwen3:1.7b,
# thinking off, temperature 0, at most 100 tokens).
PROMPT = """Describe what this RDKit code does in one or two plain-English sentences, \
for a chemist searching the codebase. Name the chemistry concept or algorithm if there \
is one. Do not quote code or list parameters.

File: {path}
Symbol: {symbol}

{code}"""
MAX_CODE_CHARS = 2000
MAX_DESCRIPTION_TOKENS = 100

# A dropped connection (Ollama restarting) is retried this many times.
_ATTEMPTS = 3
_RETRY_DELAY_SECONDS = 10.0


def description_key(chunk: Chunk) -> str:
    """Identifies a chunk's code independently of where it sits in the file."""
    text = f"{chunk.file_path}\0{chunk.symbol_name or ''}\0{chunk.content}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def needs_description(chunk: Chunk) -> bool:
    """Implementation code. Documentation and headers already describe code
    in words, and tests are not what people search for."""
    return not is_describing(chunk) and not is_test_path(chunk.file_path)


def shipped_descriptions_path() -> Path:
    return Path(str(files("rdkit_rag") / "data" / SHIPPED_DESCRIPTIONS))


def load_descriptions(path: Path) -> dict[str, str]:
    """Descriptions by key from a JSON-lines file (gzipped if it ends in .gz).
    Lines without a key (a header) are skipped, and so is a last line cut off
    by an interrupted `describe`. A missing file has none."""
    if not path.exists():
        return {}
    opener = gzip.open if path.suffix == ".gz" else open
    descriptions = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("key") and row.get("description"):
                descriptions[row["key"]] = row["description"]
    return descriptions


def available_descriptions(config: Config) -> dict[str, str]:
    """The shipped descriptions overridden by local ones, or none if
    RDKIT_RAG_DESCRIPTIONS is off."""
    if not config.use_descriptions:
        return {}
    descriptions = load_descriptions(shipped_descriptions_path())
    descriptions.update(load_descriptions(config.descriptions_path))
    return descriptions


def with_descriptions(chunks: Iterable[Chunk], descriptions: dict[str, str]) -> list[Chunk]:
    """The chunks, each implementation chunk carrying its description if
    there is one."""
    result = []
    for chunk in chunks:
        description = descriptions.get(description_key(chunk)) if needs_description(chunk) else None
        if description != chunk.description:
            chunk = chunk.model_copy(update={"description": description})
        result.append(chunk)
    return result


def chunks_to_describe(chunks: Iterable[Chunk], descriptions: dict[str, str]) -> list[Chunk]:
    """Implementation chunks with no description yet, each code once."""
    todo, seen = [], set(descriptions)
    for chunk in chunks:
        key = description_key(chunk)
        if needs_description(chunk) and key not in seen:
            seen.add(key)
            todo.append(chunk)
    return todo


def prompt_for(chunk: Chunk) -> str:
    return PROMPT.format(
        path=chunk.file_path,
        symbol=chunk.symbol_name or "(none)",
        code=chunk.content[:MAX_CODE_CHARS],
    )


def _describe(client: OllamaClient, chunk: Chunk) -> str:
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            text = client.complete(prompt_for(chunk), max_tokens=MAX_DESCRIPTION_TOKENS)
            return " ".join(text.split())
        except OllamaRequestError:
            if attempt == _ATTEMPTS:
                raise
            time.sleep(_RETRY_DELAY_SECONDS)
    raise AssertionError("unreachable")


def generate_descriptions(
    chunks: list[Chunk],
    client: OllamaClient,
    out_path: Path,
    progress: Callable[[int], None] | None = None,
) -> int:
    """Describe each chunk and append it to out_path as soon as it is done,
    so an interrupted run keeps its work. progress is called with the number
    of chunks done so far. Returns the number of descriptions written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A run killed mid-write leaves a partial last line: end it, so the next
    # row starts on a line of its own (load_descriptions skips the partial one).
    if out_path.exists() and out_path.stat().st_size:
        with out_path.open("rb") as f:
            f.seek(-1, 2)
            if f.read() != b"\n":
                with out_path.open("a", encoding="utf-8") as out:
                    out.write("\n")
    written = 0
    with out_path.open("a", encoding="utf-8") as out:
        for done, chunk in enumerate(chunks, start=1):
            description = _describe(client, chunk)
            if description:
                row = {"key": description_key(chunk), "description": description}
                out.write(json.dumps(row) + "\n")
                out.flush()
                written += 1
            if progress is not None:
                progress(done)
    return written
