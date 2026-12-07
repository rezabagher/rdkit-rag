"""Build context from retrieved chunks and produce a cited answer via Ollama."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .citations import Citation, check_citations
from .models import Chunk
from .ollama_client import OllamaClient
from .retriever import SearchResult

# Rough cap on how much context text we send to the model. Lower-ranked
# chunks are truncated first if the total would exceed this.
MAX_CONTEXT_CHARS = 12_000

# A truncated block shorter than this isn't worth sending.
_MIN_TRUNCATED_BLOCK_CHARS = 200

_TRUNCATION_MARKER = "\n...[truncated]"

# Small local models rarely cite unless each source shows the exact citation
# to copy and the request repeats the instruction after the question. With
# qwen3:1.7b on 10 benchmark questions: no answer cited a file:line before,
# 7 of 10 with both, 1 of 10 with the reminder alone.
CITATION_REMINDER = (
    "\n\nCite the code you use after each claim, in the form "
    '[file_path:start_line-end_line] shown as "Cite as" in the context.'
)


def citation_for(chunk: Chunk) -> str:
    return f"[{chunk.file_path}:{chunk.start_line}-{chunk.end_line}]"


class Searcher(Protocol):
    """A Retriever, or a client of a running search server."""

    def search(self, query: str, top_k: int, mode: str) -> list[SearchResult]: ...


@dataclass
class AnswerResult:
    answer: str
    sources: list[str]
    context: str
    # Each file:lines reference in the answer, checked against the context.
    citations: list[Citation]


def describe_pair(result: SearchResult) -> list[str]:
    """Lines linking a result to its Python or C++ counterpart: the Python
    names bound to it and, for wrapper code, the implementation it calls."""
    lines = []
    if result.python_names:
        lines.append(f"Python:\n{', '.join(result.python_names)}")
    if result.calls is not None:
        target = result.calls
        lines.append(
            f"Calls:\n{target.symbol_name or '(none)'} "
            f"({target.file_path}:{target.start_line}-{target.end_line})"
        )
    return lines


def _format_block(index: int, result: SearchResult) -> str:
    chunk = result.chunk
    pair = "".join(f"{line}\n\n" for line in describe_pair(result))
    return (
        f"[SOURCE {index}]\n"
        f"Cite as:\n{citation_for(chunk)}\n\n"
        f"File:\n{chunk.file_path}\n\n"
        f"Symbol:\n{chunk.symbol_name or '(none)'}\n\n"
        f"{pair}"
        f"Lines:\n{chunk.start_line}-{chunk.end_line}\n\n"
        f"Content:\n\n{chunk.content}\n"
    )


def select_context(
    results: list[SearchResult], max_chars: int = MAX_CONTEXT_CHARS
) -> tuple[str, list[SearchResult]]:
    """Build the context string and return it together with the results that
    actually made it into the context (so cited sources match what the model
    saw). Higher-ranked results win; the last one that doesn't fit is
    truncated if a useful amount of it fits, and everything after is dropped.
    """
    separator = "\n"
    parts: list[str] = []
    included: list[SearchResult] = []
    used = 0
    for result in results:
        block = _format_block(len(parts) + 1, result)
        sep_len = len(separator) if parts else 0
        remaining = max_chars - used - sep_len
        if len(block) > remaining:
            budget = remaining - len(_TRUNCATION_MARKER)
            if budget >= _MIN_TRUNCATED_BLOCK_CHARS or (not parts and budget > 0):
                # Always keep at least part of the top-ranked result.
                parts.append(block[:budget] + _TRUNCATION_MARKER)
                included.append(result)
            break
        parts.append(block)
        included.append(result)
        used += sep_len + len(block)
    return separator.join(parts), included


def build_context(results: list[SearchResult], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    return select_context(results, max_chars)[0]


def format_sources(results: list[SearchResult]) -> list[str]:
    return [f"{r.chunk.file_path}:{r.chunk.start_line}-{r.chunk.end_line}" for r in results]


def answer_question(
    question: str,
    retriever: Searcher,
    ollama_client: OllamaClient,
    top_k: int = 6,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    mode: str = "hybrid",
) -> AnswerResult:
    results = retriever.search(question, top_k=top_k, mode=mode)
    context, included = select_context(results, max_context_chars)
    answer = ollama_client.ask(question + CITATION_REMINDER, context)
    return AnswerResult(
        answer=answer,
        sources=format_sources(included),
        context=context,
        citations=check_citations(answer, [r.chunk for r in included]),
    )
