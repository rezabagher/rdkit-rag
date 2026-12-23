"""Build context from retrieved chunks and produce a cited answer via Ollama.

Pseudocode:

    ANSWER(question):
        search for the question
        build the context from the top results, each with the citation to
            copy, its file, symbol, Python names, the implementation a
            wrapper calls, lines and code, up to 12,000 characters
            the first result that does not fit is cut to the lines that
            fit (and its line range shrunk to match), IF at least 200
            characters are left or it is the top result; the rest are
            dropped
        show the context to the caller
        ask the model with the context, the question and a reminder to
            cite file and lines
            pass each piece of the answer to the caller as it arrives
        check every file:lines in the answer against the context chunks
        RETURN the answer, the sources, the context and the citation check
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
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

_CONTENT_LABEL = "Content:\n\n"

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
        f"{_CONTENT_LABEL}{chunk.content}\n"
    )


def _first_lines(result: SearchResult, n: int) -> SearchResult:
    """The result with its chunk cut to the first n lines, and its line range
    shrunk to match: the model (and the citation check) must not be told it
    saw lines that were cut off."""
    chunk = result.chunk
    lines = chunk.content.split("\n")[:n]
    cut = chunk.model_copy(
        update={"content": "\n".join(lines), "end_line": chunk.start_line + len(lines) - 1}
    )
    return replace(result, chunk=cut)


def _shortened(index: int, result: SearchResult, budget: int) -> SearchResult | None:
    """The result cut to as many whole lines as fit in budget characters, or
    None if not even the first line fits."""
    low, high = 0, result.chunk.content.count("\n") + 1
    while low < high:
        middle = (low + high + 1) // 2
        if len(_format_block(index, _first_lines(result, middle))) <= budget:
            low = middle
        else:
            high = middle - 1
    return _first_lines(result, low) if low > 0 else None


def select_context(
    results: list[SearchResult], max_chars: int = MAX_CONTEXT_CHARS
) -> tuple[str, list[SearchResult]]:
    """Build the context string and return it together with the results that
    actually made it into the context (so cited sources match what the model
    saw). Higher-ranked results win; the last one that doesn't fit is cut to
    the lines that fit if that is a useful amount, and everything after is
    dropped. A cut result is returned with its shortened line range.
    """
    separator = "\n"
    parts: list[str] = []
    included: list[SearchResult] = []
    used = 0
    for result in results:
        index = len(parts) + 1
        block = _format_block(index, result)
        sep_len = len(separator) if parts else 0
        remaining = max_chars - used - sep_len
        if len(block) > remaining:
            budget = remaining - len(_TRUNCATION_MARKER)
            if budget >= _MIN_TRUNCATED_BLOCK_CHARS or (not parts and budget > 0):
                shortened = _shortened(index, result, budget)
                if shortened is not None:
                    parts.append(_format_block(index, shortened) + _TRUNCATION_MARKER)
                    included.append(shortened)
                elif not parts:
                    # Always keep at least part of the top-ranked result,
                    # even if not one whole line of it fits.
                    # The result counts as shown (in SOURCES and for the
                    # citation check) only if the cut reaches its code.
                    first_line = _first_lines(result, 1)
                    block = _format_block(index, first_line)
                    parts.append(block[:budget] + _TRUNCATION_MARKER)
                    if budget > block.index(_CONTENT_LABEL) + len(_CONTENT_LABEL):
                        included.append(first_line)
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
    on_context: Callable[[str], None] | None = None,
    on_text: Callable[[str], None] | None = None,
) -> AnswerResult:
    """Retrieve, then answer with the model. on_context receives the context
    before the model is asked; with on_text the answer is streamed to it."""
    results = retriever.search(question, top_k=top_k, mode=mode)
    context, included = select_context(results, max_context_chars)
    if on_context is not None:
        on_context(context)
    answer = ollama_client.ask(question + CITATION_REMINDER, context, on_text=on_text)
    return AnswerResult(
        answer=answer,
        sources=format_sources(included),
        context=context,
        citations=check_citations(answer, [r.chunk for r in included]),
    )
