"""Check the citations in an answer against the context the model was given.

The prompt asks the model to cite claims as [file_path:start_line-end_line].
A small local model sometimes cites a file it was not shown, or lines outside
the chunk it saw. Every `file:lines` reference in the answer is compared with
the chunks in the context, so the user can see which citations are backed by
code the model actually read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .models import Chunk

# path/with.ext:12 or path/with.ext:12-40, inside [..] or `..` or bare. The
# path must have an extension, so "localhost:11434" doesn't count.
_CITATION_RE = re.compile(r"((?:[\w.+-]+/)*[\w+-][\w.+-]*\.[A-Za-z]\w*):(\d+)(?:\s*[-–]\s*(\d+))?")


class CitationStatus(str, Enum):
    SUPPORTED = "supported"  # the lines overlap a chunk in the context
    LINES_NOT_IN_CONTEXT = "lines not in context"  # right file, other lines
    FILE_NOT_IN_CONTEXT = "file not in context"


@dataclass(frozen=True)
class Citation:
    file_path: str
    start_line: int
    end_line: int
    status: CitationStatus

    def __str__(self) -> str:
        lines = (
            str(self.start_line)
            if self.start_line == self.end_line
            else f"{self.start_line}-{self.end_line}"
        )
        return f"{self.file_path}:{lines}"


def _same_file(cited: str, path: str) -> bool:
    """The cited path is the chunk's path, or its end (the model dropped
    leading directories: FindRings.cpp for Code/GraphMol/FindRings.cpp).
    Case is ignored: models sometimes write paths in capitals."""
    cited = cited.lstrip("./").lower()
    path = path.lower()
    return path == cited or path.endswith("/" + cited)


def check_citations(answer: str, context_chunks: list[Chunk]) -> list[Citation]:
    """Each distinct file:lines reference in the answer, in order, with
    whether the context backs it."""
    citations: list[Citation] = []
    seen: set[tuple[str, int, int]] = set()
    for match in _CITATION_RE.finditer(answer):
        path = match.group(1)
        start = int(match.group(2))
        end = int(match.group(3) or start)
        if end < start:
            start, end = end, start
        if (path, start, end) in seen:
            continue
        seen.add((path, start, end))

        same_file = [c for c in context_chunks if _same_file(path, c.file_path)]
        if not same_file:
            status = CitationStatus.FILE_NOT_IN_CONTEXT
        elif any(c.start_line <= end and start <= c.end_line for c in same_file):
            status = CitationStatus.SUPPORTED
        else:
            status = CitationStatus.LINES_NOT_IN_CONTEXT
        citations.append(Citation(path, start, end, status))
    return citations


def describe_citations(citations: list[Citation]) -> list[tuple[str, bool]]:
    """Lines summarizing the citation check, each with whether it reports a
    problem."""
    if not citations:
        return [("The answer cites no file:line locations.", True)]
    unsupported = [c for c in citations if c.status is not CitationStatus.SUPPORTED]
    if not unsupported:
        if len(citations) == 1:
            return [("The citation points to code the model was shown.", False)]
        return [(f"All {len(citations)} citations point to code the model was shown.", False)]
    lines = [
        (
            f"{len(unsupported)} of {len(citations)} citations point to code the "
            "model was not shown:",
            True,
        )
    ]
    lines += [(f"- {c} ({c.status.value})", True) for c in unsupported]
    return lines
