"""Check the citations in an answer against the context the model was given.

The prompt asks the model to cite claims as [file_path:start_line-end_line].
A small local model sometimes cites a file it was not shown, or lines outside
the chunk it saw. Every `file:lines` reference in the answer is compared with
the chunks in the context, so the user can see which citations are backed by
code the model actually read.

Pseudocode:

    CHECK(answer, context chunks):
        FOR EACH distinct file:lines in the answer that names a source file:
            find the context chunks from that file, ignoring case and
                ./ or ../ in front: the same path, ELSE a file path that
                ends with the cited one, ELSE one the citation ends with
                (so Code/... or a GitHub URL still matches)
            IF no context chunk is from that file:      file not in context
            ELSE IF the path matches several files:     ambiguous
            ELSE IF the lines overlap a chunk it saw:   supported
            ELSE:                                       lines not in context
        RETURN the citations with their status, in order
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .models import Chunk
from .scanner import SUPPORTED_EXTENSIONS

# path/with.ext:12 or path/with.ext:12-40, inside [..] or `..` or bare, also
# as "file.cpp: 12-40", "file.cpp:L12-L40" and "file.cpp#L12". A host or
# a leading ../ before the path is skipped (github.com/.../Code/x.cpp#L3).
# Spaces around the dash ("12 - 40") only count inside [..] or `..`, where
# the range must end at the bracket: in prose, "x.cpp:150 - 3 passes" is
# line 150 followed by text, and a line break followed by a numbered list
# item is never a range.
_CITATION_RE = re.compile(
    r"((?:[\w.+-]+/)*[\w+-][\w.+-]*(\.[A-Za-z]\w*))"
    r"(?::[ \t]?|#)L?(\d+)"
    r"(?:[-–—]L?(\d+)|[ \t]+[-–—][ \t]*L?(\d+)(?=[ \t]*[\]`])|[-–—][ \t]+L?(\d+)(?=[ \t]*[\]`]))?"
)


class CitationStatus(str, Enum):
    SUPPORTED = "supported"  # the lines overlap a chunk in the context
    LINES_NOT_IN_CONTEXT = "lines not in context"  # right file, other lines
    FILE_NOT_IN_CONTEXT = "file not in context"
    # A shortened path (MolOps.cpp) that fits several files in the context.
    AMBIGUOUS = "matches several files in context"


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


def _looks_like_source(path: str, extension: str) -> bool:
    """A file path rather than a host name with a port (rdkit.org:443): it
    has a directory, or the extension of a file type that is indexed."""
    return "/" in path or extension.lower() in SUPPORTED_EXTENSIONS


def _normalize(cited: str) -> str:
    while cited.startswith(("./", "../")):
        cited = cited.split("/", 1)[1]
    return cited.lstrip("/").lower()


def _matching_chunks(cited: str, chunks: list[Chunk]) -> list[Chunk]:
    """Chunks of the cited file: an exact path, or else every file whose
    path ends with it (the model dropped leading directories: FindRings.cpp
    for Code/GraphMol/FindRings.cpp), or else every file whose path the
    citation ends with (the model added a prefix such as a repository URL:
    github.com/rdkit/rdkit/blob/master/Code/GraphMol/MolOps.cpp). Case is
    ignored: models sometimes write paths in capitals."""
    cited = _normalize(cited)
    exact = [c for c in chunks if c.file_path.lower() == cited]
    if exact:
        return exact
    shorter = [c for c in chunks if c.file_path.lower().endswith("/" + cited)]
    if shorter:
        return shorter
    return [c for c in chunks if cited.endswith("/" + c.file_path.lower())]


def check_citations(answer: str, context_chunks: list[Chunk]) -> list[Citation]:
    """Each distinct file:lines reference in the answer, in order, with
    whether the context backs it."""
    citations: list[Citation] = []
    seen: set[tuple[str, int, int]] = set()
    for match in _CITATION_RE.finditer(answer):
        path, extension = match.group(1), match.group(2)
        if not _looks_like_source(path, extension):
            continue
        start = int(match.group(3))
        end = int(match.group(4) or match.group(5) or match.group(6) or start)
        if end < start:
            start, end = end, start
        if (_normalize(path), start, end) in seen:
            continue
        seen.add((_normalize(path), start, end))

        same_file = _matching_chunks(path, context_chunks)
        if not same_file:
            status = CitationStatus.FILE_NOT_IN_CONTEXT
        elif len({c.file_path for c in same_file}) > 1:
            status = CitationStatus.AMBIGUOUS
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
    if len(citations) == 1:
        summary = "The citation does not clearly point to code the model was shown:"
    else:
        summary = (
            f"{len(unsupported)} of {len(citations)} citations do not clearly point to "
            "code the model was shown:"
        )
    lines = [(summary, True)]
    lines += [(f"- {c} ({c.status.value})", True) for c in unsupported]
    return lines
