"""Tests for checking the citations in an answer.

Pseudocode:

    FOR EACH way a model writes a citation (in brackets or not, one line
    or a range, spaces in the range, ./ or Code/ or a URL in front):
        CHECK it is found and gets the right status
    CHECK a repeated citation counts once, a path matching several files
        is ambiguous, and a cut source only counts the lines it showed
    CHECK answering checks citations only against the chunks in the context,
        and shows the model how to cite each source
"""

import pytest

from rdkit_rag.answering import CITATION_REMINDER, _format_block, answer_question, select_context
from rdkit_rag.citations import CitationStatus, check_citations, describe_citations
from rdkit_rag.models import Chunk
from rdkit_rag.retriever import SearchResult

SUPPORTED = CitationStatus.SUPPORTED
OTHER_LINES = CitationStatus.LINES_NOT_IN_CONTEXT
OTHER_FILE = CitationStatus.FILE_NOT_IN_CONTEXT


def _chunk(path: str, start: int, end: int) -> Chunk:
    return Chunk(
        id=f"{path}:{start}",
        file_path=path,
        language="C++",
        symbol_name=None,
        start_line=start,
        end_line=end,
        content="x",
    )


CONTEXT = [
    _chunk("Code/GraphMol/FindRings.cpp", 790, 798),
    _chunk("Code/GraphMol/Wrap/MolOps.cpp", 321, 326),
]


def _statuses(answer: str) -> list[tuple[str, CitationStatus]]:
    return [(str(c), c.status) for c in check_citations(answer, CONTEXT)]


def test_citations_are_checked_against_the_context():
    answer = (
        "The wrapper [Code/GraphMol/Wrap/MolOps.cpp:321-326] calls findSSSR "
        "[Code/GraphMol/FindRings.cpp:795-830], which uses BFS "
        "[Code/GraphMol/FindRings.cpp:100-120] like [Code/GraphMol/Kekulize.cpp:10-20]."
    )
    assert _statuses(answer) == [
        ("Code/GraphMol/Wrap/MolOps.cpp:321-326", SUPPORTED),
        ("Code/GraphMol/FindRings.cpp:795-830", SUPPORTED),  # overlaps the chunk
        ("Code/GraphMol/FindRings.cpp:100-120", OTHER_LINES),
        ("Code/GraphMol/Kekulize.cpp:10-20", OTHER_FILE),
    ]


@pytest.mark.parametrize(
    "answer, expected",
    [
        # Backticks, a single line, an en dash, several in one bracket.
        ("see `Code/GraphMol/FindRings.cpp:792`", [("Code/GraphMol/FindRings.cpp:792", SUPPORTED)]),
        ("in FindRings.cpp:790–798", [("FindRings.cpp:790-798", SUPPORTED)]),  # shortened path
        (
            "[CODE/GRAPHMOL/FINDRINGS.CPP:790-798]",
            [("CODE/GRAPHMOL/FINDRINGS.CPP:790-798", SUPPORTED)],
        ),
        (
            "[Code/GraphMol/FindRings.cpp:790-798, Code/GraphMol/Wrap/MolOps.cpp:1-5]",
            [
                ("Code/GraphMol/FindRings.cpp:790-798", SUPPORTED),
                ("Code/GraphMol/Wrap/MolOps.cpp:1-5", OTHER_LINES),
            ],
        ),
        (
            "reversed [Code/GraphMol/FindRings.cpp:798-790]",
            [("Code/GraphMol/FindRings.cpp:790-798", SUPPORTED)],
        ),
        # Not citations: no extension, or no line number.
        ("Ollama runs at localhost:11434, see FindRings.cpp", []),
        # "Rings.cpp" is not the end of a path component of FindRings.cpp.
        ("[Rings.cpp:790-798]", [("Rings.cpp:790-798", OTHER_FILE)]),
    ],
)
def test_citation_formats(answer, expected):
    assert _statuses(answer) == expected


def test_repeated_citations_are_reported_once():
    answer = "[Code/GraphMol/FindRings.cpp:790-798] and again [Code/GraphMol/FindRings.cpp:790-798]"
    assert len(check_citations(answer, CONTEXT)) == 1


def test_description_of_the_check():
    good = check_citations("[Code/GraphMol/FindRings.cpp:790-798]", CONTEXT)
    bad = check_citations(
        "[Code/GraphMol/FindRings.cpp:790-798] [Code/GraphMol/Kekulize.cpp:1-2]", CONTEXT
    )

    assert describe_citations([]) == [("The answer cites no file:line locations.", True)]
    assert describe_citations(good) == [("The citation points to code the model was shown.", False)]
    assert describe_citations(bad) == [
        ("1 of 2 citations do not clearly point to code the model was shown:", True),
        ("- Code/GraphMol/Kekulize.cpp:1-2 (file not in context)", True),
    ]


def test_answer_checks_citations_against_the_included_chunks_only():
    results = [SearchResult(chunk=c, score=1.0) for c in CONTEXT]

    class Search:
        def search(self, query, top_k, mode):
            return results

    class Model:
        def ask(self, question, context, on_text=None):
            return "[Code/GraphMol/FindRings.cpp:790-798] [Code/GraphMol/Wrap/MolOps.cpp:321-326]"

    # Room for the first chunk only: the second citation is not backed.
    first_block = len(_format_block(1, results[0]))
    result = answer_question("q", Search(), Model(), max_context_chars=first_block + 50)

    assert [c.status for c in result.citations] == [SUPPORTED, OTHER_FILE]


def test_the_model_is_shown_how_to_cite_each_source():
    result = SearchResult(chunk=CONTEXT[0], score=1.0)
    sent = {}

    class Search:
        def search(self, query, top_k, mode):
            return [result]

    class Model:
        def ask(self, question, context, on_text=None):
            sent.update(question=question, context=context)
            return ""

    answer_question("How are rings found?", Search(), Model())

    assert "Cite as:\n[Code/GraphMol/FindRings.cpp:790-798]\n" in sent["context"]
    assert sent["question"] == "How are rings found?" + CITATION_REMINDER


@pytest.mark.parametrize(
    "answer, expected",
    [
        # Other ways models write line numbers.
        (
            "[Code/GraphMol/FindRings.cpp:L790-L798]",
            [("Code/GraphMol/FindRings.cpp:790-798", SUPPORTED)],
        ),
        (
            "Code/GraphMol/FindRings.cpp: 790-798",
            [("Code/GraphMol/FindRings.cpp:790-798", SUPPORTED)],
        ),
        ("Code/GraphMol/FindRings.cpp#L792", [("Code/GraphMol/FindRings.cpp:792", SUPPORTED)]),
        (
            "Code/GraphMol/FindRings.cpp:790—798",
            [("Code/GraphMol/FindRings.cpp:790-798", SUPPORTED)],
        ),
        # A numbered list item on the next line is not the end of a range.
        ("see FindRings.cpp:792\n- 3 rings are found", [("FindRings.cpp:792", SUPPORTED)]),
        # Host names with ports are not citations.
        ("Ollama listens on ollama.example.com:11434 or rdkit.org:443", []),
        # A leading dot directory is kept; a leading ./ is not.
        ("[.github/bug.md:1-5]", [(".github/bug.md:1-5", SUPPORTED)]),
        ("[./.github/bug.md:1-5]", [("./.github/bug.md:1-5", SUPPORTED)]),
    ],
)
def test_more_citation_formats(answer, expected):
    context = [*CONTEXT, _chunk(".github/bug.md", 1, 10)]
    assert [(str(c), c.status) for c in check_citations(answer, context)] == expected


def test_a_shortened_path_matching_several_files_is_ambiguous():
    context = [
        _chunk("Code/GraphMol/MolOps.cpp", 321, 326),
        _chunk("Code/GraphMol/Wrap/MolOps.cpp", 321, 326),
    ]
    (short,) = check_citations("[MolOps.cpp:321-326]", context)
    (full,) = check_citations("[Code/GraphMol/MolOps.cpp:321-326]", context)

    assert short.status is CitationStatus.AMBIGUOUS
    assert full.status is SUPPORTED


def test_a_single_unsupported_citation_is_described_in_the_singular():
    (citation,) = check_citations("[Code/GraphMol/Kekulize.cpp:1-2]", CONTEXT)
    assert describe_citations([citation])[0] == (
        "The citation does not clearly point to code the model was shown:",
        True,
    )


def test_a_truncated_source_only_counts_the_lines_the_model_saw():
    chunk = Chunk(
        id="long",
        file_path="Code/GraphMol/MolOps.cpp",
        language="C++",
        symbol_name="sanitizeMol",
        start_line=100,
        end_line=399,
        content="\n".join(f"line {n}" for n in range(100, 400)),
    )
    first = SearchResult(chunk=CONTEXT[0], score=1.0)
    long = SearchResult(chunk=chunk, score=0.9)
    limit = len(_format_block(1, first)) + 1 + 600

    context, included = select_context([first, long], max_chars=limit)

    assert len(context) <= limit
    shown = included[1].chunk
    assert shown.start_line == 100 and 100 < shown.end_line < 399
    last_line = f"line {shown.end_line}"
    assert context.endswith(f"{last_line}\n\n...[truncated]")
    assert f"Cite as:\n[Code/GraphMol/MolOps.cpp:100-{shown.end_line}]" in context
    assert f"line {shown.end_line + 1}" not in context
    # Lines after the cut are not backed by the context.
    seen = [r.chunk for r in included]
    (later,) = check_citations(f"[Code/GraphMol/MolOps.cpp:{shown.end_line + 5}-399]", seen)
    assert later.status is OTHER_LINES
    (earlier,) = check_citations("[Code/GraphMol/MolOps.cpp:100-105]", seen)
    assert earlier.status is SUPPORTED


@pytest.mark.parametrize(
    "answer, expected",
    [
        # A repository URL or a relative path before the indexed path.
        (
            "github.com/rdkit/rdkit/blob/master/Code/GraphMol/FindRings.cpp#L792",
            [("github.com/rdkit/rdkit/blob/master/Code/GraphMol/FindRings.cpp:792", SUPPORTED)],
        ),
        (
            "[../Code/GraphMol/FindRings.cpp:790-798]",
            [("../Code/GraphMol/FindRings.cpp:790-798", SUPPORTED)],
        ),
        # Spaced dashes make a range inside brackets or backticks only.
        ("[FindRings.cpp:790 - 798]", [("FindRings.cpp:790-798", SUPPORTED)]),
        ("`FindRings.cpp:790 – 798`", [("FindRings.cpp:790-798", SUPPORTED)]),
        ("see FindRings.cpp:150 - 3 passes are made", [("FindRings.cpp:150", OTHER_LINES)]),
    ],
)
def test_prefixed_paths_and_spaced_ranges(answer, expected):
    assert _statuses(answer) == expected


def test_the_same_citation_written_two_ways_is_reported_once():
    answer = "[Code/GraphMol/Kekulize.cpp:1-2] and [./code/graphmol/kekulize.cpp:1-2]"
    assert len(check_citations(answer, CONTEXT)) == 1
