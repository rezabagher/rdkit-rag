import pytest

from rdkit_rag.answering import CITATION_REMINDER, _format_block, answer_question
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
        ("1 of 2 citations point to code the model was not shown:", True),
        ("- Code/GraphMol/Kekulize.cpp:1-2 (file not in context)", True),
    ]


def test_answer_checks_citations_against_the_included_chunks_only():
    results = [SearchResult(chunk=c, score=1.0) for c in CONTEXT]

    class Search:
        def search(self, query, top_k, mode):
            return results

    class Model:
        def ask(self, question, context):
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
        def ask(self, question, context):
            sent.update(question=question, context=context)
            return ""

    answer_question("How are rings found?", Search(), Model())

    assert "Cite as:\n[Code/GraphMol/FindRings.cpp:790-798]\n" in sent["context"]
    assert sent["question"] == "How are rings found?" + CITATION_REMINDER
