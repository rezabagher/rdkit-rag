"""Tests for definition links and Python to C++ bindings.

Pseudocode:

    CHECK which names look like code, and the short form of qualified names
    CHECK definitions skip docs and headers and prefer non-test code
    CHECK links come only from the top describing chunks, ignore plain
        words, and are ranked by mentions
    CHECK hybrid search adds the definition a doc mentions
    BINDINGS:
        CHECK the bound C++ function is read from each Python binding
        CHECK a Python name follows the wrapper to the implementation
            (Boost.Python and nanobind), with the right precedence over
            same-named C++ or Python code and names differing in case
        CHECK wrappers prefer a call with the same name and skip error
            constructors, logging and type-named definitions
        CHECK names bound to different code are dropped, while overloads
            that call the same function are kept
    CHECK search results carry their Python names and wrapped code
"""

from pathlib import Path

import numpy as np
import pytest

from rdkit_rag.config import Config
from rdkit_rag.linking import (
    LINK_SOURCES,
    DefinitionIndex,
    bindings,
    is_wrapper,
    looks_like_code_name,
    short_name,
)
from rdkit_rag.models import Chunk
from rdkit_rag.retriever import Retriever
from rdkit_rag.store import save_chunks, save_embeddings


def _chunk(path: str, symbol: str | None, content: str, language: str = "C++") -> Chunk:
    return Chunk(
        id=f"{path}-{symbol}",
        file_path=path,
        language=language,
        symbol_name=symbol,
        start_line=1,
        end_line=5,
        content=content,
    )


def _doc(path: str, content: str) -> Chunk:
    return _chunk(path, "Section", content, language="Markdown")


@pytest.mark.parametrize(
    "token, expected",
    [
        ("sanitizeMol", True),
        ("MolToSmiles", True),
        ("GetSSSR", True),
        ("find_rings", True),
        ("Molecule", False),
        ("RDKit", False),
        ("ring", False),
        ("__init__", False),
    ],
)
def test_looks_like_code_name(token, expected):
    assert looks_like_code_name(token) is expected


def test_short_name():
    assert short_name("MolOps::sanitizeMol") == "sanitizeMol"
    assert short_name("SaltRemover.StripMol") == "StripMol"
    assert short_name("findSSSR") == "findSSSR"


def test_definitions_skip_docs_and_headers_and_prefer_non_test_code():
    chunks = [
        _chunk("Code/MolOps.h", "sanitizeMol", "void sanitizeMol(RWMol &mol);"),
        _chunk("Code/test/testMolOps.cpp", "sanitizeMol", "void sanitizeMol() {}"),
        _chunk("Code/MolOps.cpp", "MolOps::sanitizeMol", "void sanitizeMol(RWMol &mol) {}"),
        _doc("Docs/book.md", "Call SanitizeMol to clean up."),
    ]
    index = DefinitionIndex(chunks)

    (link,) = index.links([3])

    assert link.definition == 2  # the .cpp definition, not the header or test
    assert link.name == "SanitizeMol"  # spelled as in the doc
    assert link.source == 3


def test_links_only_follow_the_top_describing_chunks():
    defs = [_chunk(f"Code/f{n}.cpp", f"ringStep{n}", "{}") for n in range(LINK_SOURCES + 1)]
    docs = [_doc(f"Docs/d{n}.md", f"see ringStep{n}") for n in range(LINK_SOURCES + 1)]
    code_hit = _chunk("Code/other.cpp", "other", "calls ringStep3")  # not describing
    chunks = defs + docs + [code_hit]
    index = DefinitionIndex(chunks)
    n_defs = len(defs)
    ranking = [len(chunks) - 1] + [n_defs + n for n in range(LINK_SOURCES + 1)]

    linked = {link.definition for link in index.links(ranking)}

    # The first LINK_SOURCES docs are used, the last one isn't; the code hit
    # is ignored even though it ranks first.
    assert linked == set(range(LINK_SOURCES))


def test_links_ignore_plain_words_and_rank_by_mentions():
    chunks = [
        _chunk("Code/a.cpp", "Molecule", "class Molecule {}"),
        _chunk("Code/b.cpp", "findSSSR", "{}"),
        _chunk("Code/c.cpp", "fastFindRings", "{}"),
        _doc("Docs/a.md", "A Molecule uses fastFindRings or findSSSR."),
        _doc("Docs/b.md", "The SSSR comes from findSSSR."),
    ]
    links = DefinitionIndex(chunks).links([3, 4])

    assert [link.definition for link in links] == [1, 2]  # findSSSR: 2 mentions


def test_hybrid_search_adds_the_definition_a_doc_mentions(tmp_path: Path):
    config = Config(data_dir=tmp_path)
    chunks = [
        _doc("Docs/rings.md", "Rings are perceived with the findSSSR algorithm."),
        _chunk("Code/FindRings.cpp", "findSSSR", "int findSSSR(const ROMol &m) { bfs(); }"),
        _chunk("Code/Other.cpp", "unrelated", "void unrelated() {}"),
    ]
    save_chunks(chunks, config.chunks_path)
    # The doc is the closest by meaning; the definition is the farthest.
    save_embeddings(
        np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype="float32"),
        config.embeddings_path,
    )

    class Query:
        def embed_query(self, text):
            return np.array([1.0, 0.0], dtype="float32")

    retriever = Retriever(config, embedding_service=Query())
    results = retriever.search("how are rings perceived", top_k=3, mode="hybrid")

    by_symbol = {r.chunk.symbol_name: r for r in results}
    assert by_symbol["findSSSR"].linked_from == "findSSSR in Docs/rings.md"
    assert by_symbol["Section"].linked_from is None
    # The definition is farthest by meaning, but the link lifts it above
    # the unrelated chunk.
    order = [r.chunk.symbol_name for r in results]
    assert order.index("findSSSR") < order.index("unrelated")

    # Vector and keyword modes are unchanged: no links.
    for mode in ("vector", "keyword"):
        assert all(r.linked_from is None for r in retriever.search("rings", 3, mode))


# --- Python names, resolved through Boost.Python bindings -----------------


def test_bindings_parse_the_bound_function():
    wrapper = """
    python::def("GetSSSR", getSSSR,
                (python::arg("mol"), python::arg("includeDativeBonds") = false),
                docString.c_str());
    python::def("MolToSmiles",
                (std::string(*)(const ROMol &, const SmilesWriteParams &))RDKit::MolToSmiles,
                (python::arg("mol"), python::arg("params")));
    .def("GetNumAtoms", &ROMol::getNumAtoms, "number of atoms")
    .def("Lambda", [](const ROMol &m) { return m.getNumAtoms(); })
    python::def("Bare", bareFunction);
    """
    assert bindings(wrapper) == [
        ("GetSSSR", "getSSSR"),
        ("MolToSmiles", "RDKit::MolToSmiles"),
        ("GetNumAtoms", "ROMol::getNumAtoms"),
        ("Bare", "bareFunction"),
    ]


def _wrap(path: str, symbol: str | None, content: str) -> Chunk:
    return _chunk(f"Code/GraphMol/Wrap/{path}", symbol, content)


SSSR_WRAPPER = [
    _wrap(
        "MolOps.cpp",
        "getSSSR",
        """VECT_INT_VECT getSSSR(ROMol &mol) {
  VECT_INT_VECT rings;
  python::list unused(3);
  MolOps::findSSSR(mol, rings);
  return rings;
}""",
    ),
    _wrap("MolOps.cpp", "wrap_molops", 'python::def("GetSSSR", getSSSR, "docs");'),
]


def test_python_name_follows_the_wrapper_to_the_implementation():
    find_sssr = _chunk("Code/GraphMol/FindRings.cpp", "MolOps::findSSSR", "int findSSSR() {}")
    doc = _doc("Docs/book.md", "Use GetSSSR to get the rings.")
    chunks = [find_sssr, doc, *SSSR_WRAPPER]
    index = DefinitionIndex(chunks)

    assert index.definition("GetSSSR") == 0
    (link,) = index.links([1])
    assert (link.definition, link.name) == (0, "GetSSSR")


def test_nanobind_wrappers_are_wrappers_too():
    """RDKit added nanobind bindings in nbWrap/ next to the Boost.Python
    ones; their helpers are not implementations."""
    assert is_wrapper("Code/GraphMol/nbWrap/MolOps.cpp")
    assert is_wrapper("Code/GraphMol/Wrap/MolOps.cpp")
    assert not is_wrapper("Code/GraphMol/MolOps.cpp")
    assert not is_wrapper("Code/GraphMol/WrapperUtils.cpp")
    chunks = [
        _chunk("Code/GraphMol/FindRings.cpp", "MolOps::findSSSR", "int findSSSR() {}"),
        _chunk(
            "Code/GraphMol/nbWrap/MolOps.cpp",
            "getSSSR",
            "nb::list getSSSR(ROMol &mol) {\n  MolOps::findSSSR(mol, rings);\n}",
        ),
        _chunk(
            "Code/GraphMol/nbWrap/MolOps.cpp",
            "wrap_molops",
            'm.def("GetSSSR", getSSSR, "mol"_a, "docs");',
        ),
    ]
    assert DefinitionIndex(chunks).definition("GetSSSR") == 0


def test_a_binding_beats_cpp_code_whose_name_differs_only_in_case():
    chunks = [
        _chunk(
            "Code/GraphMol/Substruct/SubstructMatch.cpp",
            "SubstructMatch",
            "std::vector<MatchVectType> SubstructMatch() {}",
        ),
        _chunk(
            "Code/GraphMol/RascalMCES/RascalMCES.cpp",
            "hasSubstructMatch",
            "bool hasSubstructMatch(mol, query) { return !SubstructMatch(mol, query).empty(); }",
        ),
        _chunk("Code/GraphMol/MolOps.cpp", "MolOps::sanitizeMol", "void sanitizeMol() {}"),
        _wrap(
            "substructmethods.h",
            "HasSubstructMatch",
            "bool HasSubstructMatch(mol, query) { return SubstructMatch(mol, query).size(); }",
        ),
        _wrap("Mol.cpp", "wrap_mol", '.def("HasSubstructMatch", HasSubstructMatch, "docs")'),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("HasSubstructMatch") == 0  # the binding, not RascalMCES
    assert index.definition("hasSubstructMatch") == 1  # spelled exactly
    assert index.definition("SanitizeMol") == 2  # no binding: case is ignored


def test_bindings_match_the_exact_python_spelling():
    chunks = [
        _chunk("Code/GraphMol/FindRings.cpp", "findSSSR", "int findSSSR() {}"),
        *SSSR_WRAPPER,
    ]
    index = DefinitionIndex(chunks)

    # "getSSSR" is the wrapper helper's own name, not the Python name.
    assert index.definition("getSSSR") == 1
    assert index.definition("GETSSSR") == 1


def test_same_named_cpp_code_beats_the_binding_and_binding_beats_python():
    chunks = [
        _chunk(
            "Code/GraphMol/SmilesParse/SmilesParse.cpp",
            "MolFromSmarts",
            "RWMol *MolFromSmarts() {}",
        ),
        _chunk(
            "Code/GraphMol/SmilesParse/SmilesParse.cpp", "SmartsToMol", "RWMol *SmartsToMol() {}"
        ),
        _chunk(
            "Code/GraphMol/Matrices.cpp", "MolOps::getDistanceMat", "double *getDistanceMat() {}"
        ),
        _chunk(
            "rdkit/Chem/Fingerprints/ClusterMols.py",
            "GetDistanceMatrix",
            "def GetDistanceMatrix(): ...",
            language="Python",
        ),
        _wrap(
            "rdmolfiles.cpp",
            "MolFromSmartsHelper",
            "ROMol *MolFromSmartsHelper(s) { return SmartsToMol(s); }",
        ),
        _wrap(
            "MolOps.cpp",
            "getDistanceMatrix",
            "PyObject *getDistanceMatrix(ROMol &m) { return MolOps::getDistanceMat(m); }",
        ),
        _wrap(
            "module.cpp",
            "wrap",
            'python::def("MolFromSmarts", MolFromSmartsHelper);\n'
            'python::def("GetDistanceMatrix", getDistanceMatrix);',
        ),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("MolFromSmarts") == 0  # C++ of the same name
    assert index.definition("GetDistanceMatrix") == 2  # not the Python function


def test_wrapper_prefers_the_call_with_the_same_name():
    chunks = [
        _chunk(
            "Code/GraphMol/DistGeomHelpers/Embedder.h",
            "EmbedMolecule",
            "inline int EmbedMolecule() {}",
        ),
        _chunk(
            "Code/GraphMol/DistGeomHelpers/Embedder.cpp", "EmbedParameters", "EmbedParameters() {}"
        ),
        _wrap(
            "rdDistGeom.cpp",
            "EmbedMolecule",
            """int EmbedMolecule(ROMol &mol) {
  double t = DGeomHelpers::EmbedParameters().basinThresh;
  DGeomHelpers::EmbedParameters params(t);
  return DGeomHelpers::EmbedMolecule(mol, params);
}""",
        ),
        _wrap("rdDistGeom.cpp", "wrap", 'python::def("EmbedMolecule", RDKit::EmbedMolecule);'),
    ]
    # The header's inline definition, not the parameters constructor or
    # the local variable "params".
    assert DefinitionIndex(chunks).definition("EmbedMolecule") == 0


def test_method_bindings_stay_in_their_class_and_ambiguous_names_are_dropped():
    chunks = [
        _chunk(
            "Code/GraphMol/CIPLabeler/CIPMol.cpp",
            "CIPMol::getNumAtoms",
            "unsigned getNumAtoms() {}",
        ),
        _chunk(
            "Code/GraphMol/ROMol.cpp", "ROMol::getNumHeavyAtoms", "unsigned getNumHeavyAtoms() {}"
        ),
        _chunk("Code/GraphMol/Conformer.cpp", "Conformer::clear", "void clear() {}"),
        _chunk("Code/GraphMol/Trajectory.cpp", "Trajectory::clear", "void clear() {}"),
        _wrap(
            "Mol.cpp",
            "wrap",
            '.def("NumAtoms", &ROMol::getNumAtoms)\n'
            '.def("GetNumHeavyAtoms", &ROMol::getNumHeavyAtoms)\n'
            '.def("ClearAll", &Conformer::clear)\n.def("ClearAll", &Trajectory::clear)',
        ),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("NumAtoms") is None  # not CIPMol's method
    assert index.definition("GetNumHeavyAtoms") == 1
    assert index.definition("ClearAll") is None  # bound to two classes


# --- Python/C++ pairs shown with results ----------------------------------


def test_python_names_and_the_implementation_a_wrapper_calls():
    find_sssr = _chunk("Code/GraphMol/FindRings.cpp", "MolOps::findSSSR", "int findSSSR() {}")
    num_atoms = _chunk("Code/GraphMol/ROMol.cpp", "ROMol::getNumAtoms", "unsigned getNumAtoms() {}")
    add = _chunk("Code/ForceField/ForceField.cpp", "operator", "void operator+=() {}")
    other = _chunk("Code/GraphMol/Other.cpp", "unrelated", "void unrelated() {}")
    chunks = [
        find_sssr,
        num_atoms,
        add,
        other,
        *SSSR_WRAPPER,
        _wrap(
            "Mol.cpp",
            "wrap",
            '.def("GetNumAtoms", &ROMol::getNumAtoms)\n.def("__iadd__", &ForceField::operator)',
        ),
    ]
    index = DefinitionIndex(chunks)
    helper = 4  # the getSSSR wrapper function

    assert index.python_names(0) == ["GetSSSR"]
    assert index.python_names(helper) == ["GetSSSR"]
    assert index.python_names(1) == ["GetNumAtoms"]
    assert index.python_names(2) == []  # operators are not shown
    assert index.python_names(3) == []
    assert index.wrapped(helper) == 0
    # Bound directly, without a helper: nothing in between.
    assert index.wrapped(1) is None


def test_wrapper_skips_error_constructors_and_prefers_the_file_named_after_the_call():
    chunks = [
        _chunk("Code/RDGeneral/Exceptions.h", "ValueErrorException", "ValueErrorException() {}"),
        _chunk("Code/GraphMol/XQMol.cpp", "SubstructMatch", "bool SubstructMatch() {}"),
        _chunk("Code/GraphMol/SubstructMatch.cpp", "SubstructMatch", "bool SubstructMatch() {}"),
        _wrap(
            "rdmolops.cpp",
            "helpHasSubstructMatch",
            """bool helpHasSubstructMatch(const ROMol &mol) {
  if (!mol.getNumAtoms()) throw ValueErrorException("empty");
  return SubstructMatch(mol);
}""",
        ),
        _wrap("rdmolops.cpp", "wrap", 'python::def("HasSubstructMatch", helpHasSubstructMatch);'),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("HasSubstructMatch") == 2
    assert index.python_names(0) == []


def test_search_results_carry_their_python_names_and_wrapped_code(tmp_path: Path):
    config = Config(data_dir=tmp_path)
    find_sssr = _chunk("Code/GraphMol/FindRings.cpp", "MolOps::findSSSR", "int findSSSR() {}")
    chunks = [find_sssr, *SSSR_WRAPPER]
    save_chunks(chunks, config.chunks_path)
    save_embeddings(np.eye(3, dtype="float32"), config.embeddings_path)

    results = Retriever(config).search("findSSSR getSSSR GetSSSR", top_k=3, mode="keyword")

    by_symbol = {r.chunk.symbol_name: r for r in results}
    assert by_symbol["MolOps::findSSSR"].python_names == ["GetSSSR"]
    assert by_symbol["MolOps::findSSSR"].calls is None
    assert by_symbol["getSSSR"].python_names == ["GetSSSR"]
    assert by_symbol["getSSSR"].calls == find_sssr


def test_overloads_whose_helpers_call_the_same_function_are_not_ambiguous():
    embed = _chunk("Code/GraphMol/Embedder.cpp", "DGeomHelpers::EmbedMolecule", "int Embed() {}")
    chunks = [
        embed,
        _wrap(
            "rdDistGeom.cpp",
            "EmbedMolecule",
            "int EmbedMolecule(ROMol &m) {\n  return DGeomHelpers::EmbedMolecule(m);\n}",
        ),
        _wrap(
            "rdDistGeom.cpp",
            "EmbedMolecule2",
            "int EmbedMolecule2(ROMol &m, int s) {\n  return DGeomHelpers::EmbedMolecule(m, s);\n}",
        ),
        _wrap(
            "rdDistGeom.cpp",
            "wrap",
            'python::def("EmbedMolecule", RDKit::EmbedMolecule);\n'
            'python::def("EmbedMolecule", RDKit::EmbedMolecule2);',
        ),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("EmbedMolecule") == 0
    assert index.wrapped(1) == index.wrapped(2) == 0
    assert index.python_names(2) == ["EmbedMolecule"]


def test_wrapper_skips_logging_calls_and_type_named_definitions():
    chunks = [
        _chunk("Code/RDGeneral/RDLog.h", "deprecationWarning", "void deprecationWarning() {}"),
        _chunk("Code/GraphMol/Builder.h", "string", "static const std::string &string() {}"),
        _chunk("Code/GraphMol/Atom.cpp", "Atom::getValence", "int getValence() {}"),
        _wrap(
            "Atom.cpp",
            "getExplicitValenceHelper",
            """int getExplicitValenceHelper(const Atom *atom) {
  RDLog::deprecationWarning("use GetValence");
  std::string unused = string();
  return getValence(atom);
}""",
        ),
        _wrap("Atom.cpp", "wrap", '.def("GetExplicitValence", getExplicitValenceHelper)'),
    ]
    index = DefinitionIndex(chunks)

    assert index.definition("GetExplicitValence") == 2
    assert index.python_names(0) == index.python_names(1) == []


def test_functions_named_like_errors_are_still_followed():
    chunks = [
        _chunk("Code/GraphMol/MolAlign/AlignMolecules.cpp", "getAlignmentError", "double f() {}"),
        _wrap(
            "rdMolAlign.cpp",
            "alignmentErrorHelper",
            "double alignmentErrorHelper(ROMol &m) {\n  return MolAlign::getAlignmentError(m);\n}",
        ),
        _wrap("rdMolAlign.cpp", "wrap", 'python::def("AlignmentError", alignmentErrorHelper);'),
    ]
    assert DefinitionIndex(chunks).definition("AlignmentError") == 0
