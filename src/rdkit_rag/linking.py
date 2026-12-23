"""Definition links: follow code names mentioned in documentation and
headers to the code that defines them.

A plain-English question ("How does RDKit find the smallest set of smallest
rings?") is usually matched best by text that explains the concept: a
section of the RDKit Book or a commented declaration in a header. Those
texts name the functions involved (``findSSSR``, ``SanitizeMol``), but the
definitions themselves are written in code vocabulary and rank poorly. So
after hybrid search, the code names mentioned in the top documentation and
header results are looked up in a table of definitions, and the defining
chunks are merged into the ranking.

On the built-in benchmark this raised concept-question Recall@10 from 0.27 to
0.43, and from 0.33 to 0.44 on 18 held-out questions written afterwards
(eval/heldout_questions.toml).

Docs often use Python names (``GetSSSR``) whose C++ code has another name
(``MolOps::findSSSR``). Those are resolved through the Boost.Python
registrations in the ``Wrap/`` directories: ``python::def("GetSSSR",
getSSSR, ...)`` binds the name to a wrapper function, and the wrapper's body
calls the implementation. That raised concept Recall@10 further to 0.50
(held-out: MRR 0.32 -> 0.37, Recall@10 unchanged).

Pseudocode:

    BUILD(chunks):                              (once per index)
        FOR EACH implementation chunk with a name:
            record name -> chunk, preferring library code over wrapper,
            demo and test code
        FOR EACH line in a wrapper file that gives a C++ function a Python name:
            find the bound C++ function
            IF it is a wrapper helper: follow its body to the RDKit call
            record Python name -> implementation
                (drop a name bound to different code in different places)

    LINKS(ranking):                             (each hybrid search)
        take the first 3 documentation or header chunks in the top 20
        FOR EACH name in them that looks like code (camelCase, snake_case):
            find its definition: same-named C++ library code first,
            then the Python binding, then any other definition
        RETURN the definitions, most mentioned first
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .keyword import is_test_path
from .models import Chunk

DOC_LANGUAGES = frozenset({"Markdown", "reStructuredText"})
HEADER_SUFFIXES = (".h", ".hpp")

# Look for documentation/header chunks among this many top results...
LINK_WINDOW = 20
# ...and read code names from the first this-many of them.
LINK_SOURCES = 3

_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
# camelCase / PascalCase with an inner capital (sanitizeMol, MolToSmiles,
# GetSSSR), or snake_case. Plain words such as "Molecule" or "RDKit" don't
# qualify, so prose doesn't link to unrelated functions with common names.
_CODE_NAME_RE = re.compile(r"[a-z][A-Z]|[A-Z][a-z]+[A-Z]")

# A Boost.Python registration: python::def("Name", ...) or .def("Name", ...).
_BINDING_RE = re.compile(r'\bdef\(\s*"(\w+)"\s*,')
# A function call, optionally qualified (MolOps::findSSSR(...)), but not a
# method call (mol.getNumAtoms(), ptr->getIdx()).
_CALL_RE = re.compile(r"(?<![\w.>:])((?:\w+::)*)(\w+)\s*\(")
# Qualifiers of calls that never lead to RDKit implementations.
_FOREIGN_QUALIFIERS = ("std::", "boost::", "python::", "nb::", "nanobind::", "RDLog::")
# Calls that construct an exception to throw (ValueErrorException(...))
# rather than do the work. (Logging goes through RDLog::, skipped above.)
_ERROR_SUFFIXES = ("Exception",)
# Definitions named like a type: conversion operators and accessors such as
# "operator bool()" or "static const std::string &string()". Never the
# implementation of a Python function.
_TYPE_NAMES = frozenset(
    {"bool", "char", "double", "float", "int", "long", "operator", "string", "void"}
)
# At most this many Python names are shown for one implementation.
MAX_PYTHON_NAMES = 5


def is_header(chunk: Chunk) -> bool:
    return chunk.file_path.endswith(HEADER_SUFFIXES)


def is_wrapper(path: str) -> bool:
    """Wrapper code, which exposes C++ functions to Python: the Boost.Python
    Wrap/ directories and RDBoost's shared utilities, and the nanobind
    nbWrap/ directories that RDKit added next to them in 2026."""
    parts = path.split("/")
    return "Wrap" in parts or "nbWrap" in parts or "RDBoost" in parts


def is_describing(chunk: Chunk) -> bool:
    """Documentation and headers describe code rather than implement it."""
    return chunk.language in DOC_LANGUAGES or is_header(chunk)


def looks_like_code_name(token: str) -> bool:
    return bool(_CODE_NAME_RE.search(token)) or "_" in token.strip("_")


def short_name(symbol_name: str) -> str:
    """The last component of a symbol: MolOps::sanitizeMol -> sanitizeMol,
    SaltRemover.StripMol -> StripMol."""
    return re.split(r"::|\.", symbol_name)[-1]


def bindings(text: str) -> list[tuple[str, str]]:
    """(Python name, bound C++ function) for each Boost.Python registration
    in wrapper code. The function is the last (qualified) name in the second
    argument: getSSSR, &ROMol::getNumAtoms -> ROMol::getNumAtoms, and
    (std::string (*)(const ROMol &))RDKit::MolToSmiles -> RDKit::MolToSmiles.
    Lambdas are skipped."""
    found = []
    for match in _BINDING_RE.finditer(text):
        start = match.end()
        depth = 0
        end = start
        while end < len(text):
            char = text[end]
            if char in "(<[{":
                depth += 1
            elif char in ")>]}":
                if depth == 0:
                    break
                depth -= 1
            elif char == "," and depth == 0:
                break
            end += 1
        expression = text[start:end].strip()
        names = re.findall(r"[A-Za-z_][\w:]*", expression)
        if names and not expression.startswith("["):
            found.append((match.group(1), names[-1]))
    return found


def _rank(path: str) -> int:
    """Which same-named definition to prefer: library code, then wrappers and
    demos, then tests."""
    if is_test_path(path):
        return 2
    return 1 if is_wrapper(path) or "/Demos/" in path else 0


@dataclass(frozen=True)
class Link:
    definition: int  # chunk index of the defining code
    name: str  # the code name as it was written in the source
    source: int  # chunk index of the doc/header that mentions it


class DefinitionIndex:
    """Maps a function/class name to the chunk that defines it.

    Only implementation chunks count as definitions: not documentation, not
    headers (declarations), and wrapper or test code only if nothing else
    defines the name. Names are compared case-insensitively, because docs
    often use the Python spelling (SanitizeMol) of a C++ function
    (sanitizeMol). A Python name with no implementation of the same name is
    looked up through its Boost.Python binding.
    """

    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks
        self._by_name: dict[str, int] = {}
        for i, chunk in enumerate(chunks):
            if not chunk.symbol_name or is_describing(chunk):
                continue
            name = short_name(chunk.symbol_name).lower()
            current = self._by_name.get(name)
            if current is None or _rank(chunk.file_path) < _rank(chunks[current].file_path):
                self._by_name[name] = i

        # For resolving bindings: C++ definitions by exact name, including
        # headers, since many small functions are defined inline there.
        self._cpp: dict[str, list[int]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            if chunk.symbol_name and chunk.language == "C++" and not is_test_path(chunk.file_path):
                name = short_name(chunk.symbol_name)
                if name not in _TYPE_NAMES:
                    self._cpp[name].append(i)

        # Python name (exact spelling) -> implementation, and the wrapper
        # helpers in between. A name that several classes bind to different
        # code (GetNumAtoms, Clear) is ambiguous and dropped; overloads whose
        # helpers all call the same function are not.
        targets: dict[str, set[int]] = defaultdict(set)
        helpers: dict[str, set[int]] = defaultdict(set)
        for chunk in chunks:
            if not is_wrapper(chunk.file_path) or "def(" not in chunk.content:
                continue
            for python_name, function in bindings(chunk.content):
                found = self._implementation(python_name, function, chunk.file_path)
                if found is not None:
                    helper, target = found
                    targets[python_name].add(target)
                    if helper is not None:
                        helpers[python_name].add(helper)
        self._bound = {key: found.pop() for key, found in targets.items() if len(found) == 1}

        # For showing Python and C++ code together: the Python names of each
        # implementation and wrapper helper, and the implementation each
        # helper calls.
        self._python_names: dict[int, set[str]] = defaultdict(set)
        helper_targets: dict[int, set[int]] = defaultdict(set)
        for python_name, target in self._bound.items():
            if python_name.startswith("__"):
                continue  # operators such as __iadd__
            self._python_names[target].add(python_name)
            for helper in helpers[python_name]:
                self._python_names[helper].add(python_name)
                helper_targets[helper].add(target)
        self._wraps = {
            helper: found.pop() for helper, found in helper_targets.items() if len(found) == 1
        }

    def _cpp_definition(self, qualified_name: str) -> int | None:
        """The C++ definition of a (possibly qualified) name outside wrapper
        code, preferring implementation files to headers.

        For Q::f, a definition named Q::f fits best; f defined in a file
        named after Q (a method defined inside its class) or a free function
        f (Q was a namespace) also fit. A method of another class is never
        used: ROMol::getNumAtoms must not resolve to CIPMol::getNumAtoms.
        """
        *qualifiers, name = qualified_name.split("::")
        found = [i for i in self._cpp.get(name, ()) if not is_wrapper(self._chunks[i].file_path)]
        if qualifiers:
            owner = qualifiers[-1]

            def fit(i: int) -> int | None:
                chunk = self._chunks[i]
                assert chunk.symbol_name is not None
                if chunk.symbol_name.endswith(f"{owner}::{name}"):
                    return 0
                if Path(chunk.file_path).stem == owner:
                    return 1
                if "::" not in chunk.symbol_name and "." not in chunk.symbol_name:
                    return 2
                return None

            fits = {i: fit(i) for i in found}
            found = [i for i in found if fits[i] is not None]
        else:
            fits = dict.fromkeys(found, 0)
        # An exact Q::f match first; otherwise implementation files before
        # headers (MolOps::addHs is in AddHs.cpp, declared in MolOps.h), and
        # a file named after the function (SubstructMatch.cpp rather than
        # an overload in XQMol.cpp).
        found.sort(
            key=lambda i: (
                fits[i] != 0,
                is_header(self._chunks[i]),
                fits[i],
                Path(self._chunks[i].file_path).stem != name,
            )
        )
        return found[0] if found else None

    def _implementation(
        self, python_name: str, function: str, wrapper_file: str
    ) -> tuple[int | None, int] | None:
        """(wrapper helper, implementation) of a C++ function bound in
        wrapper_file. The implementation is the function's own definition
        (no helper) or, if it is a helper in wrapper code, the RDKit
        function the helper calls."""
        candidates = self._cpp.get(short_name(function), [])
        helpers = [i for i in candidates if self._chunks[i].file_path == wrapper_file]
        if not helpers:
            definition = self._cpp_definition(function)
            if definition is not None:
                return None, definition
            helpers = [i for i in candidates if is_wrapper(self._chunks[i].file_path)]
        if not helpers:
            return None

        helper = helpers[0]
        content = self._chunks[helper].content
        body = content[content.find("{") + 1 :] if "{" in content else ""
        calls = _CALL_RE.findall(body)
        # The wrapped function is most likely a call with the same name
        # (DGeomHelpers::EmbedMolecule), then a qualified call
        # (MolOps::findSSSR) rather than a conversion utility.
        same_name = {python_name.lower(), short_name(function).lower()}
        calls.sort(key=lambda call: (call[1].lower() not in same_name, not call[0]))
        for qualifier, name in calls:
            if qualifier.startswith(_FOREIGN_QUALIFIERS):
                continue
            # Unqualified calls must look like code names, so that local
            # variables constructed with parentheses (params(...)) are skipped.
            if not qualifier and not looks_like_code_name(name):
                continue
            if name.endswith(_ERROR_SUFFIXES):
                continue
            definition = self._cpp_definition(qualifier + name)
            if definition is not None:
                return helper, definition
        return None

    def python_names(self, i: int) -> list[str]:
        """The Python names bound to a chunk: to the C++ implementation, or
        to the wrapper helper that calls it. At most MAX_PYTHON_NAMES."""
        return sorted(self._python_names.get(i, ()))[:MAX_PYTHON_NAMES]

    def wrapped(self, i: int) -> int | None:
        """For a wrapper helper, the chunk of the implementation it calls."""
        return self._wraps.get(i)

    def definition(self, name: str) -> int | None:
        """The chunk that defines a code name, if any.

        C++ library code with the same name comes first (MolFromSmarts).
        Otherwise a Python name spelled exactly as bound is followed to its
        implementation (GetSSSR -> findSSSR); this also beats C++ code whose
        name differs only in case (HasSubstructMatch is SubstructMatch, not
        a hasSubstructMatch helper in RascalMCES.cpp) and an unrelated
        Python function of the same name. Then any other definition, such as
        a C++ name that differs in case when there is no binding
        (SanitizeMol -> MolOps::sanitizeMol).
        """
        direct = self._by_name.get(name.lower())
        bound = self._bound.get(name)
        if direct is not None:
            chunk = self._chunks[direct]
            assert chunk.symbol_name is not None
            same_spelling = short_name(chunk.symbol_name) == name
            if (
                chunk.language == "C++"
                and _rank(chunk.file_path) == 0
                and (same_spelling or bound is None)
            ):
                return direct
        return bound if bound is not None else direct

    def links(self, ranking: list[int]) -> list[Link]:
        """Definitions of the code names mentioned by the top describing
        chunks in a ranking, most often mentioned first."""
        sources = [i for i in ranking[:LINK_WINDOW] if is_describing(self._chunks[i])][
            :LINK_SOURCES
        ]

        mentions: Counter[str] = Counter()
        first_seen: dict[str, tuple[str, int]] = {}
        for source in sources:
            names = set(_IDENTIFIER_RE.findall(self._chunks[source].content))
            # Sorted so that ties are broken the same way on every run.
            for name in sorted(names):
                key = name.lower()
                if looks_like_code_name(name) and self.definition(name) is not None:
                    mentions[key] += 1
                    first_seen.setdefault(key, (name, source))

        links = []
        for key, _ in mentions.most_common():
            name, source = first_seen[key]
            definition = self.definition(name)
            assert definition is not None
            links.append(Link(definition=definition, name=name, source=source))
        return links
