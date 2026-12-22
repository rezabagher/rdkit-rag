# Changelog

All notable changes to rdkit-rag are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `ask` streams the answer: it is printed as the model writes it instead of
  all at once at the end. A reasoning model's thinking stays hidden, and
  the sources and citation check follow the complete answer.

- Plain-English descriptions of code in the embeddings: `index` embeds each
  implementation chunk together with a one- or two-sentence description.
  Descriptions for 14,157 chunks of RDKit master `1e3589427` (written by
  `qwen3:1.7b`) ship with the package; `rdkit-rag describe` writes them for
  newer code with the local Ollama model. Search results, the keyword index
  and the `ask` context are unchanged. On RDKit `ce08c344e`: built-in
  hybrid MRR 0.50 -> 0.57, R@10 0.67 -> 0.73 (concept R@10 0.50 -> 0.63,
  identifier 1.00 -> 0.93);
  held-out MRR 0.37 -> 0.51, R@10 0.44 -> 0.67. `RDKIT_RAG_DESCRIPTIONS=off`
  turns them off. The first `index` after upgrading re-embeds the described
  chunks once.

- Code formatting and linting with Ruff (`ruff format`, `ruff check`),
  configured in `pyproject.toml`, checked in CI, with an optional
  pre-commit hook. The existing code was reformatted once.

- Definition links in hybrid search: code names mentioned in the top
  documentation and header results are followed to the chunks that define
  them, which are merged into the ranking and marked in `search` output.
  Built-in benchmark: concept Recall@10 0.27 -> 0.43, MRR 0.14 -> 0.30;
  overall hybrid Recall@10 0.49 -> 0.62, MRR 0.33 -> 0.47.
- `eval/heldout_questions.toml`: 18 held-out concept questions, written
  after the definition links were developed, to check that the gain is not
  specific to the built-in set (Recall@10 0.33 -> 0.44, MRR 0.11 -> 0.32).
- Definition links follow Python names through RDKit's Boost.Python
  registrations to the C++ code they wrap (`GetSSSR` -> `MolOps::findSSSR`).
  Built-in benchmark: concept Recall@10 0.43 -> 0.50, MRR 0.30 -> 0.34;
  overall hybrid Recall@10 0.62 -> 0.67, MRR 0.47 -> 0.50. Held-out: MRR
  0.32 -> 0.37, Recall@10 unchanged (0.44).
- `search` results and `ask` context show the Python names bound to C++
  code (`Python: GetSSSR`) and, for Boost.Python wrapper functions, the
  implementation they call (`Calls: findSSSR (Code/GraphMol/FindRings.cpp:...)`).
- `rdkit-rag serve`: a local search server (127.0.0.1 only) that keeps the
  index and embedding model loaded. `search` and `ask` use it automatically
  while it runs, so a `search` takes about 0.5 s instead of 6 s; without a
  server they search in-process as before. `RDKIT_RAG_SERVER` sets its URL
  or turns it off.
- `ask` checks the answer's citations: every `file:lines` reference is
  compared with the chunks the model was given, and citations of files or
  lines it was not shown are listed under CITATION CHECK. Each context
  source now shows the citation to copy, and the question repeats the
  instruction: with `qwen3:1.7b`, 21 of 30 concept answers cite code (none
  did before), and 35 of 39 citations point to code in the context.

### Fixed

- Definition links on newer RDKit: the nanobind bindings RDKit added in
  `nbWrap/` directories count as wrapper code, so their helpers no longer
  stand in for the implementation (`GetSSSR` -> `findSSSR` again, not the
  `nbWrap/MolOps.cpp` helper). A Python name with a binding no longer links
  to C++ code whose name differs only in case (`HasSubstructMatch` ->
  `SubstructMatch`, not the `hasSubstructMatch` helper in
  `RascalMCES.cpp`). On RDKit master `1e3589427`, built-in hybrid MRR
  0.52 -> 0.58 and R@10 0.69 -> 0.73 (`sssr` and `substructure` back at
  rank 1); results on `ce08c344e` are unchanged.
- Python bindings no longer resolve to an error constructor that the
  wrapper throws (`ValueErrorException`), and among same-named overloads the
  one in the file named after the function is preferred
  (`HasSubstructMatch` -> `SubstructMatch.cpp`, not `XQMol.cpp`).
- Citation check: the same citation written two ways (`./code/...` and
  `Code/...`) is counted once; a GitHub URL or `../` before the path no
  longer makes a correct citation "file not in context"; and prose after a
  one-line citation (`MolOps.cpp:150 - 3 passes`) is no longer read as a
  line range. A top result cut before any of its code is not listed as a
  source.
- `ask` reports an error while connecting to Ollama as an Ollama error
  instead of a raw exception.

## [0.1.0] - 2026-11-28

First public release (beta).

### Added

- `rdkit-rag index`: scans Python, C/C++, Markdown and reStructuredText
  files, skipping git-ignored files, and splits them into chunks: Python by
  `ast`, C/C++ by signature and brace matching, docs by section.
- Local embeddings with sentence-transformers (BGE models by default).
- BM25 keyword index with code-aware tokenization (whole identifiers plus
  their camelCase and snake_case parts).
- `rdkit-rag search` with three modes: hybrid (default, reciprocal rank
  fusion of vector and keyword results), vector, and keyword.
- `rdkit-rag ask`: answers from the retrieved code with a local Ollama
  model, citing files and line ranges.
- Incremental indexing: re-running `index` embeds only new or changed
  chunks and reuses all other embeddings. Index files are written
  atomically, and the index records the git commit it was built from.
- `rdkit-rag eval`: a built-in set of 45 RDKit questions with known
  relevant locations, reporting Recall@k and MRR per search mode and
  category, with optional JSON output. Baseline in `eval/baseline.json`.

[Unreleased]: https://github.com/rezabagher/rdkit-rag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rezabagher/rdkit-rag/releases/tag/v0.1.0
