# Roadmap

Where rdkit-rag is today and what comes next. Phases are ordered by value:
measure first, then improve retrieval, then deepen code understanding.

## Current state (v0.1, beta)

- Index Python, C/C++, Markdown and RST; respects `.gitignore`
- Language-aware chunking: `ast` for Python, heuristic signature + brace
  matching for C++, headings for docs; ~99% of non-blank lines indexed on RDKit
- Local embeddings (sentence-transformers, BGE) and BM25 keyword search,
  combined into hybrid search
- `search` and `ask` (Ollama) with cited sources, and `serve` to keep
  the model loaded between searches
- Incremental updates: re-running `index` embeds only new or changed code
- `rdkit-rag eval`: 45-question benchmark reporting Recall@k and MRR,
  plus 18 held-out questions
- Definition links: hybrid search follows code names in the top docs and
  headers to the code that defines them
- Plain-English descriptions of RDKit code (shipped, or written locally by
  `rdkit-rag describe`) embedded with the code
- 217 unit tests, no model download needed to run them

Measured on RDKit (laptop, GTX 1650 Ti): 2,201 files, 25,004 chunks,
~20 min for a first full index, ~16 s for an update with no changes,
~6 s per search (0.5 s with `rdkit-rag serve` running), ~44 s per answer
with qwen3:1.7b.

## Phase 1: Measure and improve retrieval

- [x] **Evaluation set**: 45 RDKit questions (30 concept, 15 identifier)
  with the known correct file/function, and `rdkit-rag eval` reporting
  Recall@k and MRR. First baseline: hybrid R@10 0.49, MRR 0.33
  (identifier R@10 0.93, concept R@10 0.27). Plus 18 held-out concept
  questions (`eval/heldout_questions.toml`) for checking changes that were
  tuned on the main set.
- [x] **Hybrid search**: BM25 keyword search merged with vector results
  (reciprocal rank fusion), with code-aware tokenization. Targets exact
  identifiers such as `MolToSmiles` or `sanitizeMol` that embeddings often
  miss. Measured: hybrid has the best R@5/R@10, but keyword alone has a
  slightly higher MRR (0.35 vs 0.33).
- [x] **Definition links for concept questions**: concept questions mostly
  retrieved documentation and headers instead of the implementing code.
  Hybrid search now follows code names mentioned in the top doc/header
  results to their definitions. Concept R@10 0.27 -> 0.43, MRR 0.14 -> 0.30;
  held-out R@10 0.33 -> 0.44, MRR 0.11 -> 0.32; identifier R@10 0.93 -> 1.00.
  Tried and rejected (gain of at most one question): dropping the Japanese
  doc translations, down-weighting or capping docs, capping chunks per file,
  boosting the `.cpp` next to a matching header, and reranking with
  `ms-marco-MiniLM-L-6-v2` (also ~2 s per query).
- [x] **Code descriptions in the embeddings**: each implementation chunk is
  embedded with a one- or two-sentence description written by `qwen3:1.7b`
  (14,157 shipped for RDKit master `1e3589427`; about 5 h to write on a GTX 1650
  Ti). On RDKit `ce08c344e`: built-in hybrid MRR 0.50 -> 0.57, concept R@10 0.50 -> 0.63;
  held-out MRR 0.37 -> 0.51, R@10 0.44 -> 0.67, no held-out question worse.
  Cost: identifier R@10 1.00 -> 0.93 (`MaxMinPicker` fell out of the top
  10). Also putting them in the keyword index helped the built-in set more
  (MRR 0.58) but lowered held-out MRR (0.35), so they are only embedded.
- [ ] **Remaining concept misses** (R@10 0.63): often the explaining docs
  never name the function, or the question uses words the code doesn't
  ("octanol-water partition" for Crippen logP, "drug-likeness" for QED).
  Ideas: a code-specific embedding model; asking a larger local LLM for
  candidate names (checked against the index); better descriptions from a
  larger model.
  Tried and rejected:
  - Skipping link names that appear in many docs (`MolFromSmiles`,
    `getNumAtoms`): at a 1% document-frequency cut-off R@10 rose 0.67 -> 0.71
    (held-out 0.44 -> 0.50), but the gains were at ranks 7-10 and vanished
    at 1.25%, so the cut-off was fitted to the questions.
  - Asking `qwen3:1.7b` which RDKit functions implement the question and
    linking to the names that exist: 0.6 s per question, built-in R@10
    0.67 -> 0.69 but R@1 0.44 -> 0.40, held-out unchanged. The model mostly
    invents names (`SurfaceAreaCalculator`, `DrugLikeScore`).
- [ ] **Reranking**: re-order the top ~50 candidates with a cross-encoder.
  *Done when* it improves MRR on the eval set without making search too slow.
  General text rerankers don't help: `ms-marco-MiniLM-L-6-v2` gave no gain,
  and `bge-reranker-base` (top 30, ~1.9 s per query on a GTX 1650 Ti) made
  things worse. Reranking alone: built-in MRR 0.47 -> 0.31, held-out R@10
  0.44 -> 0.28. Fused with the hybrid order: built-in R@10 unchanged, MRR
  0.47 -> 0.42; held-out R@10 0.44 -> 0.50 but MRR 0.32 -> 0.14. Next to try:
  a code-trained reranker.

## Phase 2: Deeper code understanding

- [ ] **tree-sitter C++ chunking**: replace the heuristic chunker with a real
  parse; keep the heuristic as a fallback.
  Tried: `tree-sitter-cpp` 0.23, with the heuristic kept for code it
  misreads (mostly around macros). On RDKit `68481ef36` it kept 15,851
  function spans unchanged and found about 1,100 the heuristic missed
  (operators, methods of class templates, `extern "C"` functions, return
  types on the line above), 3% more chunks in all. With every new chunk
  described, built-in R@10 0.73 -> 0.71 (MRR 0.57 unchanged) and held-out
  MRR 0.56 -> 0.53 (R@10 0.72 unchanged): three questions dropped one or two
  places and none improved, as the extra small chunks crowd the top 10. Not
  worth two new dependencies for now; worth another look if a feature such
  as test links needs exact function boundaries.
- [x] **Python ↔ C++ links**: Python names are mapped to the C++ code they
  wrap through the Boost.Python `def(...)` registrations (following wrapper
  helpers to the function they call), and definition links use the mapping.
  Concept R@10 0.43 -> 0.50, MRR 0.30 -> 0.34; held-out MRR 0.32 -> 0.37
  (R@10 unchanged); no question got worse on either set. 958 of ~1,400
  bound names resolve.
- [x] **Python/C++ pairs in results**: `search` and `ask` show the Python
  names bound to a C++ result, and for wrapper code the implementation it
  calls (shown as a pointer, not added to the ranking; rankings unchanged).
- [ ] **Test ↔ implementation links**: connect Catch2 `TEST_CASE`s and Python
  tests to the functions they exercise.

## Phase 3: Day-to-day usability

- [x] **Incremental indexing**: every run re-chunks the repository and reuses
  the stored embedding of each chunk whose text is unchanged; only new or
  changed chunks are embedded. Updating a 21 Nov index (1,470 chunks changed)
  took 67 s instead of ~20 min. Still to do: re-chunk only files whose
  content hash changed, to cut the ~16 s no-change update further.
- [x] **Persistent server mode**: `rdkit-rag serve` keeps the index and
  embedding model loaded on 127.0.0.1; `search` and `ask` use it when it
  runs. A `search` command takes 0.5 s instead of 5.7 s (the search itself
  0.05 s), and the server reloads the index after `rdkit-rag index`.
- [x] **Streaming answers**: `ask` prints the answer as Ollama writes it,
  with any `<think>` block hidden. In a run with qwen3:1.7b the first words
  appeared after 14 s of hidden thinking instead of the whole answer
  after 23 s (both counted from the end of the search). The citation check
  runs once the answer is complete.
- [x] **Citation check**: `ask` compares every `file:lines` in the answer
  with the chunks in the context and lists citations of code the model was
  not shown. `qwen3:1.7b` never cited until each source showed the citation
  to copy and the question repeated the instruction. On the 30 concept
  questions, 21 answers now cite (0 before); 35 of 39 citations point to code
  in the context, and the other 4 (lines the model was not shown) are flagged.

## Later / optional

- **cppcheck findings as metadata**: attach static-analysis warnings to chunks
  by line range. Only if a trial on `Code/GraphMol/` shows mostly real issues
  (without a compile database, expect many false positives).
- **Approximate vector index** (FAISS/HNSW) if the index grows to millions of
  chunks or multiple repositories.

## Out of scope

- Cloud LLM or embedding APIs; the tool stays local-first.
- Multi-user hosting.
