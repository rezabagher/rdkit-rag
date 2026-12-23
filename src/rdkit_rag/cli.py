"""CLI entrypoints for rdkit-rag: index, describe, search, ask, serve, eval.

Pseudocode:

    read the settings from the environment (and a .env file)

    index REPOSITORY:
        build or update the index (see indexer.py) and print the counts

    describe:
        stop IF there is no index yet
        find implementation chunks that have no description yet
        stop IF there are none
        check that Ollama runs and has the model
        write a description for each, saving each one at once (resumable)
        tell the user to run index again to embed them

    search QUESTION:
        IF a search server runs for this index:
            ask the server
        ELSE:
            search in this process
        print each result: score, file, symbol, Python names, the
            implementation a wrapper calls, lines, code

    ask QUESTION:
        check that Ollama runs and has the model
        search, and build the context from the top results
        print the context (with --show-context), then the ANSWER heading
        print the answer piece by piece as the model writes it
        print the sources and the citation check
        ON Ctrl-C: print "Stopped."
        ON a closed pipe (ask ... | head): exit quietly

    serve:
        take the port, then load the index and the embedding model
        answer searches until Ctrl-C

    eval [QUESTION SET]:
        load the questions (the built-in set by default)
        warn about questions whose answer is not in the index
        FOR EACH search mode:
            search every question and note the rank of its answer
        print Recall@k and MRR per mode and category
        (and write them as JSON with --output)
"""

from __future__ import annotations

import json
import os
import sys
import time
from enum import Enum
from pathlib import Path

import typer

from .answering import answer_question, describe_pair
from .citations import describe_citations
from .config import Config, get_config
from .descriptions import available_descriptions, chunks_to_describe, generate_descriptions
from .evaluation import (
    QuestionSetError,
    default_questions_path,
    evaluate,
    load_questions,
    missing_targets,
    report_to_dict,
    same_commit,
)
from .indexer import RepositoryNotFoundError, run_index
from .ollama_client import (
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaRequestError,
    OllamaUnavailableError,
)
from .retriever import CorruptIndexError, EmptyIndexError, Retriever, SearchResult
from .server import DEFAULT_PORT, SearchService, ServerUnavailableError, connect, make_server
from .server import server_url as make_server_url
from .store import load_chunks, load_metadata


class SearchMode(str, Enum):
    hybrid = "hybrid"
    vector = "vector"
    keyword = "keyword"


MODE_HELP = (
    "hybrid: combine meaning-based (vector) and keyword (BM25) ranking; "
    "vector: meaning only; keyword: exact words and identifiers only "
    "(fast, no embedding model needed)."
)


def _describe_score(result) -> str:
    ranks = []
    if result.vector_rank is not None:
        ranks.append(f"vector #{result.vector_rank}")
    if result.keyword_rank is not None:
        ranks.append(f"keyword #{result.keyword_rank}")
    if result.linked_from is not None:
        ranks.append(f"defines {result.linked_from}")
    suffix = f"  ({', '.join(ranks)})" if ranks else ""
    return f"Score: {result.score:.4g}{suffix}"


class _Searcher:
    """Searches through a running `rdkit-rag serve` if there is one for this
    index, otherwise in this process."""

    def __init__(self, config: Config):
        self.config = config

    def search(self, query: str, top_k: int = 8, mode: str = "hybrid") -> list[SearchResult]:
        client = connect(self.config)
        if client is not None:
            try:
                return client.search(query, top_k=top_k, mode=mode)
            except ServerUnavailableError:
                pass  # the server went away: search here instead
        return Retriever(self.config).search(query, top_k=top_k, mode=mode)


app = typer.Typer(
    name="rdkit-rag",
    help="Local RAG for exploring the RDKit codebase.",
    add_completion=False,
)


@app.command()
def index(
    repo_path: Path = typer.Argument(..., help="Path to a local RDKit repository."),
    force: bool = typer.Option(
        False, "--force", help="Re-embed everything (ignore existing embeddings)."
    ),
) -> None:
    """Build the index, or update it after the repository changes.

    Re-running on an existing index only embeds new or changed code, so run
    it again after every git pull.
    """
    config = get_config()
    try:
        result = run_index(repo_path, config, force=force)
    except RepositoryNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.echo()
    typer.echo(f"Repository: {result.repository_name}")
    if result.repository_commit:
        typer.echo(f"Commit: {result.repository_commit[:12]}")
    typer.echo(f"Files scanned: {result.files_scanned}")
    typer.echo(f"Files indexed: {result.files_indexed}")
    typer.echo(f"Chunks: {result.chunks_created:,}")
    if config.use_descriptions:
        typer.echo(f"With descriptions: {result.chunks_described:,}")
    if result.full_rebuild:
        typer.echo(f"Full rebuild: {result.chunks_embedded:,} chunks embedded")
    else:
        typer.echo(
            f"Updated: {result.chunks_embedded:,} new/changed chunks embedded, "
            f"{result.chunks_reused:,} reused"
        )
    typer.echo(f"Embedding model: {result.embedding_model}")
    typer.echo(f"Index location: {result.data_dir}/")


def _available_ollama(config: Config, model: str) -> OllamaClient:
    """A client for the model, or exit with advice if Ollama is down or the
    model isn't installed."""
    ollama_client = OllamaClient(model=model, host=config.ollama_host)
    try:
        ollama_client.check_available()
    except OllamaUnavailableError as e:
        typer.secho("Ollama is not available.", fg=typer.colors.RED)
        typer.echo()
        typer.echo(str(e))
        typer.echo()
        typer.echo("Make sure Ollama is installed and running (e.g. 'ollama serve').")
        typer.echo(f"OLLAMA_HOST={config.ollama_host}")
        raise typer.Exit(code=1)
    except OllamaModelNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        typer.echo()
        typer.echo("Set OLLAMA_MODEL (e.g. in .env) to one of the installed models,")
        typer.echo(f"or pull it with: ollama pull {model}")
        raise typer.Exit(code=1)
    return ollama_client


@app.command()
def describe(
    model: str | None = typer.Option(
        None, "--model", help="Ollama model to write with (default: OLLAMA_MODEL)."
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="Describe at most this many chunks, e.g. for a try."
    ),
) -> None:
    """Describe code that has no description yet, with the local Ollama model.

    rdkit-rag ships descriptions for the RDKit code they were written for,
    so this is only needed for newer code (or another repository). It can be
    stopped at any time and continues where it stopped. Run `rdkit-rag index`
    afterwards to embed the new descriptions.
    """
    config = get_config()
    try:
        chunks = load_chunks(config.chunks_path)
    except (OSError, ValueError) as e:
        typer.secho(f"Could not read the index: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not chunks:
        typer.secho("No index yet: run `rdkit-rag index <repo>` first.", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not config.use_descriptions:
        typer.secho(
            "RDKIT_RAG_DESCRIPTIONS is off: `index` will not use these descriptions.",
            fg=typer.colors.YELLOW,
        )

    todo = chunks_to_describe(chunks, available_descriptions(config))
    if not todo:
        typer.echo("Every implementation chunk already has a description.")
        return
    total = len(todo)
    if limit is not None:
        todo = todo[:limit]

    model = model or config.ollama_model
    ollama_client = _available_ollama(config, model)
    typer.echo(f"{total:,} chunks have no description; describing {len(todo):,} with {model}.")
    typer.echo(f"Writing to {config.descriptions_path} (safe to stop and run again).")

    start = time.perf_counter()

    def progress(done: int) -> None:
        if done % 25 and done != len(todo):
            return
        rate = (time.perf_counter() - start) / done
        left = (len(todo) - done) * rate / 60
        typer.echo(f"{done:,}/{len(todo):,}  {rate:.1f} s each, about {left:.0f} min left")

    try:
        written = generate_descriptions(todo, ollama_client, config.descriptions_path, progress)
    except OllamaRequestError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        typer.echo("The descriptions written so far are kept; run `describe` again to continue.")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        typer.echo()
        typer.echo("Stopped. The descriptions written so far are kept.")
        raise typer.Exit(code=130)

    typer.echo()
    typer.echo(f"Wrote {written:,} descriptions.")
    metadata = load_metadata(config.metadata_path)
    repo = metadata.repository_path if metadata else "<repo>"
    typer.echo(f"Embed them with: rdkit-rag index {repo}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language search query."),
    top_k: int = typer.Option(8, "--top-k", min=1, help="Number of results to return."),
    mode: SearchMode = typer.Option(SearchMode.hybrid, "--mode", help=MODE_HELP),
) -> None:
    """Search the indexed repository with a natural-language query."""
    config = get_config()
    try:
        results = _Searcher(config).search(query, top_k=top_k, mode=mode.value)
    except (EmptyIndexError, CorruptIndexError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if not results:
        typer.echo("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        typer.echo("-" * 60)
        typer.echo()
        typer.echo(f"{rank}. {_describe_score(result)}")
        typer.echo()
        typer.echo("File:")
        typer.echo(chunk.file_path)
        typer.echo()
        typer.echo("Symbol:")
        typer.echo(chunk.symbol_name or "(none)")
        typer.echo()
        for line in describe_pair(result):
            typer.echo(line)
            typer.echo()
        typer.echo("Lines:")
        typer.echo(f"{chunk.start_line}-{chunk.end_line}")
        typer.echo()
        typer.echo("Content:")
        typer.echo()
        typer.echo(chunk.content)
        typer.echo()
    typer.echo("-" * 60)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question."),
    top_k: int = typer.Option(6, "--top-k", min=1, help="Number of chunks to retrieve."),
    mode: SearchMode = typer.Option(SearchMode.hybrid, "--mode", help=MODE_HELP),
    show_context: bool = typer.Option(
        False, "--show-context", help="Print the retrieved context sent to Ollama."
    ),
) -> None:
    """Answer a question about the repository using retrieved code + Ollama."""
    config = get_config()
    ollama_client = _available_ollama(config, config.ollama_model)

    answering = False

    def start_answer(context: str) -> None:
        nonlocal answering
        if show_context:
            typer.echo("CONTEXT")
            typer.echo()
            typer.echo(context)
            typer.echo()
        typer.echo("ANSWER")
        typer.echo()
        answering = True

    try:
        result = answer_question(
            question,
            _Searcher(config),
            ollama_client,
            top_k=top_k,
            mode=mode.value,
            on_context=start_answer,
            on_text=lambda text: typer.echo(text, nl=False),
        )
    except (EmptyIndexError, CorruptIndexError, OllamaRequestError, ValueError) as e:
        if answering:
            typer.echo()
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        typer.echo()
        typer.secho("Stopped.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=130)
    except BrokenPipeError:
        # The reader went away (`ask ... | head`). Send the rest of the
        # output nowhere, so Python does not report the pipe again at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise typer.Exit(code=1)

    typer.echo()
    typer.echo()
    typer.echo("SOURCES USED")
    typer.echo()
    for i, source in enumerate(result.sources, start=1):
        typer.echo(f"{i}. {source}")
    typer.echo()
    typer.echo("CITATION CHECK")
    typer.echo()
    for line, problem in describe_citations(result.citations):
        typer.secho(line, fg=typer.colors.YELLOW if problem else None)


@app.command()
def serve(
    port: int = typer.Option(
        DEFAULT_PORT, "--port", min=0, max=65535, help="Port on 127.0.0.1 to listen on."
    ),
) -> None:
    """Keep the index and embedding model loaded for fast search and ask.

    While the server runs, `search` and `ask` use it automatically and skip
    the ~5 s start-up of loading the embedding model.
    """
    config = get_config()
    service = SearchService(config)
    # Take the port first, so a second server fails before the slow load.
    # Requests wait until serve_forever() starts.
    try:
        server = make_server(service, port)
    except OSError as e:
        typer.secho(f"Cannot listen on port {port}: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.echo("Loading the index and the embedding model...")
    try:
        chunks = service.warm_up()
    except (EmptyIndexError, CorruptIndexError) as e:
        server.server_close()
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    url = make_server_url(server.server_address[1])
    typer.echo(f"Serving {chunks:,} chunks from {config.data_dir.resolve()}/ at {url}")
    if port != DEFAULT_PORT:
        typer.echo(f"Set RDKIT_RAG_SERVER={url} for search and ask to use it.")
    typer.echo("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo()
    finally:
        server.server_close()


class EvalMode(str, Enum):
    all = "all"
    hybrid = "hybrid"
    vector = "vector"
    keyword = "keyword"


@app.command("eval")
def eval_command(
    questions: Path | None = typer.Argument(
        None,
        help="Question set (TOML) with the known relevant locations. "
        "Default: the built-in RDKit set.",
    ),
    mode: EvalMode = typer.Option(
        EvalMode.all, "--mode", help="Search mode to evaluate, or 'all' to compare them."
    ),
    k: list[int] = typer.Option(
        [1, 5, 10], "--k", min=1, help="Cut-offs for Recall@k (repeatable)."
    ),
    details: bool = typer.Option(
        False, "--details", help="Show the rank of the first relevant result per question."
    ),
    output: Path | None = typer.Option(
        None, "--output", help="Also write the full results as JSON to this file."
    ),
) -> None:
    """Measure retrieval quality (Recall@k, MRR) on a fixed question set."""
    questions_path = questions if questions is not None else default_questions_path()
    try:
        question_set = load_questions(questions_path)
    except QuestionSetError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    # Fail on an unusable --output now, not after a possibly long run.
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            typer.secho(f"Cannot write results to {output}: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)

    config = get_config()
    retriever = Retriever(config)
    try:
        chunks = retriever.chunks
    except (EmptyIndexError, CorruptIndexError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    metadata = load_metadata(config.metadata_path)
    index_commit = metadata.repository_commit if metadata else None
    if question_set.commit and index_commit and not same_commit(index_commit, question_set.commit):
        typer.secho(
            f"Note: the index is of commit {index_commit[:12]}, but the question "
            f"set was checked against {question_set.commit[:12]}.",
            fg=typer.colors.YELLOW,
        )
    for qid, target in missing_targets(chunks, question_set):
        where = f"{target.file}" + (f" ({target.symbol})" if target.symbol else "")
        typer.secho(f"Warning: {qid}: no indexed chunk matches {where}", fg=typer.colors.YELLOW)

    modes = ["hybrid", "vector", "keyword"] if mode is EvalMode.all else [mode.value]
    ks = tuple(sorted(set(k)))
    reports = []
    try:
        for m in modes:
            reports.append(evaluate(retriever, question_set, m, ks))
    except CorruptIndexError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    counts: dict[str, int] = {}
    for q in question_set.questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    summary = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
    typer.echo()
    typer.echo(f"{len(question_set.questions)} questions ({summary})")
    typer.echo()

    header = f"{'mode':<20}" + "".join(f"{'R@' + str(x):>8}" for x in ks) + f"{'MRR':>8}"
    typer.echo(header)
    typer.echo("-" * len(header))

    def row(label: str, scores) -> str:
        cells = "".join(f"{scores.recall[x]:>8.2f}" for x in ks)
        return f"{label:<20}{cells}{scores.mrr:>8.2f}"

    for report in reports:
        typer.echo(row(report.mode, report.overall))
        if len(report.by_category) > 1:
            for name, scores in report.by_category.items():
                typer.echo(row(f"  {name}", scores))
    typer.echo()
    typer.echo(f"MRR is computed over the top {ks[-1]} results.")

    if details:
        typer.echo()
        typer.echo(f"{'question':<30}{'category':<12}" + "".join(f"{m:>9}" for m in modes))
        for q in question_set.questions:
            ranks = "".join(f"{(str(r.ranks[q.id]) if r.ranks[q.id] else '-'):>9}" for r in reports)
            typer.echo(f"{q.id:<30}{q.category:<12}{ranks}")

    if output is not None:
        payload = {
            "questions": "built-in" if questions is None else str(questions),
            "question_set_commit": question_set.commit,
            "index_commit": index_commit,
            "embedding_model": metadata.embedding_model if metadata else None,
            "ks": list(ks),
            "results": [report_to_dict(r) for r in reports],
        }
        try:
            output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as e:
            typer.secho(f"Cannot write results to {output}: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        typer.echo(f"Results written to {output}")


if __name__ == "__main__":
    app()
