"""Build the descriptions file shipped with rdkit-rag.

Takes the descriptions available for the indexed RDKit checkout (the
shipped ones plus those written by `rdkit-rag describe`, or only those in
DESCRIPTIONS.jsonl if given) and writes
src/rdkit_rag/data/descriptions.jsonl.gz: a header line (RDKit commit,
model, prompt) followed by one {"key", "description"} row per
implementation chunk of that checkout, sorted by key, so the file is the
same every time it is built from the same descriptions.

usage: python scripts/ship_descriptions.py --model MODEL [DESCRIPTIONS.jsonl]

Pseudocode:

    IF there is no index: stop
    take the descriptions from the given file, ELSE the shipped and local ones
    keep only the descriptions of implementation chunks in the index
    write the shipped file:
        a header (RDKit commit, model, prompt, count)
        then one line per chunk with its key and description, sorted by key
        gzipped without a timestamp (the same input gives the same file)
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path

from rdkit_rag.config import Config
from rdkit_rag.descriptions import (
    PROMPT,
    SHIPPED_DESCRIPTIONS,
    available_descriptions,
    description_key,
    load_descriptions,
    needs_description,
)
from rdkit_rag.store import load_chunks, load_metadata

OUT = Path(__file__).resolve().parent.parent / "src" / "rdkit_rag" / "data" / SHIPPED_DESCRIPTIONS


def main() -> None:
    config = Config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", type=Path, default=None)
    parser.add_argument("--model", required=True, help="Ollama model that wrote them")
    args = parser.parse_args()

    metadata = load_metadata(config.metadata_path)
    if metadata is None:
        raise SystemExit("No index: run `rdkit-rag index` on the RDKit checkout first.")
    if args.source is None:
        # Read in full before the shipped file is overwritten below.
        descriptions = available_descriptions(replace(config, use_descriptions=True))
    else:
        descriptions = load_descriptions(args.source)
    keys = {description_key(c) for c in load_chunks(config.chunks_path) if needs_description(c)}
    rows = sorted((k, d) for k, d in descriptions.items() if k in keys)

    header = {
        "rdkit_commit": metadata.repository_commit,
        "model": args.model,
        "prompt": PROMPT,
        "descriptions": len(rows),
    }
    with OUT.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write((json.dumps(header) + "\n").encode("utf-8"))
        for key, description in rows:
            gz.write((json.dumps({"key": key, "description": description}) + "\n").encode("utf-8"))
    missing = len(keys) - len(rows)
    print(f"{len(rows):,} descriptions written to {OUT} ({missing:,} chunks without one)")


if __name__ == "__main__":
    main()
