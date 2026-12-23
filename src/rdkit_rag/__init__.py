"""rdkit-rag: local search and question answering over the RDKit source.

Pseudocode:

    index:  scanner -> chunker -> descriptions -> embeddings -> store + keyword
    search: retriever (embeddings + keyword + linking), directly or via server
    ask:    answering (search, then ollama_client, then citations)
    eval:   evaluation (search every question, score the ranks)
    the commands themselves are in cli.py
"""
