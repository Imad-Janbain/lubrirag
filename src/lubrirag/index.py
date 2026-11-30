"""Step 3 - Embed the chunks and store them in a local Chroma vector database."""

import json
import sys
import time
from pathlib import Path

import chromadb

from lubrirag.config import CHROMA_DIR, DATA_DIR, EMBED_MODEL, PROVIDER, client

BATCH_SIZE = 32


def embed(texts: list[str], kind: str) -> list[list[float]]:
    """Embed texts. kind='doc' for passages, 'query' for questions."""
    if EMBED_MODEL.startswith("nomic"):  # nomic-embed-text expects task prefixes
        prefix = "search_document: " if kind == "doc" else "search_query: "
        texts = [prefix + t for t in texts]
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts, encoding_format="float")
    return [d.embedding for d in resp.data]


def get_collection():
    """One collection per embedding model: vectors from different models are not comparable."""
    db = chromadb.PersistentClient(path=str(CHROMA_DIR))
    name = f"lubri_{PROVIDER}_{EMBED_MODEL}".replace(":", "-").replace("/", "-")
    return db.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def load_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index(chunks: list[dict], progress=lambda done, total: print(f"indexed {done}/{total}")) -> int:
    col = get_collection()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        col.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embed([c["text"] for c in batch], "doc"),
            metadatas=[{k: c[k] for k in ("file", "title", "doi", "page")} for c in batch],
        )
        progress(min(i + BATCH_SIZE, len(chunks)), len(chunks))
        if PROVIDER == "mistral":
            time.sleep(1.2)  # free tier: about one request per second
    return col.count()


def ensure_index() -> int:
    """Build the index only if it is empty (used at container start-up)."""
    col = get_collection()
    if col.count() == 0:
        print(f"Building the vector index ({EMBED_MODEL}), first launch only...", flush=True)
        build_index(load_chunks(DATA_DIR / "chunks.jsonl"))
    return col.count()


if __name__ == "__main__":
    if "--if-empty" in sys.argv:
        total = ensure_index()
    else:
        total = build_index(load_chunks(DATA_DIR / "chunks.jsonl"))
    print(f"Collection ready: {total} passages ({PROVIDER} / {EMBED_MODEL})")
