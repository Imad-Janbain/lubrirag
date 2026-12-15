"""Compare embedding models on the LubriRAG retrieval test set (hit@k, MRR), e.g. a general model vs ChEmbed.

Every model embeds the same passages (data/chunks.jsonl) and the same questions (data/eval.csv).
Search is exhaustive cosine similarity in memory (833 passages: no vector database needed),
so the only thing that changes between runs is the embedding model.

Usage (from the repo root):
    uv add --group bench "transformers>=4.44,<5" "sentence-transformers>=3.0,<5.2" einops   # one time
    huggingface-cli login                            # ChEmbed is gated: accept its terms on its HF page first
    uv run --group bench python scripts/compare_embeddings.py   # default models below
    python scripts/compare_embeddings.py --models nomic-ai/nomic-embed-text-v1.5 BASF-AI/ChEmbed-full --k 5

A model name starting with "ollama:" uses the app's own Ollama embeddings (e.g. ollama:nomic-embed-text).
ChEmbed is licensed CC BY-NC 4.0: fine for this personal benchmark, not for commercial use.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

DATA_DIR = Path("data")
DEFAULT_MODELS = ["nomic-ai/nomic-embed-text-v1.5", "BAAI/bge-m3", "BASF-AI/ChEmbed-full"]
NOMIC_PREFIXES = ("search_query: ", "search_document: ")


# ---------- data ----------


def load_data(data_dir: Path) -> tuple[list[dict], list[dict]]:
    with open(data_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    with open(data_dir / "eval.csv", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))
    return chunks, questions


# ---------- encoders ----------


class HFEncoder:
    """Any sentence-transformers model from Hugging Face (nomic and ChEmbed need trust_remote_code)."""

    def __init__(self, name: str, prefixes: tuple[str, str] | None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name, trust_remote_code=True)
        self.prefixes = prefixes

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        if self.prefixes:
            p = self.prefixes[0] if kind == "query" else self.prefixes[1]
            texts = [p + t for t in texts]
        return np.asarray(self.model.encode(texts, batch_size=16, show_progress_bar=kind == "doc"))


class OllamaEncoder:
    """The embeddings the app actually uses (lubrirag.index.embed, via Ollama)."""

    def __init__(self, name: str):
        import os

        os.environ["PROVIDER"] = "ollama"
        os.environ["OLLAMA_EMBED_MODEL"] = name
        from lubrirag.index import embed

        self.embed = embed

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 32):
            out += self.embed(texts[i : i + 32], "doc" if kind == "doc" else "query")
        return np.asarray(out)


def make_encoder(name: str, prefix_mode: str):
    if name.startswith("ollama:"):
        return OllamaEncoder(name.split(":", 1)[1])
    return HFEncoder(name, NOMIC_PREFIXES if prefix_mode == "nomic" else None)


# ---------- retrieval + metrics ----------


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cosine_scores(q_vecs: np.ndarray, d_vecs: np.ndarray) -> np.ndarray:
    return normalize(q_vecs) @ normalize(d_vecs).T


def bm25_scores(questions: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Classic BM25 keyword scores (questions x passages), no extra dependency."""
    tok = lambda t: re.findall(r"\w+", t.lower())  # noqa: E731
    d_toks = [tok(d) for d in docs]
    n, avgdl = len(docs), sum(map(len, d_toks)) / len(docs)
    df = Counter(w for t in d_toks for w in set(t))
    idf = {w: np.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    tfs = [Counter(t) for t in d_toks]
    out = np.zeros((len(questions), n))
    for i, q in enumerate(questions):
        for w in set(tok(q)):
            if w not in idf:
                continue
            for j, tf in enumerate(tfs):
                f = tf.get(w, 0)
                if f:
                    out[i, j] += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d_toks[j]) / avgdl))
    return out


def rrf(*score_mats: np.ndarray, c: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion: each method votes 1/(60 + rank) for every passage; votes are summed."""
    out = np.zeros_like(score_mats[0], dtype=float)
    for s in score_mats:
        ranks = np.argsort(np.argsort(-s, axis=1), axis=1) + 1
        out += 1.0 / (c + ranks)
    return out


def rank_of_expected(scores: np.ndarray, files: list[str], expected: list[str], k: int) -> list[int | None]:
    """For each question: rank (1..k) of the first passage from the expected article, or None if absent from top k."""
    ranks = []
    for row, exp in zip(scores, expected, strict=True):
        top_files = [files[i] for i in np.argsort(-row)[:k]]
        ranks.append(top_files.index(exp) + 1 if exp in top_files else None)
    return ranks


def metrics(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "hit_at_1": sum(r == 1 for r in ranks) / n,
        "hit_at_k": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def dense_scores(encoder, chunks: list[dict], questions: list[dict]) -> np.ndarray:
    d_vecs = encoder.encode([c["text"] for c in chunks], "doc")
    q_vecs = encoder.encode([q["question"] for q in questions], "query")
    return cosine_scores(q_vecs, d_vecs)


# ---------- main ----------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-hybrid", action="store_true", help="skip BM25 and the RRF fusions")
    args = ap.parse_args()

    chunks, questions = load_data(DATA_DIR)
    print(f"{len(chunks)} passages, {len(questions)} questions, k={args.k}\n")

    files, expected = [c["file"] for c in chunks], [q["expected_file"] for q in questions]
    runs, dense = [], {}  # runs: (label, metrics, ranks); dense: label -> score matrix

    def add_run(label: str, scores: np.ndarray) -> None:
        ranks = rank_of_expected(scores, files, expected, args.k)
        m = metrics(ranks)
        runs.append((label, m, ranks))
        print(f"    {label}: hit@1={m['hit_at_1']:.2f}  hit@{args.k}={m['hit_at_k']:.2f}  MRR={m['mrr']:.2f}\n")

    for name in args.models:
        # nomic-style models expect task prefixes; for other HF models we test with and without them
        if name.startswith("ollama:"):
            modes = ["none"]
        elif "chembed" in name.lower():  # nomic-based, prefixes not documented: try both
            modes = ["nomic", "none"]
        elif "nomic" in name:
            modes = ["nomic"]
        else:  # e.g. BAAI/bge-m3, mixedbread-ai/mxbai-embed-large-v1
            modes = ["none"]
        for mode in modes:
            label = name if len(modes) == 1 else f"{name} [prefix={mode}]"
            print(f"--> {label}")
            try:
                encoder = make_encoder(name, mode)
            except Exception as e:  # e.g. gated repo not yet approved, no internet
                print(f"    SKIPPED: cannot load {name} ({type(e).__name__}). Gated? Ask access on its HF page.\n")
                break
            dense[label] = dense_scores(encoder, chunks, questions)
            add_run(label, dense[label])

    if not args.no_hybrid and dense:
        print("--> hybrid search: BM25 keywords + vectors, fused with RRF")
        bm25 = bm25_scores([q["question"] for q in questions], [c["text"] for c in chunks])
        add_run("BM25 (keywords only)", bm25)
        for label, sc in dense.items():
            add_run(f"{label.split('/')[-1]} + BM25 (RRF)", rrf(sc, bm25))
        if len(dense) >= 2:
            labels = list(dense)[:2]
            add_run(" + ".join(x.split("/")[-1] for x in labels) + " (RRF)", rrf(*(dense[x] for x in labels)))

    print("=" * 78)
    print(f"{'model':48s} {'hit@1':>7s} {'hit@' + str(args.k):>7s} {'MRR':>7s}")
    for label, m, _ in runs:
        print(f"{label[:48]:48s} {m['hit_at_1']:7.2f} {m['hit_at_k']:7.2f} {m['mrr']:7.2f}")

    print("\nQuestions where the models disagree (rank of the right article, '-' = missed):")
    for i, q in enumerate(questions):
        ranks = [r[i] for _, _, r in runs]
        if len(set(ranks)) > 1:
            cells = "  ".join(f"{(str(r) if r else '-'):>2s}" for r in ranks)
            print(f"  {cells}   {q['question'][:70]}")

    if not args.no_mlflow:
        import mlflow

        mlflow.set_experiment("lubrirag-embedding-comparison")
        for label, m, _ in runs:
            with mlflow.start_run(run_name=label):
                mlflow.log_params(
                    {"embed_model": label, "k": args.k, "n_questions": len(questions), "n_passages": len(chunks)}
                )
                mlflow.log_metrics(m)
        print("\nLogged to MLflow (experiment 'lubrirag-embedding-comparison'): run `mlflow ui` to compare.")


if __name__ == "__main__":
    main()
