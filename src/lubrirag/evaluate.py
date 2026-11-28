"""Step 5 - Evaluate retrieval (hit@k, MRR) on a hand-written question set and log to MLflow."""

import csv

import mlflow

from lubrirag.config import CHAT_MODEL, DATA_DIR, EMBED_MODEL, PROVIDER
from lubrirag.rag import retrieve


def retrieval_metrics(expected: list[str], retrieved: list[list[str]]) -> dict[str, float]:
    """hit@k = share of questions whose expected file is retrieved; MRR = mean 1/rank."""
    hits, rr = 0, 0.0
    for exp, files in zip(expected, retrieved, strict=True):
        if exp in files:
            hits += 1
            rr += 1 / (files.index(exp) + 1)
    n = len(expected)
    return {"hit_at_k": hits / n, "mrr": rr / n}


def main(k: int = 5, chunk_size: int = 1000) -> None:
    with open(DATA_DIR / "eval.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    retrieved = []
    for r in rows:
        files = [h["file"] for h in retrieve(r["question"], k=k)]
        retrieved.append(files)
        if r["expected_file"] not in files:
            print("MISSED:", r["question"])
    metrics = retrieval_metrics([r["expected_file"] for r in rows], retrieved)
    print(f"{PROVIDER} - hit@{k} = {metrics['hit_at_k']:.2f}   MRR = {metrics['mrr']:.2f}   (n={len(rows)})")

    mlflow.set_experiment("lubrirag-retrieval")
    with mlflow.start_run(run_name=f"{PROVIDER}-{EMBED_MODEL}-c{chunk_size}"):
        mlflow.log_params({"provider": PROVIDER, "embed_model": EMBED_MODEL, "chat_model": CHAT_MODEL,
                           "k": k, "chunk_size": chunk_size, "n_questions": len(rows)})
        mlflow.log_metrics(metrics)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=1000, help="chunk size used at ingestion (logged)")
    args = parser.parse_args()
    main(args.k, args.chunk_size)
