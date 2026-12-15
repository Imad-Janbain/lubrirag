import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "compare_embeddings", Path(__file__).parents[1] / "scripts" / "compare_embeddings.py"
)
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)


def test_rank_of_expected_and_metrics():
    # 3 passages: a.pdf, b.pdf, c.pdf on orthogonal directions
    d = np.eye(3)
    files = ["a.pdf", "b.pdf", "c.pdf"]
    q = np.array(
        [
            [1.0, 0.1, 0.0],  # closest to a -> rank 1
            [0.9, 0.5, 0.0],  # a first, b second -> rank 2 for b
            [1.0, 0.0, 0.0],  # expects c, which is last -> missed with k=2
        ]
    )
    ranks = ce.rank_of_expected(ce.cosine_scores(q, d), files, ["a.pdf", "b.pdf", "c.pdf"], k=2)
    assert ranks == [1, 2, None]
    m = ce.metrics(ranks)
    assert m["hit_at_1"] == 1 / 3
    assert m["hit_at_k"] == 2 / 3
    assert abs(m["mrr"] - (1 + 0.5) / 3) < 1e-9


def test_bm25_prefers_exact_terms():
    docs = ["ZDDP forms a tribofilm", "MoDTC lowers friction", "viscosity index improver"]
    s = ce.bm25_scores(["MoDTC friction"], docs)
    assert s.argmax() == 1


def test_rrf_combines_two_rankings():
    a = np.array([[3.0, 2.0, 1.0]])  # ranks passages 0,1,2
    b = np.array([[1.0, 3.0, 2.0]])  # ranks passages 1,2,0
    fused = ce.rrf(a, b)
    assert fused.argmax() == 1  # passage 1 is 2nd and 1st -> best overall
