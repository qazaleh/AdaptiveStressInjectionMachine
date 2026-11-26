"""TF-IDF (word uni+bigram) cosine similarity with scipy sparse matrices, near-duplicate pairs and union-find
clustering. No sklearn dependency (not installed in the frozen V1 environment)."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from scipy import sparse


def _feats(text: str, strip_words: frozenset = frozenset()) -> list[str]:
    w = [x for x in re.findall(r"[a-z0-9']+", text.lower()) if x not in strip_words]
    return w + [a + " " + b for a, b in zip(w, w[1:])]


def tfidf(texts: list[str], strip_words: frozenset = frozenset()) -> sparse.csr_matrix:
    docs = [Counter(_feats(t, strip_words)) for t in texts]
    vocab: dict[str, int] = {}
    df = Counter()
    for d in docs:
        df.update(d.keys())
        for k in d:
            if k not in vocab:
                vocab[k] = len(vocab)
    n = len(docs)
    rows, cols, vals = [], [], []
    for i, d in enumerate(docs):
        for k, c in d.items():
            rows.append(i)
            cols.append(vocab[k])
            vals.append((1 + math.log(c)) * (math.log((1 + n) / (1 + df[k])) + 1))
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, max(len(vocab), 1)), dtype=np.float64)
    norms = np.sqrt(X.multiply(X).sum(axis=1)).A1
    norms[norms == 0] = 1.0
    return sparse.diags(1 / norms) @ X


def near_pairs(X: sparse.csr_matrix, threshold: float, chunk: int = 2000, groups: np.ndarray | None = None):
    """Yield (i, j, cos) with i < j and cos >= threshold. If `groups` is given, only pairs within the same group."""
    n = X.shape[0]
    XT = X.T.tocsc()
    for s in range(0, n, chunk):
        S = (X[s:s + chunk] @ XT).tocoo()
        for i, j, v in zip(S.row, S.col, S.data):
            gi = s + i
            if gi < j and v >= threshold and (groups is None or groups[gi] == groups[j]):
                yield int(gi), int(j), float(v)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)
