"""Hybrid search: FAISS for meaning, BM25 for exact words, merged by rank.

Vectors alone are weak on codes and table keys ("SOP-SEC-014", "G7, Tier 2").
BM25 alone misses paraphrases. Reciprocal rank fusion needs no score tuning.
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

if sys.platform == "darwin":
    # On macOS, faiss and torch each ship an OpenMP library. Loading both aborts
    # the process unless this is set before the first import.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np

faiss.omp_set_num_threads(1)  # avoids the same clash at search time, and is fast enough here

STOPWORDS = set(
    "a an and any are as at be by can do does did for from get has have how i if in is it its me my of on or our "
    "should so tell that the their them there these they this to us was we what when where which who why will with "
    "would you your".split()
)
CANDIDATES = 30
RRF_K = 60


def tokenize(text: str) -> list[str]:
    out = []
    for word in re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower()):
        parts = [word, *word.split("-")] if "-" in word else [word]
        for t in parts:
            if t in STOPWORDS or (len(t) == 1 and t.isascii() and t.isalpha()):
                continue
            if len(t) > 4 and t.endswith("ies"):
                t = t[:-3] + "y"
            elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
                t = t[:-1]
            out.append(t)
    return out


def title_of(file_name: str) -> str:
    return re.sub(r"[_\s]+", " ", re.sub(r"\.(pdf|docx|txt|md)$", "", file_name, flags=re.I)).strip()


def index_text(file_name: str, text: str) -> str:
    """The document title goes in front, so that a lone table row or a short
    clause still says which document it belongs to."""
    return f"{title_of(file_name)}\n{text}"


@dataclass
class Hit:
    chunk: dict
    score: float  # fused rank score, only good for ordering
    dense: float = 0.0  # cosine similarity
    matched: set[str] = field(default_factory=set)  # query words found in the chunk


class HybridIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._faiss = None
        if chunks:
            matrix = np.vstack([np.frombuffer(c.pop("vector"), dtype="float32") for c in chunks])
            self._faiss = faiss.IndexFlatIP(matrix.shape[1])
            self._faiss.add(matrix)
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._lengths = []
        for i, c in enumerate(chunks):
            terms = tokenize(index_text(c["file_name"], c["text"]))
            self._lengths.append(len(terms))
            for t, n in Counter(terms).items():
                self._postings[t][i] = n
        self._avg = (sum(self._lengths) / len(chunks)) if chunks else 0.0

    def search(self, query: str, vector: np.ndarray, allowed: list[int], k: int) -> list[Hit]:
        if not allowed:
            return []
        selector = faiss.IDSelectorBatch(np.asarray(allowed, dtype="int64"))
        n = min(CANDIDATES, len(allowed))
        scores, ids = self._faiss.search(
            vector.reshape(1, -1), n, params=faiss.SearchParameters(sel=selector)
        )
        dense = [int(i) for i in ids[0] if i >= 0]
        lexical = self._bm25(query, set(allowed))[:CANDIDATES]
        fused: dict[int, float] = defaultdict(float)
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (RRF_K + rank + 1)
        terms = set(tokenize(query))
        top = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [
            Hit(
                self.chunks[i], fused[i],
                dense=float(np.dot(self._faiss.reconstruct(i), vector)),
                matched={t for t in terms if i in self._postings.get(t, {})},
            )
            for i in top
        ]

    def _bm25(self, query: str, allowed: set[int], k1: float = 1.5, b: float = 0.75) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self.chunks)
        for t in set(tokenize(query)):
            postings = self._postings.get(t, {})
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings.items():
                if i in allowed:
                    norm = k1 * (1 - b + b * self._lengths[i] / self._avg)
                    scores[i] += idf * tf * (k1 + 1) / (tf + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))
