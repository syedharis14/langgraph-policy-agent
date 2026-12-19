"""Search by dense vectors, BM25, or both merged with reciprocal rank fusion.

Dense is the default because it scored best in evals/results/retrieval.md.
"""

import re
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import Chunk

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RRF_K = 60  # standard constant from the original RRF paper

Mode = Literal["hybrid", "bm25", "dense"]
# (texts, is_query) -> one row per text
Embedder = Callable[[Sequence[str], bool], np.ndarray]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fastembed_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    """Local ONNX embeddings, so retrieval needs no API key."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)

    def embed(texts: Sequence[str], is_query: bool) -> np.ndarray:
        vectors = model.query_embed(texts) if is_query else model.embed(texts)
        return np.array(list(vectors))

    return embed


class Retriever:
    def __init__(self, chunks: Sequence[Chunk], embed: Embedder):
        self.chunks = list(chunks)
        self._embed = embed
        self._bm25 = BM25Okapi([tokenize(c.search_text) for c in self.chunks])
        self._vectors = _normalize(embed([c.search_text for c in self.chunks], False))

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        include_superseded: bool = False,
        mode: Mode = "dense",
    ) -> list[Chunk]:
        allowed = [
            i for i, c in enumerate(self.chunks) if include_superseded or c.status == "current"
        ]
        scores = []
        if mode in ("hybrid", "bm25"):
            scores.append(self._bm25.get_scores(tokenize(query)))
        if mode in ("hybrid", "dense"):
            scores.append(self._vectors @ _normalize(self._embed([query], True))[0])

        fused: dict[int, float] = dict.fromkeys(allowed, 0.0)
        for s in scores:
            for rank, i in enumerate(sorted(allowed, key=lambda i: -s[i])):
                fused[i] += 1 / (RRF_K + rank + 1)
        best = sorted(allowed, key=lambda i: -fused[i])[:k]
        return [self.chunks[i] for i in best]


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)
