"""Hybrid retrieval: FAISS semantic search plus BM25 keywords, then reranking."""

import math
import re
from collections import Counter

import faiss
import numpy as np

CANDIDATES = 10
RRF_K = 60
STOPWORDS = frozenset(
    "a an the is are was were be do does did of to in on at for and or how what when why "
    "which who it its i my by with that this can should much many".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words with a light plural trim, without the most common filler."""
    words = re.findall(r"\w+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


class BM25:
    """Okapi BM25 keyword scoring over a handful of chunks."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.counts = [Counter(tokenize(text)) for text in documents]
        lengths = [sum(count.values()) for count in self.counts]
        average = (sum(lengths) / len(lengths)) if lengths else 0
        self.norms = [k1 * (1 - b + b * length / average) if average else k1 for length in lengths]
        self.frequency = Counter(word for count in self.counts for word in count)
        self.k1 = k1

    def scores(self, question: str) -> np.ndarray:
        total = len(self.counts)
        result = np.zeros(total)
        for word in set(tokenize(question)):
            found = self.frequency.get(word)
            if not found:
                continue
            idf = math.log(1 + (total - found + 0.5) / (found + 0.5))
            for position, count in enumerate(self.counts):
                tf = count[word]
                result[position] += idf * tf * (self.k1 + 1) / (tf + self.norms[position])
        return result


class VectorStore:
    """An in-process index over the chunks of one video."""

    def __init__(self, embedder, reranker, chunks: list[dict], vectors: np.ndarray | None = None) -> None:
        if not chunks:
            raise ValueError("There is nothing to index.")
        self.embedder = embedder
        self.reranker = reranker
        self.chunks = chunks
        if vectors is None:
            vectors = embedder.encode([chunk["text"] for chunk in chunks])
        self.vectors = vectors
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.bm25 = BM25([chunk["text"] for chunk in chunks])

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the best chunks, each with its rerank ``score`` and cosine ``similarity``."""
        scores, positions = self.index.search(self.embedder.encode([question]), len(self.chunks))
        similarity = {int(p): float(s) for p, s in zip(positions[0], scores[0], strict=True)}
        keyword = self.bm25.scores(question)

        # Reciprocal rank fusion merges the two rankings without comparing their scales.
        fused: Counter = Counter()
        for rank, position in enumerate(similarity):
            fused[position] += 1 / (RRF_K + rank + 1)
        for rank, position in enumerate(np.argsort(-keyword, kind="stable")):
            if keyword[position] > 0:
                fused[int(position)] += 1 / (RRF_K + rank + 1)

        candidates = [position for position, _ in fused.most_common(max(CANDIDATES, top_k))]
        reranked = self.reranker.score(question, [self.chunks[p]["text"] for p in candidates])
        best = sorted(zip(reranked, candidates, strict=True), key=lambda pair: -pair[0])[:top_k]
        return [
            {**self.chunks[p], "score": score, "similarity": similarity[p]} for score, p in best
        ]
