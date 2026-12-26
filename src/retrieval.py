"""Hybrid retrieval: FAISS semantic search plus BM25 keywords, then reranking."""

import math
import re
from collections import Counter
from difflib import get_close_matches

import faiss
import numpy as np

CANDIDATES = 10
RRF_K = 60
# How alike two names must be (difflib ratio) to count as the same one spelled differently.
SPELLING_CUTOFF = 0.72
BRITISH_TO_AMERICAN = (
    ("tyre", "tire"), ("mould", "mold"), ("colour", "color"), ("flavour", "flavor"), ("behaviour", "behavior"),
    ("neighbour", "neighbor"), ("labour", "labor"), ("isation", "ization"), ("ise", "ize"), ("yse", "yze"),
    ("metre", "meter"), ("litre", "liter"), ("centre", "center"), ("fibre", "fiber"), ("lled", "led"),
    ("lling", "ling"), ("aemia", "emia"), ("grey", "gray"),
)
STOPWORDS = frozenset(
    "a an the is are was were be do does did of to in on at for and or how what when why "
    "which who it its i my by with that this can should much many".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words with a light plural trim, without the most common filler."""
    words = re.findall(r"\w+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def match_spelling(question: str, vocabulary: set[str]) -> str:
    """Respell words the way the transcript spells them.

    Speech recognition writes names by ear and prefers American spelling, so
    "Seeley" may be stored as "Sealy" and "tyre" as "tire", which the reranker
    treats as different words. Only two safe cases are changed: British spellings,
    and capitalised names. Fuzzy matching every word turned "rice" into "ride".
    """

    def respell(match: re.Match) -> str:
        original = match.group()
        word = original.lower()
        if len(word) < 4 or word in STOPWORDS or word in vocabulary:
            return original
        for british, american in BRITISH_TO_AMERICAN:
            if word.replace(british, american) in vocabulary:
                return word.replace(british, american)
        if original[0].isupper() and match.start() > 0:  # a name, not the first word
            names = sorted(other for other in vocabulary if other[0] == word[0])
            close = get_close_matches(word, names, n=1, cutoff=SPELLING_CUTOFF)
            if close:
                return close[0]
        return original

    return re.sub(r"[^\W\d_]+", respell, question)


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
        self.vocabulary = {word for chunk in chunks for word in re.findall(r"[^\W\d_]+", chunk["text"].lower())}

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the best chunks, each with its rerank ``score`` and cosine ``similarity``.

        ``query`` is the wording that scored best: the question, or its respelling.
        """
        respelled = match_spelling(question, self.vocabulary)
        scores, positions = self.index.search(self.embedder.encode([respelled]), len(self.chunks))
        similarity = {int(p): float(s) for p, s in zip(positions[0], scores[0], strict=True)}
        keyword = self.bm25.scores(respelled)

        # Reciprocal rank fusion merges the two rankings without comparing their scales.
        fused: Counter = Counter()
        for rank, position in enumerate(similarity):
            fused[position] += 1 / (RRF_K + rank + 1)
        for rank, position in enumerate(np.argsort(-keyword, kind="stable")):
            if keyword[position] > 0:
                fused[int(position)] += 1 / (RRF_K + rank + 1)

        candidates = [position for position, _ in fused.most_common(max(CANDIDATES, top_k))]
        passages = [self.chunks[p]["text"] for p in candidates]
        query, reranked = question, self.reranker.score(question, passages)
        if respelled != question:
            # Keep whichever wording matches better, so a wrong guess cannot lower a score.
            retry = self.reranker.score(respelled, passages)
            if max(retry) > max(reranked):
                query, reranked = respelled, retry
        best = sorted(zip(reranked, candidates, strict=True), key=lambda pair: -pair[0])[:top_k]
        return [
            {**self.chunks[p], "score": score, "similarity": similarity[p], "query": query} for score, p in best
        ]
