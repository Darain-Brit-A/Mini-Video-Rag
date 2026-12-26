import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import tokenize  # noqa: E402


class FakeEmbedder:
    """Bag-of-words hashing: deterministic, offline, and similar for shared words."""

    model_name = "fake"

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in tokenize(text):
                vectors[row, sum(word.encode()) % 64] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


class FakeReranker:
    """Score is the number of shared words, or -10 when nothing matches."""

    def score(self, question, passages):
        words = set(tokenize(question))
        return [float(len(words & set(tokenize(text))) or -10) for text in passages]


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def reranker():
    return FakeReranker()


def segment(start, text):
    return {"start": float(start), "end": float(start + 5), "text": text}
