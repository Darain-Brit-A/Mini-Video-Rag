"""Local models: a sentence embedder for recall and a cross-encoder for precision."""

import os

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class EmbeddingModel:
    """Lazy-load MiniLM so the app starts quickly."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Normalize vectors so FAISS inner product is cosine similarity."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")


class Reranker:
    """Score (question, passage) pairs jointly; higher means more relevant."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("RERANKER_MODEL") or DEFAULT_RERANKER_MODEL
        self._model = None

    def score(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return [float(value) for value in self._model.predict([(question, text) for text in passages])]
