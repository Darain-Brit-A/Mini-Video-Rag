"""Measure retrieval and refusal quality on the labeled lectures.

Usage: python eval/run_eval.py
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src.chunking import build_chunks  # noqa: E402
from src.embeddings import EmbeddingModel, Reranker  # noqa: E402
from src.generation import DEFAULT_THRESHOLD, generate_answer  # noqa: E402
from src.retrieval import VectorStore  # noqa: E402


def evaluate(split: str, embedder, reranker) -> dict:
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))[split]
    transcript = json.loads((HERE / f"transcript_{split}.json").read_text(encoding="utf-8"))
    store = VectorStore(embedder, reranker, build_chunks(transcript))

    ranks, answered, quoted = [], 0, 0
    for question, pattern in questions["answerable"]:
        found = re.compile(pattern, re.IGNORECASE)
        evidence = store.search(question, top_k=len(store.chunks))
        ranks.append(next((i for i, item in enumerate(evidence, 1) if found.search(item["text"])), None))
        answer = generate_answer(question, evidence[:3], reranker, use_llm=False)
        answered += not answer.refused
        quoted += bool(found.search(answer.text))
    refused = sum(
        generate_answer(question, store.search(question), reranker, use_llm=False).refused
        for question in questions["unanswerable"]
    )

    total = len(ranks)
    return {
        "Recall@1": sum(rank == 1 for rank in ranks) / total,
        "Recall@3": sum(bool(rank and rank <= 3) for rank in ranks) / total,
        "MRR": sum(1 / rank for rank in ranks if rank) / total,
        "Answerable questions answered": answered / total,
        "Quoted sentence contains the answer": quoted / total,
        "Unanswerable questions refused": refused / len(questions["unanswerable"]),
    }


def main() -> None:
    embedder, reranker = EmbeddingModel(), Reranker()
    dev, test, holdout = (evaluate(split, embedder, reranker) for split in ("dev", "test", "holdout"))
    print(f"Refusal threshold: {DEFAULT_THRESHOLD}\n")
    print("| Metric | Dev | Test | Holdout |\n|---|---|---|---|")
    for name in dev:
        print(f"| {name} | {dev[name]:.0%} | {test[name]:.0%} | {holdout[name]:.0%} |")


if __name__ == "__main__":
    main()
