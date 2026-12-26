import pytest

from conftest import segment
from src.chunking import build_chunks
from src.retrieval import BM25, VectorStore, match_spelling, tokenize

TEXTS = ["The queen lays eggs in spring.", "Drones leave the hive in autumn.", "Honey is made from nectar."]


@pytest.fixture
def store(embedder, reranker):
    chunks = build_chunks([segment(i * 5, text) for i, text in enumerate(TEXTS)], max_words=8, overlap_segments=0)
    return VectorStore(embedder, reranker, chunks)


def test_tokenize_drops_filler_and_plurals():
    assert tokenize("What are the eggs?") == ["egg"]


def test_bm25_favours_the_document_with_the_keyword():
    scores = BM25(TEXTS).scores("nectar")
    assert scores.argmax() == 2 and scores[0] == 0


def test_search_ranks_the_matching_chunk_first(store):
    results = store.search("When do drones leave?", top_k=2)
    assert len(results) == 2
    assert results[0]["text"].startswith("Drones")
    assert results[0]["score"] >= results[1]["score"]
    assert -1.0001 <= results[0]["similarity"] <= 1.0001


def test_top_k_larger_than_index_is_fine(store):
    assert len(store.search("honey", top_k=50)) == 3


def test_empty_index_is_rejected(embedder, reranker):
    with pytest.raises(ValueError):
        VectorStore(embedder, reranker, [])


def test_names_and_british_spellings_are_matched_to_the_transcript():
    vocabulary = {"thomas", "sealy", "tires", "ride", "most", "colonized"}
    assert match_spelling("Who is Thomas Seeley?", vocabulary) == "Who is Thomas sealy?"
    assert match_spelling("Which tyres were colonised?", vocabulary) == "Which tires were colonized?"


@pytest.mark.parametrize("question", ["How do I cook rice?", "What does it cost?", "Capital of France?"])
def test_ordinary_words_are_left_alone(question):
    assert match_spelling(question, {"ride", "most"}) == question
