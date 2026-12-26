import pytest

from conftest import segment
from src import generation
from src.generation import REFUSAL, generate_answer, is_overview, overview_answer, split_sentences

SEGMENTS = [segment(0, "Bees are insects."), segment(5, "The queen lays"), segment(10, "many eggs.")]


def evidence(score):
    return [{"start": 0.0, "end": 15.0, "text": "…", "segments": SEGMENTS, "score": score}]


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_sentences_are_rejoined_with_their_start_time():
    assert [(s["start"], s["text"]) for s in split_sentences(SEGMENTS)] == [
        (0.0, "Bees are insects."),
        (5.0, "The queen lays many eggs."),
    ]


def test_quotes_the_matching_sentence(reranker):
    answer = generate_answer("Who lays eggs?", evidence(5), reranker)
    assert not answer.refused
    assert answer.text == "“The queen lays many eggs.”"
    assert answer.start == 5.0


@pytest.mark.parametrize("items", [[], evidence(-9)])
def test_refuses_without_strong_evidence(items, reranker):
    answer = generate_answer("Capital of France?", items, reranker)
    assert answer.refused and answer.text == REFUSAL and answer.start is None


def test_weak_evidence_never_reaches_the_llm(monkeypatch, reranker):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", lambda *_: pytest.fail("LLM was called"))
    assert generate_answer("anything", evidence(-9), reranker).refused


def test_llm_refusal_is_recognised(monkeypatch, reranker):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", lambda *_: "NOT_IN_VIDEO")
    answer = generate_answer("eggs", evidence(5), reranker)
    assert answer.refused and answer.text == REFUSAL


def test_llm_failure_falls_back_to_a_quote_and_says_so(monkeypatch, reranker):
    def boom(*_):
        raise ConnectionError("offline")

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", boom)
    answer = generate_answer("eggs", evidence(5), reranker)
    assert not answer.refused and "ConnectionError" in answer.note


@pytest.mark.parametrize(
    "question", ["What is this video about?", "Summarize the lecture", "give me a summary", "What are the main points?"]
)
def test_whole_video_questions_are_recognised(question):
    assert is_overview(question)


@pytest.mark.parametrize("question", ["What is the video codec?", "Summarize what was said about drones"])
def test_specific_questions_are_not_overviews(question):
    assert not is_overview(question)


def test_overview_without_an_llm_quotes_the_opening_and_says_so():
    answer = overview_answer("summary", SEGMENTS)
    assert answer.text == "“Bees are insects. The queen lays many eggs.”"
    assert answer.start == 0.0 and "opens" in answer.note


def test_llm_answer_plays_from_the_moment_it_cites(monkeypatch, reranker):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", lambda *_: "Many eggs [00:00:05].")
    assert generate_answer("eggs", evidence(5), reranker).start == 5


def test_declined_summary_does_not_claim_there_is_no_llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", lambda *_: "NOT_IN_VIDEO")
    answer = generation.overview_answer("Summarise the video", SEGMENTS)
    assert "needs a language model" not in answer.note and "opens" in answer.note
