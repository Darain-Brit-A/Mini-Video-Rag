"""Drive the real dashboard script, with the models and the library replaced by fakes."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import segment
from src import embeddings, generation, pipeline
from src.chunking import build_chunks
from src.retrieval import VectorStore

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TRANSCRIPT = [segment(0, "The queen lays eggs.")]


@pytest.fixture
def app(monkeypatch, tmp_path, embedder, reranker):
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"not really a video")
    video = pipeline.VideoIndex(
        "talk", "en", video_path, TRANSCRIPT, VectorStore(embedder, reranker, build_chunks(TRANSCRIPT))
    )
    monkeypatch.setattr(embeddings, "EmbeddingModel", lambda: embedder)
    monkeypatch.setattr(embeddings, "Reranker", lambda: reranker)
    monkeypatch.setattr(pipeline, "list_videos", lambda: [{"id": "abc", "name": "talk.mp4"}])
    monkeypatch.setattr(pipeline, "open_video", lambda *_: video)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    test = AppTest.from_file(APP, default_timeout=30)
    test.run()
    # load_dotenv may have restored a key from a developer's .env file.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return test


def ask(app, question):
    app.text_input[-1].input(question)
    next(button for button in app.button if button.label == "Ask").click()
    app.run()
    assert not app.exception and not app.error
    return app


def html_blocks(app):
    return [element.proto.body for element in app.get("html")]


def test_asking_shows_the_quoted_sentence(app):
    ask(app, "Who lays eggs?")
    assert any("The queen lays eggs." in body and "answer" in body for body in html_blocks(app))


def test_model_output_is_never_rendered_as_markdown(app, monkeypatch):
    reply = "Eggs.\n\n![x](http://attacker.example/leak)"
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generation, "_ask_llm", lambda *_: reply)
    app.run()
    app.toggle[0].set_value(True)
    ask(app, "Who lays eggs?")

    assert any("attacker.example" in body for body in html_blocks(app))
    assert not any("attacker.example" in element.value for element in app.markdown)
