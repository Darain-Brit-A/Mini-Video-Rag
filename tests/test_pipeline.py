import pytest

from conftest import segment
from src import pipeline
from src.utils import to_srt


@pytest.fixture
def fake_media(monkeypatch):
    calls = []

    def transcribe(*_):
        calls.append(1)
        return [segment(0, "The queen lays eggs.")], "en"

    monkeypatch.setattr(pipeline, "extract_audio", lambda video, audio: audio)
    monkeypatch.setattr(pipeline, "transcribe_audio", transcribe)
    return calls


def test_index_reopen_and_delete(tmp_path, fake_media, embedder, reranker):
    video_id = pipeline.index_video(b"data", "talk.MP4", embedder, library=tmp_path)
    assert pipeline.index_video(b"data", "renamed.mp4", embedder, library=tmp_path) == video_id
    assert len(fake_media) == 1  # the same content is transcribed only once

    video = pipeline.open_video(video_id, embedder, reranker, library=tmp_path)
    assert video.name == "talk.MP4" and video.video_path.read_bytes() == b"data"
    assert video.store.search("eggs")[0]["text"] == "The queen lays eggs."

    pipeline.delete_video(video_id, library=tmp_path)
    assert pipeline.list_videos(tmp_path) == []


def test_path_in_file_name_cannot_escape_the_library(tmp_path, fake_media, embedder):
    video_id = pipeline.index_video(b"data", "../../evil.mp4", embedder, library=tmp_path / "lib")
    assert (tmp_path / "lib" / video_id / "video.mp4").exists()
    assert pipeline.list_videos(tmp_path / "lib")[0]["name"] == "evil.mp4"


def test_failed_indexing_leaves_nothing_behind(tmp_path, monkeypatch, fake_media, embedder):
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda *_: ([], "en"))
    with pytest.raises(RuntimeError, match="No speech"):
        pipeline.index_video(b"data", "silent.mp4", embedder, library=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_unsupported_suffix_is_rejected(tmp_path, embedder):
    with pytest.raises(ValueError):
        pipeline.index_video(b"data", "notes.txt", embedder, library=tmp_path)


def test_srt_timestamps():
    assert to_srt([{"start": 3661.5, "end": 3662.0, "text": "hi"}]) == "1\n01:01:01,500 --> 01:01:02,000\nhi\n"


def test_choosing_another_whisper_model_transcribes_again(tmp_path, fake_media, embedder):
    first = pipeline.index_video(b"data", "talk.mp4", embedder, "small", library=tmp_path)
    assert pipeline.index_video(b"data", "talk.mp4", embedder, "medium", library=tmp_path) == first
    pipeline.index_video(b"data", "talk.mp4", embedder, "medium", library=tmp_path)
    assert len(fake_media) == 2
    assert pipeline.list_videos(tmp_path)[0]["whisper_model"] == "medium"
