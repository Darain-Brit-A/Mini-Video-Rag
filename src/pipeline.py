"""Index a video once and reopen it later from the on-disk library."""

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .chunking import MAX_WORDS, OVERLAP_SEGMENTS, build_chunks
from .retrieval import VectorStore
from .transcription import extract_audio, transcribe_audio
from .utils import LIBRARY_DIR

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".webm")


@dataclass
class VideoIndex:
    name: str
    language: str
    video_path: Path
    transcript: list[dict]
    store: VectorStore


def video_id_for(data: bytes) -> str:
    """Identify a video by content, so renames reuse the index and name clashes do not collide."""
    return hashlib.sha256(data).hexdigest()[:16]


def list_videos(library: Path = LIBRARY_DIR) -> list[dict]:
    """Metadata for every fully indexed video, newest first."""
    videos = []
    for meta_path in library.glob("*/meta.json"):
        try:
            videos.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(videos, key=lambda meta: meta.get("created", ""), reverse=True)


def index_video(
    data: bytes,
    name: str,
    embedder,
    whisper_model: str = "small",
    on_progress: Callable[[str, float], None] = lambda stage, fraction: None,
    library: Path = LIBRARY_DIR,
) -> str:
    """Transcribe and embed a video, returning its library id."""
    suffix = Path(name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix or 'none'}")
    video_id = video_id_for(data)
    if any(m["id"] == video_id and m.get("whisper_model") == whisper_model for m in list_videos(library)):
        return video_id

    library.mkdir(parents=True, exist_ok=True)
    # Build in a scratch folder so a failed run never leaves a half-indexed video behind.
    with tempfile.TemporaryDirectory(dir=library, prefix=".building-") as scratch:
        folder = Path(scratch) / video_id
        folder.mkdir()
        video_path = folder / f"video{suffix}"
        video_path.write_bytes(data)

        on_progress("Extracting audio", 0.02)
        audio_path = extract_audio(video_path, Path(scratch) / "audio.wav")
        on_progress("Transcribing speech (first run downloads the model)", 0.05)
        transcript, language = transcribe_audio(
            audio_path,
            whisper_model,
            lambda done: on_progress("Transcribing speech", 0.05 + 0.85 * done),
        )
        if not transcript:
            raise RuntimeError("No speech was detected. Try a video with a clear voice track.")

        on_progress("Embedding chunks", 0.92)
        chunks = build_chunks(transcript)
        np.save(folder / "vectors.npy", embedder.encode([chunk["text"] for chunk in chunks]))
        meta = {
            "id": video_id,
            "name": Path(name).name,
            "video_file": video_path.name,
            "language": language,
            "whisper_model": whisper_model,
            "created": datetime.now(timezone.utc).isoformat(),
            "embedding_model": embedder.model_name,
            "chunking": [MAX_WORDS, OVERLAP_SEGMENTS],
        }
        (folder / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        shutil.rmtree(library / video_id, ignore_errors=True)
        folder.replace(library / video_id)
    on_progress("Ready", 1.0)
    return video_id


def open_video(video_id: str, embedder, reranker, library: Path = LIBRARY_DIR) -> VideoIndex:
    """Load an indexed video, re-embedding if the model or chunking settings changed."""
    folder = library / video_id
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    transcript = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    chunks = build_chunks(transcript)
    vectors = None
    if meta.get("embedding_model") == embedder.model_name and meta.get("chunking") == [MAX_WORDS, OVERLAP_SEGMENTS]:
        vectors = np.load(folder / "vectors.npy")
    store = VectorStore(embedder, reranker, chunks, vectors)
    return VideoIndex(meta["name"], meta["language"], folder / meta["video_file"], transcript, store)


def delete_video(video_id: str, library: Path = LIBRARY_DIR) -> None:
    if any(meta["id"] == video_id for meta in list_videos(library)):
        shutil.rmtree(library / video_id)
