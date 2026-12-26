"""Audio extraction and timestamp-preserving Whisper transcription."""

import shutil
import subprocess
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path


def find_ffmpeg() -> str:
    """Prefer a system FFmpeg, otherwise use the binary bundled with imageio-ffmpeg."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:
        raise RuntimeError(
            "FFmpeg is unavailable. Install FFmpeg or run `pip install -r requirements.txt`."
        ) from error


def extract_audio(video_path: Path, audio_path: Path) -> Path:
    """Extract mono 16 kHz WAV audio, the format Whisper handles well."""
    result = subprocess.run(
        [find_ffmpeg(), "-y", "-nostdin", "-i", str(video_path), "-vn",
         "-ac", "1", "-ar", "16000", "-f", "wav", str(audio_path)],
        capture_output=True,
    )
    if result.returncode != 0:
        details = result.stderr.decode("utf-8", errors="ignore")
        if "does not contain any stream" in details:
            raise RuntimeError("This file has no audio track.")
        raise RuntimeError("FFmpeg could not read this file. Is it a valid video?")
    return audio_path


@lru_cache(maxsize=1)
def _load_whisper(model_name: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    on_progress: Callable[[float], None] | None = None,
) -> tuple[list[dict], str]:
    """Transcribe audio into timestamped segments and report the detected language."""
    segments, info = _load_whisper(model_name).transcribe(str(audio_path), vad_filter=True)
    transcript = []
    for segment in segments:  # a generator: transcription happens while iterating
        text = segment.text.strip()
        if text:
            transcript.append(
                {"start": round(float(segment.start), 2), "end": round(float(segment.end), 2), "text": text}
            )
        if on_progress and info.duration:
            on_progress(min(1.0, segment.end / info.duration))
    return transcript, info.language
