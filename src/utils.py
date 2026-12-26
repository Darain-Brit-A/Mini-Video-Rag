"""Small shared helpers used by the Mini Video RAG pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIBRARY_DIR = PROJECT_ROOT / "data" / "library"


def format_timestamp(seconds: float) -> str:
    """Turn seconds into a readable HH:MM:SS timestamp."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def to_srt(segments: list[dict]) -> str:
    """Render transcript segments as a SubRip subtitle file."""

    def stamp(value: float) -> str:
        millis = max(0, round(value * 1000))
        return f"{format_timestamp(millis // 1000)},{millis % 1000:03d}"

    return "\n".join(
        f"{number}\n{stamp(item['start'])} --> {stamp(item['end'])}\n{item['text']}\n"
        for number, item in enumerate(segments, start=1)
    )
