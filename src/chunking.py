"""Convert short Whisper segments into overlapping, timestamped evidence chunks."""

# Chosen with eval/run_eval.py: long chunks dilute similarity, very short ones lose context.
MAX_WORDS = 60
OVERLAP_SEGMENTS = 1


def build_chunks(
    segments: list[dict], max_words: int = MAX_WORDS, overlap_segments: int = OVERLAP_SEGMENTS
) -> list[dict]:
    """Group whole segments into windows of at most ``max_words``.

    A single segment longer than the limit becomes its own chunk. Every window
    reaches past the previous one, so overlap never produces duplicate chunks.
    """
    sizes = [len(str(segment["text"]).split()) for segment in segments]
    chunks: list[dict] = []
    start = 0
    covered = 0  # number of segments already present in some chunk
    while covered < len(segments):
        # Drop overlap that would leave no room for the next unseen segment.
        while start < covered and sum(sizes[start : covered + 1]) > max_words:
            start += 1
        end = covered + 1
        while end < len(segments) and sum(sizes[start : end + 1]) <= max_words:
            end += 1
        chunks.append(_make_chunk(len(chunks) + 1, segments[start:end]))
        covered = end
        start = max(end - overlap_segments, 0)
    return chunks


def _make_chunk(chunk_id: int, segments: list[dict]) -> dict:
    return {
        "chunk_id": chunk_id,
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "text": " ".join(str(segment["text"]) for segment in segments),
        "segments": segments,
    }
