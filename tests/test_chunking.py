import pytest

from conftest import segment
from src.chunking import build_chunks


def segments(*word_counts):
    return [segment(i * 5, " ".join([f"s{i}"] * count)) for i, count in enumerate(word_counts)]


@pytest.mark.parametrize("sizes", [(10,) * 20, (40,) * 6, (100, 100, 100), (5, 200, 5, 5), (1,)])
def test_every_segment_is_covered_and_no_chunk_repeats_another(sizes):
    chunks = build_chunks(segments(*sizes), max_words=60)
    spans = [[item["start"] for item in chunk["segments"]] for chunk in chunks]

    assert sorted({start for span in spans for start in span}) == [i * 5.0 for i in range(len(sizes))]
    for earlier, later in zip(spans, spans[1:], strict=False):
        assert later[-1] > earlier[-1] and later[0] > earlier[0]
    for chunk in chunks:
        assert len(chunk["segments"]) == 1 or len(chunk["text"].split()) <= 60


def test_neighbouring_chunks_overlap_and_keep_timestamps():
    first, second = build_chunks(segments(*(20,) * 5), max_words=60)
    assert (first["start"], first["end"]) == (0.0, 15.0)
    assert (second["start"], second["end"]) == (10.0, 25.0)


def test_empty_transcript_gives_no_chunks():
    assert build_chunks([]) == []
