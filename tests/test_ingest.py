import pytest

pytest.importorskip("openai")  # config imports the OpenAI client

from lubrirag.ingest import chunk_text, clean, strip_page_furniture, strip_references  # noqa: E402


def test_clean_rejoins_hyphenated_words_and_spaces():
    assert clean("tribo-\nfilm  forms\n\nquickly") == "tribofilm forms quickly"


def test_chunks_respect_size_and_overlap():
    text = "ZDDP forms a protective tribofilm on steel. " * 100
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[1].split()[0] in text  # starts on a word boundary
    assert "".join(chunks).count("ZDDP") >= text.count("ZDDP")  # nothing lost


def test_chunker_handles_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("short text") == ["short text"]
    assert len(chunk_text("x" * 3000, size=1000, overlap=150)) >= 3  # no spaces: no infinite loop


def test_references_are_cut_after_page_two():
    text, stop = strip_references("Results here. References 1. Smith", page_no=8)
    assert stop and text == "Results here. "
    _, stop_early = strip_references("References are discussed in the introduction", page_no=1)
    assert not stop_early


def test_page_furniture_is_removed():
    text = "Lubricants 2025, 13, 403 8 of 15 Figure 6. TGA curves https://doi.org/10.3390/lubricants13090403 of sludge"
    assert strip_page_furniture(text) == "Figure 6. TGA curves of sludge"
