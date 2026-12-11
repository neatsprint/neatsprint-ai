"""Chunking for retrieval (`P3-T02`)."""

from __future__ import annotations

import pytest

from neatsprint_ai.services.chunking import split


def test_empty_text_produces_no_chunks() -> None:
    assert split("") == ()
    assert split("   \n\t ") == ()


def test_short_text_is_one_chunk() -> None:
    chunks = split("AUTH-12 is blocked on the identity provider.", chunk_chars=900)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == "AUTH-12 is blocked on the identity provider."


def test_long_text_is_split_within_the_budget() -> None:
    text = " ".join(f"sentence number {index} about the sprint." for index in range(120))
    chunks = split(text, chunk_chars=200, overlap_chars=40)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap_so_a_sentence_is_not_lost() -> None:
    text = " ".join(f"word{index}" for index in range(400))
    chunks = split(text, chunk_chars=200, overlap_chars=50)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.text[-20:] in current.text or current.text[:20] in previous.text


def test_splitting_prefers_a_sentence_boundary() -> None:
    text = ("A" * 30) + ". " + ("B" * 40)
    chunks = split(text, chunk_chars=40, overlap_chars=0)
    assert chunks[0].text == ("A" * 30) + "."
    assert chunks[1].text.startswith("B")


def test_whitespace_is_normalised() -> None:
    chunks = split("line one\n\nline   two\t\tline three")
    assert chunks[0].text == "line one line two line three"


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        split("text", chunk_chars=0)
    with pytest.raises(ValueError):
        split("text", chunk_chars=100, overlap_chars=100)


def test_a_tiny_window_still_terminates() -> None:
    chunks = split("abcdefghij", chunk_chars=4, overlap_chars=3)
    assert chunks
    assert all(chunk.text for chunk in chunks)
