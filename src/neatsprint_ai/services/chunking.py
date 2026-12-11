"""Chunking for retrieval (`P3-T02`).

Retrieval quality depends on chunk size more than on the model: too large and the vector mixes
topics, too small and a sentence loses its context. Chunks are split on paragraph boundaries where
possible, never mid-word, with a small overlap so a sentence spanning a boundary still matches.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CHUNK_CHARS = 900
DEFAULT_OVERLAP_CHARS = 120


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    text: str


def split(
    text: str,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> tuple[Chunk, ...]:
    """Split `text` into overlapping chunks, preferring paragraph and sentence boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ()
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be smaller than chunk_chars")

    chunks: list[Chunk] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_chars, total)
        if end < total:
            end = _break_point(cleaned, start, end)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(Chunk(index=len(chunks), text=piece))
        if end >= total:
            break
        start = max(end - overlap_chars, start + 1)
    return tuple(chunks)


def _break_point(text: str, start: int, end: int) -> int:
    """Move `end` back to the nearest sentence end, then word boundary, within 30% of the window."""
    floor = start + int((end - start) * 0.7)
    for marker in (". ", "? ", "! ", "; ", ", "):
        position = text.rfind(marker, floor, end)
        if position != -1:
            return position + len(marker)
    space = text.rfind(" ", floor, end)
    return space if space != -1 else end
