from __future__ import annotations

import random

import pytest

from docpipe.chunk import Chunker, chunk_text, normalize_text
from docpipe.native import get_native


def test_chunks_are_contiguous_and_bounded() -> None:
    text = ("This is a sentence about ingestion. " * 120).strip()
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert len(chunks) > 1
    normalized = normalize_text(text).encode("utf-8")
    for start, end, piece in chunks:
        assert piece
        assert len(piece) <= 300
        assert normalized[start:end].decode("utf-8").strip() == piece
    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(normalized)


def test_boundary_snapping_prefers_sentence_end() -> None:
    text = "A" * 100 + ". " + "B" * 100 + ". " + "C" * 100
    chunks = chunk_text(text, max_chars=150, overlap=10)
    assert chunks[0][2].endswith(".")


def test_empty_and_whitespace_only() -> None:
    assert chunk_text("", 100, 10) == []
    assert chunk_text("   \n\t  ", 100, 10) == []


def test_overlap_is_clamped_to_guarantee_progress() -> None:
    chunks = chunk_text("word " * 2000, max_chars=100, overlap=500)
    assert 0 < len(chunks) < 2000


def test_utf8_offsets_are_safe() -> None:
    # Curly quotes, em dashes and accented loanwords exercise multi-byte
    # characters without leaving the English corpus.
    text = "The team’s “quick” review — café, naïve, résumé. " * 80
    chunks = chunk_text(text, max_chars=120, overlap=20)
    assert chunks
    for _, _, piece in chunks:
        piece.encode("utf-8")  # must be valid UTF-8
        assert "\ufffd" not in piece


def test_native_parity_randomized() -> None:
    native = get_native()
    if native is None:
        pytest.skip("native chunker not built")
    rng = random.Random(1234)
    # Deliberately broad Unicode alphabet: parity must hold on any byte width.
    alphabet = "abcdefghij klmnop.?!; \n\táéíóúñüßøåç’—“”"
    for _ in range(120):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 4000)))
        for max_chars, overlap in [(64, 0), (200, 20), (1200, 150), (1000, 499)]:
            assert chunk_text(text, max_chars, overlap) == native.chunk(
                text, max_chars, overlap
            )


def test_chunker_facade_reports_backend() -> None:
    chunker = Chunker(max_chars=200, overlap=20, use_native=True)
    assert chunker.backend in {"python", "native"}
    assert chunker.chunk("One sentence. Another sentence." * 20)
