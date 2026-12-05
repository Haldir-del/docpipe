from __future__ import annotations

import re

_ASCII_WS_BYTES = b" \t\r\n\f\v"
_BOUNDARY_BYTES = b".!?;"


def normalize_text(text: str) -> str:
    """Same normalization as the C++ core: collapse ASCII whitespace."""
    return re.sub(r"[ \t\r\n\f\v]+", " ", text).strip(" \t\r\n\f\v")


def _last_boundary(data: bytes, lo: int, hi: int) -> int:
    for index in range(hi - 1, lo - 1, -1):
        if data[index] in _BOUNDARY_BYTES:
            return index + 1
    return 0


def _utf8_safe_end(data: bytes, end: int) -> int:
    n = len(data)
    if end >= n:
        return n
    while end > 0 and (data[end] & 0xC0) == 0x80:
        end -= 1
    return end


def _utf8_safe_start(data: bytes, start: int) -> int:
    n = len(data)
    while start < n and (data[start] & 0xC0) == 0x80:
        start += 1
    return start


def chunk_bytes(
    data: bytes, max_chars: int = 600, overlap: int = 80
) -> list[tuple[int, int, str]]:
    """Split normalized UTF-8 bytes into overlapping, boundary-aligned chunks.

    Returns ``(start, end, text)`` triples with byte offsets into ``data``.
    This function is the reference implementation; the C++ core mirrors it and
    a parity test asserts both produce identical offsets.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    overlap = min(max(0, overlap), max(0, max_chars // 2 - 1))
    n = len(data)
    chunks: list[tuple[int, int, str]] = []
    start = 0

    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            lo = start + max(1, max_chars // 2)
            boundary = _last_boundary(data, lo, end)
            if boundary > start:
                end = boundary
        end = _utf8_safe_end(data, end)
        if end <= start:
            end = _utf8_safe_end(data, min(start + max_chars, n))
        if end <= start:
            break

        piece = data[start:end].decode("utf-8", errors="ignore").strip(
            " \t\r\n\f\v"
        )
        if piece:
            chunks.append((start, end, piece))
        if end >= n:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = _utf8_safe_start(data, next_start)
        while start < n and data[start] in _ASCII_WS_BYTES:
            start += 1

    return chunks


def chunk_text(
    text: str, max_chars: int = 600, overlap: int = 80
) -> list[tuple[int, int, str]]:
    return chunk_bytes(normalize_text(text).encode("utf-8"), max_chars, overlap)


class Chunker:
    """Facade that uses the native C++ core when available, Python otherwise."""

    def __init__(
        self, max_chars: int = 600, overlap: int = 80, use_native: bool = True
    ) -> None:
        self.max_chars = max_chars
        self.overlap = min(max(0, overlap), max(0, max_chars // 2 - 1))
        self.backend = "python"
        self._native = None
        if use_native:
            try:
                from .native import get_native

                self._native = get_native()
            except Exception:  # pragma: no cover - defensive
                self._native = None
            if self._native is not None:
                self.backend = "native"

    def chunk(self, text: str) -> list[tuple[int, int, str]]:
        if not text:
            return []
        if self._native is not None:
            try:
                return self._native.chunk(text, self.max_chars, self.overlap)
            except Exception:  # pragma: no cover - fall back on any native bug
                self._native = None
                self.backend = "python"
        return chunk_text(text, self.max_chars, self.overlap)
