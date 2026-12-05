from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path


def _lib_filename() -> str:
    if sys.platform == "win32":
        return "docpipe_native.dll"
    if sys.platform == "darwin":
        return "libdocpipe_native.dylib"
    return "libdocpipe_native.so"


class NativeChunker:
    """Thin ctypes wrapper around the C++ chunker.

    A C ABI (instead of pybind11) keeps the build dependency-free and avoids
    Python/MSVC ABI mismatches on Windows. The DLL is compiled with g++.
    """

    def __init__(self, library: ctypes.CDLL, path: Path) -> None:
        self._lib = library
        self.path = path
        lib = library
        lib.dp_version.argtypes = []
        lib.dp_version.restype = ctypes.c_char_p
        lib.dp_normalize.argtypes = [ctypes.c_char_p]
        lib.dp_normalize.restype = ctypes.c_void_p
        lib.dp_free.argtypes = [ctypes.c_void_p]
        lib.dp_free.restype = None
        lib.dp_chunk.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.dp_chunk.restype = ctypes.c_int
        version = lib.dp_version()
        self.version = version.decode("ascii", "replace") if version else "unknown"

    def chunk(
        self, text: str, max_chars: int, overlap: int
    ) -> list[tuple[int, int, str]]:
        raw = text.encode("utf-8")
        ptr = self._lib.dp_normalize(raw)
        if not ptr:
            return []
        try:
            normalized = ctypes.string_at(ptr)
        finally:
            self._lib.dp_free(ptr)

        n = len(normalized)
        capacity = max(8, (2 * n) // max(1, max_chars) + 8)
        while True:
            starts = (ctypes.c_int * capacity)()
            ends = (ctypes.c_int * capacity)()
            count = self._lib.dp_chunk(
                normalized, max_chars, overlap, starts, ends, capacity
            )
            if count >= 0:
                break
            capacity *= 2
            if capacity > 50_000_000:
                raise RuntimeError("native chunker capacity overflow")

        out: list[tuple[int, int, str]] = []
        for index in range(count):
            start, end = starts[index], ends[index]
            piece = normalized[start:end].decode("utf-8", errors="ignore").strip(
                " \t\r\n\f\v"
            )
            if piece:
                out.append((start, end, piece))
        return out


_cache: NativeChunker | None = None
_cache_lock = threading.Lock()
_load_attempted = False


def get_native() -> NativeChunker | None:
    """Load the native library once. Returns None when it has not been built."""
    global _cache, _load_attempted
    with _cache_lock:
        if _load_attempted:
            return _cache
        _load_attempted = True
        path = Path(__file__).resolve().parent / "_native" / _lib_filename()
        if not path.exists():
            return None
        try:
            library = ctypes.CDLL(str(path))
            _cache = NativeChunker(library, path)
        except OSError:
            _cache = None
        return _cache
