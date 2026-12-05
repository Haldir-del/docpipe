from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

import numpy as np

# ASCII whitespace only. The native C++ chunker treats exactly these bytes as
# whitespace, so keeping this in sync guarantees Python/native parity.
_ASCII_WS = re.compile(r"[ \t\r\n\f\v]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WORD = re.compile(r"[\wáéíóúüñÁÉÍÓÚÜÑ]+", re.UNICODE)

# Small English stopword list used by the lexical scorer and the tfidf
# fallback. Kept intentionally short: the neural embedder does not need it.
STOPWORDS = frozenset(
    "a an and are as at be been being but by can could did do does for from had "
    "has have he her here his how i if in into is it its may me might more most "
    "must my no nor not of on or our out over she should so some such than that "
    "the their them then there these they this those through to under up was we "
    "were what when where which while who why will with would you your".split()
)


def normalize_whitespace(text: str) -> str:
    """Collapse ASCII whitespace runs into a single space and trim edges."""
    return _ASCII_WS.sub(" ", text).strip(" \t\r\n\f\v")


def clean_text(text: str) -> str:
    """Normalize extracted text while keeping paragraph structure.

    This is deliberately conservative: it removes control characters, soft
    hyphens and PDF line-break hyphenation, but it does not stem, lowercase or
    drop punctuation. Embedding models use that signal.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")  # soft hyphen
    text = _CONTROL.sub("", text)
    # Join words split across lines by a hyphen: "confiden-\ncialidad".
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def count_tokens_approx(text: str) -> int:
    """Cheap token estimate (~4 chars/token) for reporting, not for billing."""
    return max(1, round(len(text) / 4))


def simhash64(text: str) -> int:
    """64-bit SimHash over word unigrams + bigrams, used for near-dup detection."""
    tokens = _WORD.findall(text.lower())
    if not tokens:
        return 0
    counts: Counter[str] = Counter(tokens)
    if len(tokens) > 1:
        for i in range(len(tokens) - 1):
            counts[f"{tokens[i]} {tokens[i + 1]}"] += 1
    vector = [0] * 64
    for token, weight in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            vector[bit] += weight if (h >> bit) & 1 else -weight
    out = 0
    for bit, value in enumerate(vector):
        if value >= 0:
            out |= 1 << bit
    return out


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _mix64_array(values: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 finalizer for uint64 arrays."""
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def minhash_signature(
    text: str, num_hashes: int = 64, shingle_size: int = 5
) -> tuple[int, ...]:
    """MinHash signature over word shingles.

    SimHash is cheap but too coarse for documents that share boilerplate or
    templates. MinHash gives an unbiased Jaccard estimate, so the pipeline uses
    SimHash as a prefilter and MinHash to confirm candidates.
    """
    tokens = _WORD.findall(text.lower())
    if not tokens:
        return tuple([0] * num_hashes)
    if len(tokens) < shingle_size:
        shingles = {" ".join(tokens)}
    else:
        shingles = {
            " ".join(tokens[index : index + shingle_size])
            for index in range(len(tokens) - shingle_size + 1)
        }
    bases = np.fromiter(
        (
            int.from_bytes(
                hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(),
                "big",
            )
            for shingle in shingles
        ),
        dtype=np.uint64,
        count=len(shingles),
    )
    seeds = (
        np.arange(num_hashes, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        + np.uint64(0x1234567890ABCDEF)
    )
    with np.errstate(over="ignore"):
        mixed = _mix64_array(bases[None, :] ^ seeds[:, None])
        signature = mixed.min(axis=1)
    return tuple(int(value) for value in signature)


def jaccard_estimate(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    matches = sum(1 for left, right in zip(a, b) if left == right)
    return matches / len(a)


def encode_minhash(signature: tuple[int, ...]) -> str:
    return ",".join(format(value, "016x") for value in signature)


def decode_minhash(raw: str) -> tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(part, 16) for part in raw.split(",") if part)


def is_near_duplicate(
    simhash: int,
    minhash: tuple[int, ...],
    existing: list[tuple[int, tuple[int, ...]]],
    simhash_threshold: int = 8,
    jaccard_threshold: float = 0.65,
) -> bool:
    """Two-stage near-duplicate check.

    Stage 1 is a cheap 64-bit SimHash Hamming prefilter. Stage 2 confirms with
    a MinHash Jaccard estimate, which avoids false positives on documents that
    merely share boilerplate or templates.
    """
    for other_simhash, other_minhash in existing:
        if hamming64(simhash, other_simhash) > simhash_threshold:
            continue
        if jaccard_estimate(minhash, other_minhash) >= jaccard_threshold:
            return True
    return False


def strip_repeated_lines(
    pages: list[str], min_ratio: float = 0.5, min_pages: int = 3
) -> list[str]:
    """Remove headers/footers that repeat across most pages of a PDF."""
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        seen = {line.strip() for line in page.splitlines() if line.strip()}
        counts.update(seen)
    threshold = max(2, int(len(pages) * min_ratio))
    boilerplate = {
        line for line, count in counts.items() if count >= threshold and len(line) < 140
    }
    if not boilerplate:
        return pages
    cleaned: list[str] = []
    for page in pages:
        kept = [line for line in page.splitlines() if line.strip() not in boilerplate]
        cleaned.append("\n".join(kept))
    return cleaned
