from __future__ import annotations

from docpipe.clean import (
    clean_text,
    hamming64,
    is_near_duplicate,
    jaccard_estimate,
    minhash_signature,
    simhash64,
    strip_repeated_lines,
)


def test_clean_text_joins_pdf_hyphenation() -> None:
    assert clean_text("confiden-\ntiality") == "confidentiality"


def test_clean_text_normalizes_whitespace_and_control_chars() -> None:
    cleaned = clean_text("Hello\x00   world\r\n\r\n\r\nnext\t line  ")
    assert cleaned == "Hello world\n\nnext line"


def test_simhash_detects_near_duplicates() -> None:
    base = (
        "The parties agree that confidentiality obligations survive termination. "
        "Any breach triggers a penalty. This agreement supersedes prior contracts. "
    ) * 20
    variant = base.replace("penalty", "sanction", 1)
    unrelated = (
        "The patient reports chest pain and an abnormal electrocardiogram. "
        "Troponin levels are elevated and follow-up is recommended. "
    ) * 20
    base_sig = minhash_signature(base)
    variant_sig = minhash_signature(variant)
    unrelated_sig = minhash_signature(unrelated)
    assert hamming64(simhash64(base), simhash64(variant)) <= 8
    assert hamming64(simhash64(base), simhash64(unrelated)) > 12
    assert jaccard_estimate(base_sig, variant_sig) >= 0.7
    assert is_near_duplicate(
        simhash64(variant), variant_sig, [(simhash64(base), base_sig)]
    )
    assert not is_near_duplicate(
        simhash64(unrelated), unrelated_sig, [(simhash64(base), base_sig)]
    )


def test_strip_repeated_lines_removes_headers() -> None:
    pages = [
        "ACME CORP - CONFIDENTIAL\nPage one body.",
        "ACME CORP - CONFIDENTIAL\nPage two body.",
        "ACME CORP - CONFIDENTIAL\nPage three body.",
    ]
    cleaned = strip_repeated_lines(pages)
    assert all("ACME CORP" not in page for page in cleaned)
    assert "Page one body." in cleaned[0]
