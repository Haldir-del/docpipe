from __future__ import annotations

from pathlib import Path

from docpipe.config import Settings
from docpipe.pipeline import Ingestor

NDA = (
    "Confidentiality Agreement. The parties agree that confidentiality obligations "
    "survive termination. Any breach triggers a penalty and the courts of London "
    "have jurisdiction. Privileged information must not be disclosed. " * 12
)
INVOICE = (
    "Commercial Invoice. The taxable base is 10,000 USD and VAT applies. "
    "Payment is due by bank transfer within 30 days. The invoice number is INV-42. " * 12
)
MEDICAL = (
    "Cardiology Report. The patient reports chest pain and an abnormal "
    "electrocardiogram. Troponin is elevated and hypertension is present. " * 12
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        embedder="tfidf",
        workers=1,
        batch_size=2,
        chunk_size=600,
        chunk_overlap=50,
        native=False,
    )


def _write_corpus(root: Path) -> None:
    (root / "legal").mkdir(parents=True)
    (root / "finance").mkdir(parents=True)
    (root / "medical").mkdir(parents=True)
    (root / "legal" / "nda.txt").write_text(NDA, encoding="utf-8")
    (root / "finance" / "invoice.txt").write_text(INVOICE, encoding="utf-8")
    (root / "medical" / "cardio.txt").write_text(MEDICAL, encoding="utf-8")


def test_pipeline_ingest_search_and_idempotency(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    with Ingestor(_settings(tmp_path)) as ingestor:
        stats = ingestor.ingest([corpus])
        assert stats.documents == 3
        assert stats.failed == 0
        assert stats.chunks >= 3
        assert ingestor.stats()["documents"] == 3

        hits = ingestor.search("confidentiality disclosure penalty", k=3)
        assert hits
        assert "legal" in hits[0].source.replace("\\", "/")
        assert "nda" in hits[0].source

        again = ingestor.ingest([corpus])
        assert again.documents == 0
        assert again.skipped == 3


def test_pipeline_detects_near_duplicates(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    with Ingestor(_settings(tmp_path)) as ingestor:
        first = ingestor.ingest([corpus])
        assert first.documents == 3

        duplicate = NDA.replace("penalty", "sanction", 1)
        (corpus / "legal" / "nda_copy.txt").write_text(duplicate, encoding="utf-8")
        second = ingestor.ingest([corpus])
        assert second.duplicates == 1
        assert second.documents == 0


def test_pipeline_replaces_changed_source(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    _write_corpus(corpus)
    with Ingestor(_settings(tmp_path)) as ingestor:
        ingestor.ingest([corpus])
        original = (corpus / "legal" / "nda.txt").read_text(encoding="utf-8")
        (corpus / "legal" / "nda.txt").write_text(
            original + "\n\nNew clause about arbitration.", encoding="utf-8"
        )
        stats = ingestor.ingest([corpus])
        assert stats.documents == 1
        # The old version must not linger in the index.
        assert ingestor.stats()["documents"] == 3
