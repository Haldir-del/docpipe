from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

from .clean import (
    clean_text,
    content_hash,
    minhash_signature,
    simhash64,
    strip_repeated_lines,
)
from .models import Document, make_doc_id

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv"}
HTML_EXT = {".html", ".htm", ".xhtml"}
PDF_EXT = {".pdf"}
DOCX_EXT = {".docx"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".mp4", ".webm"}

SUPPORTED_EXT = TEXT_EXT | HTML_EXT | PDF_EXT | DOCX_EXT | AUDIO_EXT


class ExtractionError(RuntimeError):
    pass


class EmptyDocument(ExtractionError):
    pass


def discover_files(paths: list[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            found.append(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(f"Path does not exist: {path}")
        for candidate in sorted(path.rglob("*")):
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXT:
                continue
            rel = candidate.relative_to(path)
            if any(part.startswith(".") for part in rel.parts):
                continue
            found.append(candidate)
    # De-duplicate while keeping deterministic order.
    return list(dict.fromkeys(found))


def extract_document(path: str | Path) -> Document:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    data = path.read_bytes()
    suffix = path.suffix.lower()

    pages: list[str] | None = None
    metadata: dict[str, object] = {}

    if suffix in PDF_EXT:
        pages, pdf_meta = _extract_pdf(path)
        metadata.update(pdf_meta)
        metadata["pages"] = len(pages)
        text = "\n\n".join(pages)
    elif suffix in HTML_EXT:
        text, html_meta = _extract_html(data, path)
        metadata.update(html_meta)
    elif suffix in DOCX_EXT:
        text = _extract_docx(path)
    elif suffix in AUDIO_EXT:
        text, audio_meta = _extract_audio(path)
        metadata.update(audio_meta)
    elif suffix in TEXT_EXT:
        text = _decode(data)
    else:
        raise ExtractionError(f"Unsupported file type: {suffix}")

    text = clean_text(text)
    if not text:
        raise EmptyDocument(f"No extractable text in {path}")

    digest = content_hash(data)
    title = str(metadata.get("title") or path.stem)
    metadata.setdefault("ext", suffix)
    metadata.setdefault("size_bytes", len(data))
    metadata.setdefault("source_path", str(path.resolve()))

    return Document(
        doc_id=make_doc_id(digest),
        source=str(path),
        title=title,
        text=text,
        content_hash=digest,
        simhash=simhash64(text),
        minhash=minhash_signature(text),
        metadata=metadata,
    )


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(path: Path) -> tuple[list[str], dict[str, object]]:
    try:
        import pymupdf  # type: ignore
    except ImportError:  # pragma: no cover - older installs
        import fitz as pymupdf  # type: ignore

    doc = pymupdf.open(path)
    try:
        pages = [page.get_text("text") for page in doc]
        info = doc.metadata or {}
        meta: dict[str, object] = {
            "title": (info.get("title") or "").strip() or None,
            "author": (info.get("author") or "").strip() or None,
            "producer": (info.get("producer") or "").strip() or None,
        }
        meta = {k: v for k, v in meta.items() if v}
        # Scanned PDFs have no text layer: report it clearly instead of
        # silently indexing empty pages.
        if pages and sum(len(p.strip()) for p in pages) < 16:
            raise EmptyDocument(
                f"{path} looks like a scanned PDF without a text layer. "
                "Run OCR before ingestion or enable the OCR adapter."
            )
        return strip_repeated_lines(pages), meta
    finally:
        doc.close()


def _extract_html(data: bytes, path: Path) -> tuple[str, dict[str, object]]:
    raw = _decode(data)
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(raw, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else path.stem
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = soup.get_text("\n")
        return text, {"title": title}
    except ImportError:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
        title = html_lib.unescape(title_match.group(1)).strip() if title_match else path.stem
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
        raw = re.sub(r"<[^>]+>", " ", raw)
        return html_lib.unescape(raw), {"title": title}


def _extract_docx(path: Path) -> str:
    try:
        import docx  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "DOCX support requires python-docx: pip install python-docx"
        ) from exc

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _extract_audio(path: Path) -> tuple[str, dict[str, object]]:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "Audio support requires faster-whisper: pip install faster-whisper"
        ) from exc

    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(path), vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments)
    return text, {
        "title": path.stem,
        "language": getattr(info, "language", None),
        "duration": round(getattr(info, "duration", 0.0), 2),
    }
