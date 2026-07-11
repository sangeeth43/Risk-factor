from __future__ import annotations

import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from app.config import settings
from app.models import Chunk

try:
    import os
    import shutil as _shutil

    import pytesseract

    # On Linux (e.g. Streamlit Community Cloud, where tesseract-ocr is installed
    # via packages.txt) the binary is on PATH, so let pytesseract find it. Only
    # fall back to the default Windows install location when it exists locally.
    _tess_cmd = os.getenv("TESSERACT_CMD") or _shutil.which("tesseract")
    if not _tess_cmd:
        _win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(_win_default):
            _tess_cmd = _win_default
    if _tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = _tess_cmd
        _HAS_TESSERACT = True
    else:
        _HAS_TESSERACT = False
except Exception:
    _HAS_TESSERACT = False


_HEADING_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*)\s+|(?:ARTICLE|SECTION|CLAUSE)\s+[IVXLC0-9]+)",
    re.IGNORECASE,
)
_OCR_TRIGGER_CHARS = 40


@dataclass
class PageText:
    page: int
    text: str
    ocr_used: bool


def _ocr_page(page: fitz.Page) -> str:
    if not _HAS_TESSERACT:
        return ""
    pix = page.get_pixmap(dpi=220)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def extract_pages(pdf_path: Path) -> tuple[list[PageText], bool]:
    """Extract text page-by-page. Fall back to OCR for image-only pages."""
    doc = fitz.open(pdf_path)
    pages: list[PageText] = []
    any_ocr = False
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            ocr_used = False
            if len(text.strip()) < _OCR_TRIGGER_CHARS:
                ocr_text = _ocr_page(page)
                if ocr_text.strip():
                    text = ocr_text
                    ocr_used = True
                    any_ocr = True
            pages.append(PageText(page=i, text=text, ocr_used=ocr_used))
    finally:
        doc.close()
    return pages, any_ocr


def _detect_section(line: str) -> str | None:
    line = line.strip()
    if not line:
        return None
    if _HEADING_RE.match(line) and len(line) < 160:
        return line
    return None


def _split_with_overlap(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut == -1 or cut < start + size // 2:
                cut = text.rfind(" ", start, end)
            if cut != -1 and cut > start + size // 2:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return [c for c in out if c]


def chunk_pages(
    doc_id: str,
    pages: list[PageText],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    chunks: list[Chunk] = []
    current_section: str | None = None

    for pt in pages:
        if not pt.text.strip():
            continue
        lines = pt.text.splitlines()
        buf: list[str] = []
        for line in lines:
            heading = _detect_section(line)
            if heading:
                if buf:
                    blob = "\n".join(buf).strip()
                    for piece in _split_with_overlap(blob, size, overlap):
                        chunks.append(
                            Chunk(
                                chunk_id=f"{doc_id}:{pt.page}:{len(chunks)}",
                                doc_id=doc_id,
                                page=pt.page,
                                section=current_section,
                                text=piece,
                            )
                        )
                    buf = []
                current_section = heading
            buf.append(line)

        if buf:
            blob = "\n".join(buf).strip()
            for piece in _split_with_overlap(blob, size, overlap):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}:{pt.page}:{len(chunks)}",
                        doc_id=doc_id,
                        page=pt.page,
                        section=current_section,
                        text=piece,
                    )
                )
    return chunks


def ingest_pdf(pdf_path: Path) -> tuple[str, list[Chunk], int, bool]:
    """Returns (doc_id, chunks, page_count, ocr_used)."""
    doc_id = uuid.uuid4().hex[:12]
    pages, ocr_used = extract_pages(pdf_path)
    chunks = chunk_pages(doc_id, pages)
    return doc_id, chunks, len(pages), ocr_used