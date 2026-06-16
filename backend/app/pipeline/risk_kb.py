"""Reference risk knowledge base.

Indexes prior risk-assessment reports (.docx) and risk-assessment matrices
(.xlsx) into a dedicated ChromaDB collection. At classification time the
caller retrieves the top-K most similar known risks for a given contract
clause and injects them into the LLM prompt as reference patterns.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from docx import Document
from openpyxl import load_workbook

from app.config import settings
from app.pipeline.embed import _embedder, embed_texts


@dataclass
class KBEntry:
    text: str
    source: str
    section: str


def _client() -> chromadb.api.ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _collection():
    return _client().get_or_create_collection(
        name=settings.risk_kb_collection,
        metadata={"hnsw:space": "cosine"},
    )


def _parse_docx(path: Path) -> list[KBEntry]:
    doc = Document(str(path))
    entries: list[KBEntry] = []

    para_buf: list[str] = []
    current_section = ""
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style else ""
        if "heading" in style or text.isupper() and len(text) < 120:
            if para_buf:
                entries.append(
                    KBEntry(
                        text="\n".join(para_buf),
                        source=path.name,
                        section=current_section,
                    )
                )
                para_buf = []
            current_section = text
            continue
        para_buf.append(text)
    if para_buf:
        entries.append(
            KBEntry(text="\n".join(para_buf), source=path.name, section=current_section)
        )

    # Tables — each row becomes one entry (risk registers usually live in tables).
    for ti, table in enumerate(doc.tables, start=1):
        headers: list[str] = []
        for ri, row in enumerate(table.rows):
            cells = [(c.text or "").strip().replace("\n", " ") for c in row.cells]
            if ri == 0 and any(cells):
                headers = cells
                continue
            if not any(cells):
                continue
            if headers and len(headers) == len(cells):
                pairs = [f"{h}: {v}" for h, v in zip(headers, cells) if v]
                text = " | ".join(pairs)
            else:
                text = " | ".join(c for c in cells if c)
            if text:
                entries.append(
                    KBEntry(
                        text=text,
                        source=path.name,
                        section=f"Table {ti} row {ri}",
                    )
                )
    return entries


def _parse_xlsx(path: Path) -> list[KBEntry]:
    wb = load_workbook(str(path), data_only=True, read_only=True)
    entries: list[KBEntry] = []
    for sheet in wb.worksheets:
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            continue
        # Find the header row: first row with >=3 non-empty string cells.
        header: list[str] = []
        header_idx = 0
        for i, row in enumerate(rows[:10]):
            non_empty = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if len(non_empty) >= 3:
                header = [str(c).strip() if c is not None else "" for c in row]
                header_idx = i
                break

        for ri, row in enumerate(rows[header_idx + 1 :], start=header_idx + 1):
            cells = [str(c).strip() if c is not None else "" for c in row]
            if not any(cells):
                continue
            if header and len(header) == len(cells):
                pairs = [f"{h}: {v}" for h, v in zip(header, cells) if h and v]
                text = " | ".join(pairs)
            else:
                text = " | ".join(c for c in cells if c)
            if text and len(text) > 20:
                entries.append(
                    KBEntry(
                        text=text,
                        source=path.name,
                        section=f"{sheet.title} row {ri + 1}",
                    )
                )
    wb.close()
    return entries


def _parse_file(path: Path) -> list[KBEntry]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".xlsx":
        return _parse_xlsx(path)
    return []


def _split_entry(entry: KBEntry, max_len: int = 1200) -> list[KBEntry]:
    text = re.sub(r"\s+", " ", entry.text).strip()
    if len(text) <= max_len:
        return [KBEntry(text=text, source=entry.source, section=entry.section)]
    out: list[KBEntry] = []
    start = 0
    while start < len(text):
        end = min(start + max_len, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut == -1 or cut < start + max_len // 2:
                cut = text.rfind(" ", start, end)
            if cut != -1 and cut > start + max_len // 2:
                end = cut + 1
        out.append(
            KBEntry(text=text[start:end].strip(), source=entry.source, section=entry.section)
        )
        if end >= len(text):
            break
        start = end
    return out


def _entry_id(entry: KBEntry) -> str:
    h = hashlib.sha1(f"{entry.source}|{entry.section}|{entry.text}".encode("utf-8")).hexdigest()
    return h[:24]


def is_loaded() -> bool:
    try:
        return _collection().count() > 0
    except Exception:
        return False


def ingest_folder(folder: Path | None = None) -> dict:
    """Parse every supported file in `folder` and embed into the KB collection.

    Returns a small summary dict. Safe to call repeatedly — entries are
    upserted by deterministic content hash.
    """
    folder = Path(folder or settings.risk_kb_dir)
    if not folder.exists():
        return {"folder": str(folder), "files": 0, "entries": 0, "error": "folder not found"}

    raw_entries: list[KBEntry] = []
    file_count = 0
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in (".docx", ".xlsx"):
            file_count += 1
            for e in _parse_file(path):
                raw_entries.extend(_split_entry(e))

    if not raw_entries:
        return {"folder": str(folder), "files": file_count, "entries": 0}

    col = _collection()
    ids = [_entry_id(e) for e in raw_entries]
    texts = [e.text for e in raw_entries]
    metas = [{"source": e.source, "section": e.section} for e in raw_entries]
    # Warm up the embedder once before encoding.
    _embedder()
    vectors = embed_texts(texts)
    col.upsert(ids=ids, documents=texts, embeddings=vectors, metadatas=metas)

    return {"folder": str(folder), "files": file_count, "entries": len(raw_entries)}


def query(text: str, top_k: int | None = None) -> list[KBEntry]:
    if not text.strip():
        return []
    try:
        col = _collection()
        if col.count() == 0:
            return []
    except Exception:
        return []

    k = top_k or settings.risk_kb_top_k
    q_emb = embed_texts([text])[0]
    res = col.query(query_embeddings=[q_emb], n_results=k)

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    out: list[KBEntry] = []
    for doc, meta in zip(docs, metas):
        out.append(
            KBEntry(
                text=doc,
                source=(meta or {}).get("source", ""),
                section=(meta or {}).get("section", ""),
            )
        )
    return out


def format_for_prompt(entries: list[KBEntry]) -> str:
    if not entries:
        return ""
    lines = []
    for i, e in enumerate(entries, start=1):
        loc = f" [{e.source}{' — ' + e.section if e.section else ''}]"
        lines.append(f"[KB#{i}]{loc}\n{e.text}")
    return "\n\n".join(lines)
