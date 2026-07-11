"""In-process service layer for the merged Streamlit app.

The original architecture ran a FastAPI backend that the Streamlit UI called
over HTTP. For a single-container Streamlit deployment we call the same
pipeline functions directly, in-process — no HTTP, no second server.

Each function here mirrors one FastAPI endpoint in ``backend/app/main.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# chromadb requires sqlite >= 3.35. On Linux hosts whose stdlib sqlite3 is too
# old (a common Streamlit Cloud failure), swap in the newer pysqlite3 build
# installed via requirements.txt. No-op on Windows/macOS (pysqlite3 absent, and
# their bundled sqlite3 is new enough).
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

# Make the `app` package (under ./backend) importable when this module is
# imported from the repo-root Streamlit entrypoint.
_BACKEND = Path(__file__).resolve().parent / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app import store  # noqa: E402
from app.config import settings  # noqa: E402
from app.pipeline import (  # noqa: E402
    embed,
    ingest,
    report as report_export,
    risk,
    risk_kb,
)


def warmup() -> None:
    """Pre-load the sentence-transformer embedder once on the main thread.

    Mirrors the FastAPI startup hook: the first parallel /analyze otherwise has
    worker threads race to build the embedder, tripping PyTorch's meta-tensor
    guard. Also bootstraps the reference risk KB if any files are present.
    """
    try:
        embed.embed_texts(["warmup"])
    except Exception as e:  # pragma: no cover - best effort
        print(f"[warmup] embedder warmup failed: {e}")

    try:
        if not risk_kb.is_loaded() and settings.risk_kb_dir.exists():
            summary = risk_kb.ingest_folder(settings.risk_kb_dir)
            print(f"[risk_kb] bootstrap: {summary}")
    except Exception as e:  # pragma: no cover - best effort
        print(f"[risk_kb] bootstrap failed: {e}")


def groq_ready() -> bool:
    return bool(settings.groq_api_key)


def model_name() -> str:
    return settings.groq_model


def list_docs() -> list[dict[str, Any]]:
    return store.list_docs()


def get_doc(doc_id: str) -> dict[str, Any] | None:
    return store.get(doc_id)


def ingest_pdf_bytes(filename: str, data: bytes) -> dict[str, Any]:
    """Persist an uploaded PDF, ingest + embed it, and register it. Returns meta."""
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF uploads are supported.")

    dest = settings.upload_dir / filename
    dest.write_bytes(data)

    doc_id, chunks, pages, ocr_used = ingest.ingest_pdf(dest)
    indexed = embed.index_chunks(doc_id, chunks)

    final = settings.upload_dir / f"{doc_id}_{filename}"
    try:
        dest.rename(final)
    except OSError:
        import shutil

        shutil.copy2(dest, final)
        dest.unlink(missing_ok=True)

    store.register(doc_id, filename, pages, indexed, ocr_used)
    return {
        "doc_id": doc_id,
        "filename": filename,
        "pages": pages,
        "chunks": indexed,
        "ocr_used": ocr_used,
    }


def analyze(doc_id: str, max_chunks: int | None = None) -> dict[str, Any]:
    meta = store.get(doc_id)
    if not meta:
        raise KeyError("Unknown doc_id")
    rep = risk.analyze_document(doc_id, meta["filename"], max_chunks=max_chunks)
    store.save_report(doc_id, rep.model_dump())
    return rep.model_dump()


def query(doc_id: str, question: str, top_k: int | None = None) -> dict[str, Any]:
    meta = store.get(doc_id)
    if not meta:
        raise KeyError("Unknown doc_id")
    answer, retrieved = risk.answer_question(doc_id, question, top_k=top_k)
    citations = [
        {"chunk_id": c.chunk_id, "page": c.page, "excerpt": c.text[:400]}
        for c in retrieved
    ]
    return {"answer": answer, "citations": citations}


def export_report(doc_id: str, fmt: str = "pdf") -> tuple[bytes, str]:
    """Return (file_bytes, filename) for the exported report."""
    from app.models import RiskReport

    meta = store.get(doc_id)
    if not meta or not meta.get("report"):
        raise KeyError("No report yet — run analysis first.")
    rep = RiskReport(**meta["report"])

    fmt = fmt.lower()
    if fmt == "pdf":
        path = report_export.export_pdf(rep)
    elif fmt in ("docx", "word"):
        path = report_export.export_docx(rep)
    else:
        raise ValueError("fmt must be 'pdf' or 'docx'")
    return path.read_bytes(), path.name


def delete_doc(doc_id: str) -> None:
    meta = store.get(doc_id)
    if not meta:
        raise KeyError("Unknown doc_id")
    embed.delete_doc(doc_id)
    store.remove(doc_id)
    for p in settings.upload_dir.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)
    for p in settings.report_dir.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)
