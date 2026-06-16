from __future__ import annotations

import shutil

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app import store
from app.config import settings
from app.models import (
    Citation,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RiskReport,
)
from app.pipeline import embed, ingest, report as report_export, risk, risk_kb


app = FastAPI(title="Contract Risk Analysis System", version="0.1.0")


@app.on_event("startup")
def _bootstrap_risk_kb() -> None:
    # Pre-load the sentence-transformer embedder on the main thread. Otherwise
    # the first parallel /analyze call has multiple worker threads race to
    # construct it concurrently, which trips PyTorch's "meta tensor" guard
    # (Cannot copy out of meta tensor) and 500s the request.
    try:
        embed.embed_texts(["warmup"])
    except Exception as e:
        print(f"[startup] embedder warmup failed: {e}")

    # Auto-ingest the reference risk assessments on first launch so the
    # classifier always has known-risk context available.
    if risk_kb.is_loaded():
        return
    if not settings.risk_kb_dir.exists():
        return
    try:
        summary = risk_kb.ingest_folder(settings.risk_kb_dir)
        print(f"[risk_kb] bootstrap: {summary}")
    except Exception as e:
        print(f"[risk_kb] bootstrap failed: {e}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": settings.ollama_model}


@app.get("/risk-kb/status")
def risk_kb_status() -> dict:
    return {
        "loaded": risk_kb.is_loaded(),
        "folder": str(settings.risk_kb_dir),
        "collection": settings.risk_kb_collection,
        "top_k": settings.risk_kb_top_k,
    }


@app.post("/risk-kb/reload")
def risk_kb_reload() -> dict:
    return risk_kb.ingest_folder(settings.risk_kb_dir)


@app.post("/upload", response_model=IngestResponse)
async def upload(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    # Save to disk
    dest = settings.upload_dir / file.filename
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    doc_id, chunks, pages, ocr_used = ingest.ingest_pdf(dest)
    indexed = embed.index_chunks(doc_id, chunks)

    # Move file to a deterministic per-doc name to avoid collisions
    final = settings.upload_dir / f"{doc_id}_{file.filename}"
    try:
        dest.rename(final)
    except OSError:
        shutil.copy2(dest, final)
        dest.unlink(missing_ok=True)

    store.register(doc_id, file.filename, pages, indexed, ocr_used)

    return IngestResponse(
        doc_id=doc_id,
        filename=file.filename,
        pages=pages,
        chunks=indexed,
        ocr_used=ocr_used,
    )


@app.get("/docs/list")
def list_documents() -> list:
    return store.list_docs()


@app.delete("/docs/{doc_id}")
def delete_document(doc_id: str) -> dict:
    meta = store.get(doc_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown doc_id")
    embed.delete_doc(doc_id)
    store.remove(doc_id)
    for p in settings.upload_dir.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)
    for p in settings.report_dir.glob(f"{doc_id}_*"):
        p.unlink(missing_ok=True)
    return {"deleted": doc_id}


@app.post("/analyze/{doc_id}", response_model=RiskReport)
def analyze(doc_id: str, max_chunks: int | None = None) -> RiskReport:
    meta = store.get(doc_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown doc_id")
    rep = risk.analyze_document(doc_id, meta["filename"], max_chunks=max_chunks)
    store.save_report(doc_id, rep.model_dump())
    return rep


@app.get("/report/{doc_id}", response_model=RiskReport)
def get_report(doc_id: str) -> RiskReport:
    meta = store.get(doc_id)
    if not meta or not meta.get("report"):
        raise HTTPException(status_code=404, detail="No report yet — run /analyze first.")
    return RiskReport(**meta["report"])


@app.get("/report/{doc_id}/export")
def export_report(doc_id: str, fmt: str = "pdf") -> FileResponse:
    meta = store.get(doc_id)
    if not meta or not meta.get("report"):
        raise HTTPException(status_code=404, detail="No report yet — run /analyze first.")
    rep = RiskReport(**meta["report"])

    fmt = fmt.lower()
    if fmt == "pdf":
        path = report_export.export_pdf(rep)
        media = "application/pdf"
    elif fmt in ("docx", "word"):
        path = report_export.export_docx(rep)
        media = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        raise HTTPException(status_code=400, detail="fmt must be 'pdf' or 'docx'")

    return FileResponse(path=path, media_type=media, filename=path.name)


@app.post("/query", response_model=QueryResponse)
def query_doc(req: QueryRequest) -> QueryResponse:
    meta = store.get(req.doc_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown doc_id")
    answer, retrieved = risk.answer_question(req.doc_id, req.question, top_k=req.top_k)
    citations = [
        Citation(chunk_id=c.chunk_id, page=c.page, excerpt=c.text[:400])
        for c in retrieved
    ]
    return QueryResponse(answer=answer, citations=citations)
