# Contract Risk Analysis System

Open-source LLM pipeline for legal-contract risk detection and mitigation. Self-hosted, no proprietary APIs.

**Stack:** PyMuPDF + Tesseract OCR -> sentence-transformers -> ChromaDB -> Llama 3 (Ollama) -> FastAPI + Streamlit.

---

## Architecture

```
PDF -> [Stage 1 ingest.py]  parse + OCR + chunk
     -> [Stage 2 embed.py]   MiniLM-L6-v2 -> ChromaDB
     -> [Stage 3 risk.py]    Llama 3 8B via Ollama  -> structured RiskFindings
     -> [Stage 4 report.py]  PDF / DOCX export
     -> [API main.py]        FastAPI  ->  Streamlit UI
```

Risk categories: Financial, Legal Liability, Compliance, Operational, Confidentiality. Severity: High / Medium / Low.

---

## Quick start (local, with Ollama already running)

Prerequisites:
- Python 3.11+
- [Ollama](https://ollama.com/) running on `localhost:11434`
- Tesseract OCR binary on PATH (only needed for scanned PDFs)
  - Windows: install from https://github.com/UB-Mannheim/tesseract/wiki

```powershell
# 1. Pull the model
ollama pull llama3:8b

# 2. Backend
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 3. Frontend (new terminal)
cd frontend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

---

## Quick start (Docker Compose)

```powershell
docker compose up --build
# In a separate terminal, pull the model once:
docker exec -it cras-ollama ollama pull llama3:8b
```

- Frontend: http://localhost:8501
- Backend: http://localhost:8000/docs (Swagger)
- Ollama: http://localhost:11434

For GPU acceleration, uncomment the `deploy.resources` block under `ollama` in [docker-compose.yml](docker-compose.yml).

---

## API

| Method | Endpoint                       | Purpose                                          |
| ------ | ------------------------------ | ------------------------------------------------ |
| POST   | `/upload`                      | Upload a PDF -> ingest + embed + index           |
| GET    | `/docs/list`                   | List indexed documents                           |
| DELETE | `/docs/{doc_id}`               | Remove a document and its index                  |
| POST   | `/analyze/{doc_id}`            | Run Llama risk classification across all chunks  |
| GET    | `/report/{doc_id}`             | Return the latest structured risk report (JSON)  |
| GET    | `/report/{doc_id}/export?fmt=` | Download PDF (`fmt=pdf`) or Word (`fmt=docx`)    |
| POST   | `/query`                       | Natural-language Q&A with citations              |

---

## Configuration

Copy `.env.example` to `.env` and tune. Key knobs:

| Variable           | Default                                          | Notes                                  |
| ------------------ | ------------------------------------------------ | -------------------------------------- |
| `OLLAMA_MODEL`     | `llama3:8b`                                      | Switch to `llama3:70b` for higher acc. |
| `EMBED_MODEL`      | `sentence-transformers/all-MiniLM-L6-v2`         | Any sentence-transformers model.       |
| `CHUNK_SIZE`       | `900`                                            | Characters per chunk.                  |
| `CHUNK_OVERLAP`    | `150`                                            | Overlap to preserve clause context.    |
| `TOP_K`            | `6`                                              | Excerpts retrieved per Q&A.            |

---

## Project layout

```
backend/
  app/
    main.py              FastAPI entrypoint
    config.py            Settings (env-driven)
    models.py            Pydantic schemas
    store.py             On-disk doc index (data/uploads/_index.json)
    pipeline/
      ingest.py          PyMuPDF + Tesseract OCR + clause-aware chunking
      embed.py           sentence-transformers + ChromaDB persistence
      llm.py             Ollama HTTP client (with retry + JSON mode)
      risk.py            Risk classification + RAG Q&A
      report.py          PDF (reportlab) + DOCX (python-docx) export
frontend/
  app.py                 Streamlit UI (upload, analyze, Q&A, export)
data/                    Mounted volume: uploads, chroma db, reports
docker-compose.yml       ollama + backend + frontend
```

---

## Known limitations / roadmap (per proposal phases)

- **Phase 3 tuning** pending Davis' processed risk samples — current prompts are zero-shot.
- **70B model** requires multi-GPU / cloud (GCP A100 or AWS p4d). Local 8B is the default.
- **Reranking** not yet enabled — LlamaIndex/`bge-reranker` slot exists in [embed.py](backend/app/pipeline/embed.py) for a future drop-in.
- **PaddleOCR** alternative path is documented but not wired — Tesseract is the default.
- **Authentication** intentionally omitted at this scaffold stage.
