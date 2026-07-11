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

## Deploy to Streamlit Community Cloud (single app)

The whole pipeline now runs **in one Streamlit process** — no separate FastAPI
backend to host. The LLM is Groq (a cloud API), and OCR uses the `tesseract-ocr`
system package. Entry point: [`streamlit_app.py`](streamlit_app.py).

Deploy files at the repo root:

| File                       | Purpose                                            |
| -------------------------- | -------------------------------------------------- |
| `streamlit_app.py`         | Merged UI + pipeline (calls `contract_service.py`) |
| `contract_service.py`      | In-process wrappers around `backend/app` pipeline  |
| `requirements.txt`         | Python deps for the deployed app                   |
| `packages.txt`             | apt packages (`tesseract-ocr`)                     |
| `.streamlit/config.toml`   | Theme + upload size                                |
| `.streamlit/secrets.toml`  | **Local only** (git-ignored) — Groq key            |

**Steps:**

1. Get a Groq API key at <https://console.groq.com/keys>.
2. Push this repo to GitHub.
3. Go to <https://share.streamlit.io> → **Create app** → pick this repo/branch.
4. Set **Main file path** to `streamlit_app.py`.
5. Under **Advanced settings → Secrets**, paste:
   ```toml
   GROQ_API_KEY = "gsk_...your key..."
   GROQ_MODEL = "llama-3.1-8b-instant"
   ```
6. Deploy. First boot installs torch + downloads the MiniLM embedder (a few
   minutes); later boots are fast.

**Run the merged app locally:**

```powershell
pip install -r requirements.txt
# put your key in .streamlit/secrets.toml (see .streamlit/secrets.toml.example)
streamlit run streamlit_app.py
```

> Note: on Streamlit Community Cloud the `data/` directory (uploads, ChromaDB,
> reports) is **ephemeral** — it resets when the app restarts. For durable
> storage, point `CHROMA_DIR` / `UPLOAD_DIR` at a mounted volume or external
> store. Tesseract OCR only triggers on image-only (scanned) pages.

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
