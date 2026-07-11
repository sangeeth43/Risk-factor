"""Contract Risk Analysis — single-app Streamlit deployment.

This is the merged entrypoint for Streamlit Community Cloud. It runs the whole
pipeline (PDF ingest + OCR -> embeddings -> ChromaDB -> Groq LLM -> report
export) in-process, so no separate FastAPI backend is needed.

Secrets (at minimum GROQ_API_KEY) are read from Streamlit secrets and bridged
into the environment before the config-bound pipeline modules are imported.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Contract Risk Analysis",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Bridge Streamlit secrets into the environment BEFORE importing the
# pipeline. `backend/app/config.py` builds its Settings() (reading env vars) at
# import time, so these must be set first. ---
_SECRET_KEYS = (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GROQ_BASE_URL",
    "EMBED_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "ANALYZE_CONCURRENCY",
    "NUM_PREDICT",
    "CHROMA_DIR",
    "UPLOAD_DIR",
    "REPORT_DIR",
    "RISK_KB_DIR",
    "TESSERACT_CMD",
)


def _bridge_secrets() -> None:
    try:
        available = dict(st.secrets)
    except Exception:
        available = {}
    for key in _SECRET_KEYS:
        if key in available and not os.environ.get(key):
            os.environ[key] = str(available[key])


_bridge_secrets()

import contract_service as svc  # noqa: E402  (import after secrets bridged)


@st.cache_resource(show_spinner="Loading embedding model (first run only)…")
def _boot() -> bool:
    svc.warmup()
    return True


SEV_COLOR = {"High": "#b91c1c", "Medium": "#b45309", "Low": "#1d4ed8"}
SEV_BG = {"High": "#fee2e2", "Medium": "#fef3c7", "Low": "#dbeafe"}
SEV_ORDER = ["High", "Medium", "Low"]


st.markdown(
    """
<style>
/* Page rhythm */
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }

/* Hero header */
.cras-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #334155 100%);
    color: #f8fafc;
    padding: 1.5rem 1.75rem;
    border-radius: 14px;
    margin-bottom: 1.5rem;
    box-shadow: 0 1px 3px rgba(15,23,42,.08);
}
.cras-hero h1 { color: #f8fafc; margin: 0; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.01em; }
.cras-hero p  { color: #cbd5e1; margin: .35rem 0 0; font-size: .92rem; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    padding: 1rem 1.1rem;
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
[data-testid="stMetricLabel"] { color: #64748b; font-weight: 500; }
[data-testid="stMetricValue"] { color: #0f172a; font-weight: 700; }

/* Severity chips */
.sev-chip {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .02em;
    text-transform: uppercase;
    line-height: 1.4;
}
.sev-High   { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }
.sev-Medium { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.sev-Low    { background: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; }

/* Category pill */
.cat-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 6px;
    font-size: .78rem;
    font-weight: 500;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    margin-right: .35rem;
}
.page-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: .75rem;
    color: #64748b;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
}

/* Finding cards (expanders) */
div[data-testid="stExpander"] {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    margin-bottom: .55rem;
    box-shadow: 0 1px 2px rgba(15,23,42,.03);
}
div[data-testid="stExpander"] summary {
    padding: .75rem 1rem !important;
    font-weight: 500;
}
div[data-testid="stExpander"] summary:hover { background: #f8fafc; }

/* Severity-tinted left border for cards via wrapper class */
.sev-card-High   div[data-testid="stExpander"] { border-left: 4px solid #dc2626 !important; }
.sev-card-Medium div[data-testid="stExpander"] { border-left: 4px solid #d97706 !important; }
.sev-card-Low    div[data-testid="stExpander"] { border-left: 4px solid #2563eb !important; }

/* Tabs */
button[data-baseweb="tab"] { font-weight: 500; }

/* Sidebar */
[data-testid="stSidebar"] { background: #f8fafc; border-right: 1px solid #e2e8f0; }
[data-testid="stSidebar"] h2 { font-size: 1rem; color: #475569; font-weight: 600; letter-spacing: .02em; text-transform: uppercase; }

/* Buttons */
.stButton button[kind="primary"] {
    background: #0f172a;
    border: 1px solid #0f172a;
}
.stButton button[kind="primary"]:hover {
    background: #1e293b;
    border-color: #1e293b;
}

/* Q&A answer block */
.qa-answer {
    background: #f8fafc;
    border-left: 4px solid #0f172a;
    padding: .9rem 1.1rem;
    border-radius: 8px;
    margin: .5rem 0 1rem;
    color: #0f172a;
    line-height: 1.55;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="cras-hero">
  <h1>📑 Contract Risk Analysis</h1>
  <p>Open-source LLM pipeline — Llama 3 via Groq · ChromaDB · Retrieval-augmented review</p>
</div>
""",
    unsafe_allow_html=True,
)


def sev_chip(sev: str) -> str:
    return f'<span class="sev-chip sev-{sev}">{sev}</span>'


def fetch_docs() -> list[dict[str, Any]]:
    try:
        return svc.list_docs()
    except Exception as e:
        st.error(f"Failed to read document index: {e}")
        return []


def status_badge() -> None:
    if svc.groq_ready():
        st.sidebar.success(f"Groq OK — model: {svc.model_name()}")
    else:
        st.sidebar.error(
            "GROQ_API_KEY not set. Add it in Streamlit secrets "
            "(Manage app → Settings → Secrets)."
        )


# Load models once (cached across reruns).
_boot()


# Sidebar
with st.sidebar:
    st.header("Status")
    status_badge()
    st.divider()
    st.header("Upload contract")
    uploaded = st.file_uploader("PDF (digital or scanned)", type=["pdf"])
    if uploaded and st.button("Ingest", type="primary"):
        with st.spinner("Extracting, OCR (if needed), chunking, embedding..."):
            try:
                meta = svc.ingest_pdf_bytes(uploaded.name, uploaded.getvalue())
                st.success(
                    f"Indexed {meta['chunks']} chunks across {meta['pages']} pages "
                    f"(OCR: {'yes' if meta['ocr_used'] else 'no'})"
                )
            except Exception as e:
                st.error(f"Upload failed: {e}")

docs = fetch_docs()
if not docs:
    st.info("Upload a contract PDF on the left to begin.")
    st.stop()

doc_labels = {f"{d['filename']} ({d['doc_id']})": d for d in docs}
selected_label = st.selectbox("Select a document", list(doc_labels.keys()))
doc = doc_labels[selected_label]
doc_id = doc["doc_id"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pages", doc["pages"])
c2.metric("Chunks", doc["chunks"])
c3.metric("OCR used", "Yes" if doc["ocr_used"] else "No")
c4.metric("Risks found", len((doc.get("report") or {}).get("findings", [])) if doc.get("report") else "—")

tab_risk, tab_qa, tab_manage = st.tabs(["Risk analysis", "Q&A", "Manage"])


with tab_risk:
    colA, colB, colC = st.columns([1, 1, 2])
    with colA:
        max_chunks = st.number_input("Max chunks to scan (0 = all)", min_value=0, value=0, step=10)
    with colB:
        run = st.button("Run risk analysis", type="primary")
    if run:
        mc = None if max_chunks == 0 else int(max_chunks)
        with st.spinner("Llama (via Groq) is classifying clauses... this can take a while for large contracts."):
            try:
                svc.analyze(doc_id, max_chunks=mc)
                st.success("Analysis complete.")
                doc = svc.get_doc(doc_id) or doc
            except Exception as e:
                st.error(f"Analysis failed: {e}")

    report = doc.get("report")
    if not report:
        st.info("No report yet — click 'Run risk analysis'.")
    else:
        findings = report.get("findings", [])
        if not findings:
            st.success("No material risks detected.")
        else:
            s1, s2 = st.columns(2)
            with s1:
                st.subheader("By category")
                cat_df = pd.DataFrame(
                    [(k, v) for k, v in report.get("counts_by_category", {}).items()],
                    columns=["Category", "Count"],
                )
                if not cat_df.empty:
                    st.bar_chart(cat_df.set_index("Category"))
            with s2:
                st.subheader("By severity")
                sev_df = pd.DataFrame(
                    [(k, v) for k, v in report.get("counts_by_severity", {}).items()],
                    columns=["Severity", "Count"],
                )
                if not sev_df.empty:
                    st.bar_chart(sev_df.set_index("Severity"))

            st.subheader("Findings")
            categories = sorted({f["category"] for f in findings})
            severities = ["High", "Medium", "Low"]
            f_cat = st.multiselect("Filter category", categories, default=categories)
            f_sev = st.multiselect("Filter severity", severities, default=severities)
            shown = [f for f in findings if f["category"] in f_cat and f["severity"] in f_sev]
            shown.sort(key=lambda f: (severities.index(f["severity"]), f["page"]))

            for i, f in enumerate(shown, 1):
                sev = f["severity"]
                st.markdown(f'<div class="sev-card-{sev}">', unsafe_allow_html=True)
                header = (
                    f"#{i} · {f['category']}  ·  "
                    f"{sev.upper()}  ·  page {f['page']}"
                )
                with st.expander(header, expanded=False):
                    st.markdown(
                        f'{sev_chip(sev)} '
                        f'<span class="cat-pill">{f["category"]}</span>'
                        f'<span class="page-pill">page {f["page"]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    if f.get("affected_party"):
                        st.markdown(f"**Affected party:** {f['affected_party']}")
                    st.markdown(f"**Rationale:** {f['rationale']}")
                    st.markdown(f"**Mitigation:** {f['mitigation']}")
                    st.markdown("**Clause excerpt:**")
                    st.code(f["clause_excerpt"], language="text")
                st.markdown('</div>', unsafe_allow_html=True)

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                try:
                    pdf_bytes, pdf_name = svc.export_report(doc_id, "pdf")
                    st.download_button(
                        "Download PDF report",
                        data=pdf_bytes,
                        file_name=pdf_name,
                        mime="application/pdf",
                    )
                except Exception as e:
                    st.error(f"PDF export failed: {e}")
            with d2:
                try:
                    docx_bytes, docx_name = svc.export_report(doc_id, "docx")
                    st.download_button(
                        "Download Word report",
                        data=docx_bytes,
                        file_name=docx_name,
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                except Exception as e:
                    st.error(f"DOCX export failed: {e}")


with tab_qa:
    st.write("Ask a natural-language question about this contract.")
    question = st.text_input("Question", placeholder="What is the termination notice period?")
    top_k = st.slider("Excerpts to retrieve", 3, 12, 6)
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Searching contract..."):
            try:
                data = svc.query(doc_id, question, top_k=top_k)
                st.markdown("### Answer")
                st.markdown(
                    f'<div class="qa-answer">{data["answer"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown("### Cited excerpts")
                for i, c in enumerate(data["citations"], 1):
                    with st.expander(f"[#{i}] page {c['page']} — chunk {c['chunk_id']}"):
                        st.code(c["excerpt"], language="text")
            except Exception as e:
                st.error(f"Query failed: {e}")


with tab_manage:
    st.write("Indexed documents:")
    df = pd.DataFrame(
        [
            {
                "doc_id": d["doc_id"],
                "filename": d["filename"],
                "pages": d["pages"],
                "chunks": d["chunks"],
                "ocr_used": d["ocr_used"],
                "has_report": bool(d.get("report")),
            }
            for d in docs
        ]
    )
    st.dataframe(df, use_container_width=True)

    st.divider()
    del_id = st.text_input("Delete doc_id")
    if st.button("Delete", type="secondary") and del_id.strip():
        try:
            svc.delete_doc(del_id.strip())
            st.success(f"Deleted {del_id}")
            st.rerun()
        except Exception as e:
            st.error(f"Delete failed: {e}")
