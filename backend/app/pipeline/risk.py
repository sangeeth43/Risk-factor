from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from app.config import settings
from app.models import Chunk, RiskFinding, RiskReport
from app.pipeline import embed, risk_kb
from app.pipeline.llm import generate_json


_PLACEHOLDER_RE = re.compile(r"[\(\[]\s*Insert[^\)\]]*[\)\]]", re.IGNORECASE)
_DOT_RUN_RE = re.compile(r"\.{4,}")


def _is_skip_candidate(text: str) -> bool:
    """Cheaply decide a chunk can't carry a material risk — skip the LLM call.

    Conservative: false negatives (skipping a real risk) are worse than false
    positives, so the thresholds err on the side of sending borderline chunks
    to the model.
    """
    stripped = text.strip()
    if len(stripped) < 200:
        return True

    collapsed = re.sub(r"\s+", " ", stripped)
    n = len(collapsed)
    if n == 0:
        return True

    # Mostly fill-in placeholders like "(Insert Subcontractor's name)" — cover
    # pages, schedule headers, signature blocks.
    placeholder_chars = sum(len(m.group()) for m in _PLACEHOLDER_RE.finditer(collapsed))
    if placeholder_chars / n > 0.30:
        return True

    # TOC dot leaders ("Section 4 ........ 12")
    dot_chars = sum(len(m.group()) for m in _DOT_RUN_RE.finditer(collapsed))
    if dot_chars / n > 0.10:
        return True

    # Mostly digits/punctuation (page footers, table indices)
    alpha = sum(1 for c in collapsed if c.isalpha())
    if alpha / n < 0.45:
        return True

    return False


RISK_SYSTEM = (
    "You are a senior contract risk analyst. You only output valid JSON. "
    "You read contract clauses and identify risks across these categories: "
    + ", ".join(settings.risk_categories)
    + ". You draw on a knowledge base of prior risk assessments to recognise "
    "known risk patterns, but you only flag a risk if it is supported by the "
    "clause text itself. You are concise, precise, and never invent facts."
)


CLASSIFY_PROMPT = """Analyze the following contract clause and decide whether it contains a material risk.

Return a JSON object with this exact shape:
{{
  "is_risk": boolean,
  "category": one of [{categories}] or null,
  "severity": one of ["High","Medium","Low"] or null,
  "affected_party": string or null,
  "rationale": string (<= 40 words, must reference the clause),
  "mitigation": string (<= 40 words, concrete redline or negotiation step)
}}

If the clause is purely boilerplate / definitions / no material risk, set is_risk=false and leave other fields null.

KNOWN RISK PATTERNS (from prior risk assessments — use as reference; do NOT
invent risks not actually present in the clause):
{kb}

CLAUSE (page {page}{section_part}):
\"\"\"
{text}
\"\"\"
"""


QA_SYSTEM = (
    "You answer questions strictly from the provided contract excerpts. "
    "If the answer is not in the excerpts, say you cannot find it. "
    "Always cite which excerpt numbers support each statement, like [#1], [#3]."
)


QA_PROMPT = """Question: {question}

Excerpts:
{excerpts}

Answer concisely, citing excerpt numbers like [#1]."""


def _build_excerpts(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        sec = f" — {c.section}" if c.section else ""
        parts.append(f"[#{i}] (page {c.page}{sec})\n{c.text}")
    return "\n\n".join(parts)


def classify_chunk(chunk: Chunk) -> RiskFinding | None:
    section_part = f", section: {chunk.section}" if chunk.section else ""
    kb_hits = risk_kb.query(chunk.text)
    kb_block = risk_kb.format_for_prompt(kb_hits) or "(no reference patterns retrieved)"
    prompt = CLASSIFY_PROMPT.format(
        categories=", ".join(f'"{c}"' for c in settings.risk_categories),
        page=chunk.page,
        section_part=section_part,
        text=chunk.text[:2000],
        kb=kb_block,
    )
    try:
        data = generate_json(prompt, system=RISK_SYSTEM, num_predict=settings.num_predict)
    except Exception:
        return None

    if not data.get("is_risk"):
        return None

    category = data.get("category")
    severity = data.get("severity")
    if category not in settings.risk_categories or severity not in ("High", "Medium", "Low"):
        return None

    return RiskFinding(
        chunk_id=chunk.chunk_id,
        page=chunk.page,
        category=category,
        severity=severity,
        affected_party=data.get("affected_party"),
        rationale=(data.get("rationale") or "").strip(),
        mitigation=(data.get("mitigation") or "").strip(),
        clause_excerpt=chunk.text[:500],
    )


def analyze_document(doc_id: str, filename: str, max_chunks: int | None = None) -> RiskReport:
    chunks = embed.list_chunks(doc_id, limit=max_chunks)

    # Drop chunks that obviously can't carry a material risk before paying the
    # LLM round-trip. A 109-page contract has ~30-60% boilerplate (TOC, cover,
    # signature blocks, placeholder schedules) — filtering them cuts wall-time
    # roughly in proportion.
    candidates = [c for c in chunks if not _is_skip_candidate(c.text)]
    print(
        f"[analyze] doc={doc_id} total={len(chunks)} after_filter={len(candidates)} "
        f"skipped={len(chunks) - len(candidates)}"
    )

    # Classify chunks concurrently — each call is an independent, blocking HTTP
    # round-trip to Ollama, so threads let several run at once. ThreadPoolExecutor
    # .map preserves input order, keeping findings in page order.
    workers = max(1, min(settings.analyze_concurrency, len(candidates) or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(classify_chunk, candidates)
    findings: list[RiskFinding] = [f for f in results if f]

    cat_counts = Counter(f.category for f in findings)
    sev_counts = Counter(f.severity for f in findings)
    return RiskReport(
        doc_id=doc_id,
        filename=filename,
        findings=findings,
        counts_by_category=dict(cat_counts),
        counts_by_severity=dict(sev_counts),
    )


def answer_question(doc_id: str, question: str, top_k: int | None = None) -> tuple[str, list[Chunk]]:
    retrieved = embed.query(doc_id, question, top_k=top_k)
    if not retrieved:
        return ("No content indexed for this document.", [])
    prompt = QA_PROMPT.format(question=question, excerpts=_build_excerpts(retrieved))
    from app.pipeline.llm import generate

    try:
        answer = generate(prompt, system=QA_SYSTEM, temperature=0.1)
    except Exception as e:
        answer = f"LLM error: {e}"
    return answer.strip(), retrieved
