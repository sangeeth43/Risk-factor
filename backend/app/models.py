from typing import Literal, Optional
from pydantic import BaseModel, Field


Severity = Literal["High", "Medium", "Low"]
RiskCategory = Literal[
    "Financial", "Legal Liability", "Compliance", "Operational", "Confidentiality"
]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    section: Optional[str] = None
    text: str


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
    ocr_used: bool


class RiskFinding(BaseModel):
    chunk_id: str
    page: int
    category: RiskCategory
    severity: Severity
    affected_party: Optional[str] = None
    rationale: str
    mitigation: str
    clause_excerpt: str


class RiskReport(BaseModel):
    doc_id: str
    filename: str
    findings: list[RiskFinding]
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    counts_by_severity: dict[str, int] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    doc_id: str
    question: str
    top_k: Optional[int] = None


class Citation(BaseModel):
    chunk_id: str
    page: int
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
