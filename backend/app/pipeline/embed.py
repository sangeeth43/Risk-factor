from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.models import Chunk


@lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(settings.embed_model)


@lru_cache(maxsize=1)
def _client() -> chromadb.api.ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _collection(doc_id: str):
    return _client().get_or_create_collection(
        name=f"doc_{doc_id}",
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = _embedder().encode(
        texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True
    )
    return [v.tolist() for v in vectors]


def index_chunks(doc_id: str, chunks: Iterable[Chunk]) -> int:
    chunks = list(chunks)
    if not chunks:
        return 0
    col = _collection(doc_id)
    embeddings = embed_texts([c.text for c in chunks])
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {"page": c.page, "section": c.section or "", "doc_id": c.doc_id}
            for c in chunks
        ],
    )
    return len(chunks)


def query(doc_id: str, question: str, top_k: int | None = None) -> list[Chunk]:
    k = top_k or settings.top_k
    col = _collection(doc_id)
    q_emb = embed_texts([question])[0]
    res = col.query(query_embeddings=[q_emb], n_results=k)

    out: list[Chunk] = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    for cid, text, meta in zip(ids, docs, metas):
        out.append(
            Chunk(
                chunk_id=cid,
                doc_id=meta.get("doc_id", doc_id),
                page=int(meta.get("page", 0)),
                section=meta.get("section") or None,
                text=text,
            )
        )
    return out


def list_chunks(doc_id: str, limit: int | None = None) -> list[Chunk]:
    col = _collection(doc_id)
    got = col.get(limit=limit) if limit else col.get()
    out: list[Chunk] = []
    for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        out.append(
            Chunk(
                chunk_id=cid,
                doc_id=meta.get("doc_id", doc_id),
                page=int(meta.get("page", 0)),
                section=meta.get("section") or None,
                text=text,
            )
        )
    out.sort(key=lambda c: (c.page, c.chunk_id))
    return out


def delete_doc(doc_id: str) -> None:
    try:
        _client().delete_collection(f"doc_{doc_id}")
    except Exception:
        pass
