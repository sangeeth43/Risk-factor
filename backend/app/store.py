from __future__ import annotations

import json
import threading
from typing import Any

from app.config import settings

_LOCK = threading.Lock()
_INDEX = settings.upload_dir / "_index.json"


def _read() -> dict[str, Any]:
    if not _INDEX.exists():
        return {}
    try:
        return json.loads(_INDEX.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write(data: dict[str, Any]) -> None:
    _INDEX.write_text(json.dumps(data, indent=2), encoding="utf-8")


def register(doc_id: str, filename: str, pages: int, chunks: int, ocr_used: bool) -> None:
    with _LOCK:
        data = _read()
        data[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "pages": pages,
            "chunks": chunks,
            "ocr_used": ocr_used,
            "report": None,
        }
        _write(data)


def save_report(doc_id: str, report: dict[str, Any]) -> None:
    with _LOCK:
        data = _read()
        if doc_id in data:
            data[doc_id]["report"] = report
            _write(data)


def get(doc_id: str) -> dict[str, Any] | None:
    return _read().get(doc_id)


def list_docs() -> list[dict[str, Any]]:
    return list(_read().values())


def remove(doc_id: str) -> None:
    with _LOCK:
        data = _read()
        data.pop(doc_id, None)
        _write(data)
