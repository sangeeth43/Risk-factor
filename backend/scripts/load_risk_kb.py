"""One-shot loader for the reference risk knowledge base.

Usage (from the backend folder, with the venv active):

    python -m scripts.load_risk_kb
    python -m scripts.load_risk_kb "C:\\path\\to\\risk_docs"

If no path is passed, falls back to settings.risk_kb_dir.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.config import settings
from app.pipeline import risk_kb


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else settings.risk_kb_dir
    print(f"Loading risk KB from: {folder}")
    summary = risk_kb.ingest_folder(folder)
    print(summary)
    return 0 if summary.get("entries", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
