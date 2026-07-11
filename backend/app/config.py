from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Groq (replaces local Ollama) ---
    groq_api_key: str = ""
    groq_model: str = "llama3-8b-8192"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chroma_dir: Path = Path("./data/chroma")
    upload_dir: Path = Path("./data/uploads")
    report_dir: Path = Path("./data/reports")

    # Reference risk knowledge base (RAG over prior risk assessments).
    # Relative path now (was a hardcoded Windows desktop path) — override
    # with RISK_KB_DIR env var if you want a different location.
    risk_kb_dir: Path = Path("./data/risk_kb")
    risk_kb_collection: str = "risk_kb"
    risk_kb_top_k: int = 4

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6

    # How many chunks to classify in parallel against Groq. Groq's API
    # handles concurrent requests fine; lower this if you hit rate limits
    # on the free tier.
    analyze_concurrency: int = 4

    # Cap tokens generated per classification — the JSON answer is short, so
    # this stops the model from rambling and cuts latency per call.
    num_predict: int = 256

    risk_categories: tuple[str, ...] = (
        "Financial",
        "Legal Liability",
        "Compliance",
        "Operational",
        "Confidentiality",
    )


settings = Settings()

for d in (settings.chroma_dir, settings.upload_dir, settings.report_dir, settings.risk_kb_dir):
    d.mkdir(parents=True, exist_ok=True)