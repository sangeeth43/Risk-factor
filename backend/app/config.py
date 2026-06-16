from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3:8b"

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chroma_dir: Path = Path("./data/chroma")
    upload_dir: Path = Path("./data/uploads")
    report_dir: Path = Path("./data/reports")

    # Reference risk knowledge base (RAG over prior risk assessments).
    risk_kb_dir: Path = Path("C:/Users/sange/OneDrive/Desktop/risk")
    risk_kb_collection: str = "risk_kb"
    risk_kb_top_k: int = 4

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6

    # How many chunks to classify in parallel against Ollama. Ollama serves
    # concurrent requests (see OLLAMA_NUM_PARALLEL on the server side — set it
    # to match this number for the bump to actually take effect).
    analyze_concurrency: int = 8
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

for d in (settings.chroma_dir, settings.upload_dir, settings.report_dir):
    d.mkdir(parents=True, exist_ok=True)
