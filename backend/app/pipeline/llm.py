from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings


class OllamaError(RuntimeError):
    pass


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
def generate(
    prompt: str,
    system: str | None = None,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 180.0,
    num_predict: int | None = None,
) -> str:
    options: dict[str, Any] = {"temperature": temperature}
    if num_predict is not None:
        options["num_predict"] = num_predict
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": options,
        # Keep the model resident between calls so each request skips reload.
        "keep_alive": "10m",
    }
    if system:
        payload["system"] = system
    if json_mode:
        payload["format"] = "json"

    url = f"{settings.ollama_base_url.rstrip('/')}/api/generate"
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(url, json=payload)
            r.raise_for_status()
            data = r.json()
            return data.get("response", "")
    except httpx.HTTPError as e:
        raise OllamaError(f"Ollama call failed: {e}") from e


def generate_json(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.1,
    num_predict: int | None = None,
) -> dict[str, Any]:
    raw = generate(
        prompt,
        system=system,
        json_mode=True,
        temperature=temperature,
        num_predict=num_predict,
    )
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise
