from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings


class GroqError(RuntimeError):
    pass


# Backwards-compatible alias — older code/imports referred to OllamaError.
OllamaError = GroqError


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
def generate(
    prompt: str,
    system: str | None = None,
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 180.0,
    num_predict: int | None = None,
) -> str:
    """Call Groq's OpenAI-compatible chat completions endpoint.

    Keeps the same signature the rest of the pipeline expects (it was written
    against the old Ollama client): `num_predict` maps to `max_tokens` and
    `json_mode` enables Groq's JSON response format.
    """
    if not settings.groq_api_key:
        raise GroqError(
            "GROQ_API_KEY is not set. Add it to your environment, .env, or "
            "Streamlit secrets."
        )

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": settings.groq_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if num_predict is not None:
        payload["max_tokens"] = num_predict
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    url = f"{settings.groq_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.groq_api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(url, json=payload, headers=headers)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"] or ""
    except httpx.HTTPStatusError as e:
        # Surface Groq's error body — it explains rate limits / bad model names.
        detail = ""
        try:
            detail = e.response.text
        except Exception:
            pass
        raise GroqError(f"Groq call failed ({e.response.status_code}): {detail}") from e
    except httpx.HTTPError as e:
        raise GroqError(f"Groq call failed: {e}") from e
    except (KeyError, IndexError) as e:
        raise GroqError(f"Unexpected Groq response shape: {e}") from e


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
