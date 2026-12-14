"""Minimal Ollama client (local LLM, no paid API)."""

import httpx

from aml.config import settings


class LLMUnavailable(RuntimeError):
    pass


def chat(system: str, user: str, temperature: float = 0.1) -> str:
    payload = {
        "model": settings.ollama_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 8192},
    }
    try:
        r = httpx.post(f"{settings.ollama_base_url}/api/chat", json=payload,
                       timeout=settings.ollama_timeout)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise LLMUnavailable(f"Ollama not reachable at {settings.ollama_base_url}: {exc}") from exc
    return r.json()["message"]["content"]
