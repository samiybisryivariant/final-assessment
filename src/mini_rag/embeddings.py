from __future__ import annotations

from typing import Any

import requests


class OllamaError(RuntimeError):
    """An expected local Ollama failure."""


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 60.0, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        try:
            response = self.session.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": inputs},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OllamaError(f"embedding request failed: {exc}") from exc

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise OllamaError("embedding response has an unexpected shape")
        return embeddings

    def generate(self, model: str, prompt: str) -> str:
        try:
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OllamaError(f"generation request failed: {exc}") from exc

        answer = payload.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise OllamaError("generation response has no text")
        return answer.strip()
