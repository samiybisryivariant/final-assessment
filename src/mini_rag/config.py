from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://127.0.0.1:11434"
    generation_model: str = "qwen3.5:4b"
    embedding_model: str = "qwen3-embedding:4b"
    vector_dir: Path = Path("data/vector_store")
    collection: str = "study_notes"
    top_k: int = 3
    max_distance: float = 0.45
    request_timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            ollama_url=os.getenv("OLLAMA_BASE_URL", cls.ollama_url).rstrip("/"),
            generation_model=os.getenv("OLLAMA_GENERATION_MODEL", cls.generation_model),
            embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", cls.embedding_model),
            vector_dir=Path(os.getenv("RAG_VECTOR_DIR", str(cls.vector_dir))),
            collection=os.getenv("RAG_COLLECTION", cls.collection),
            top_k=int(os.getenv("RAG_TOP_K", str(cls.top_k))),
            max_distance=float(os.getenv("RAG_MAX_DISTANCE", str(cls.max_distance))),
            request_timeout=float(os.getenv("OLLAMA_TIMEOUT", str(cls.request_timeout))),
        )
