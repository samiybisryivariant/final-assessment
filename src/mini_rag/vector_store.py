from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
logging.getLogger("chromadb.telemetry.product.posthog").disabled = True
import chromadb
from chromadb.config import Settings as ChromaSettings

from .documents import TextPart


@dataclass(frozen=True)
class SearchHit:
    document: str
    part: int
    text: str
    distance: float


class VectorStore:
    def __init__(self, path: Path, collection_name: str):
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection_name = collection_name

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except ValueError as exc:
            if "does not exist" not in str(exc).lower():
                raise

    def collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_parts(self, parts: list[TextPart], embeddings: list[list[float]]) -> int:
        if len(parts) != len(embeddings):
            raise ValueError("parts and embeddings must have equal length")
        if not parts:
            return 0
        self.collection().add(
            ids=[f"part-{number}" for number in range(len(parts))],
            embeddings=embeddings,
            documents=[part.text for part in parts],
            metadatas=[{"document": part.document, "part": part.part} for part in parts],
        )
        return len(parts)

    def search(self, embedding: list[float], top_k: int, max_distance: float) -> list[SearchHit]:
        collection = self.collection()
        count = collection.count()
        if count == 0:
            return []
        result: dict[str, Any] = collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        hits: list[SearchHit] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            if float(distance) <= max_distance:
                hits.append(
                    SearchHit(
                        document=str(metadata["document"]),
                        part=int(metadata["part"]),
                        text=str(text),
                        distance=float(distance),
                    )
                )
        return hits
