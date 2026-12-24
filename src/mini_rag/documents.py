from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TextPart:
    document: str
    part: int
    text: str


def chunk_text(text: str, max_chars: int = 700, overlap: int = 80) -> list[str]:
    """Split text by words while keeping a small word overlap between parts."""
    words = text.split()
    if not words:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    result: list[str] = []
    start = 0
    while start < len(words):
        end = start
        size = 0
        while end < len(words):
            addition = len(words[end]) + (1 if end > start else 0)
            if end > start and size + addition > max_chars:
                break
            size += addition
            end += 1
        result.append(" ".join(words[start:end]))
        if end == len(words):
            break

        # Convert the character overlap to a conservative word overlap.
        overlap_words = 0
        overlap_size = 0
        for word in reversed(words[start:end]):
            next_size = overlap_size + len(word) + (1 if overlap_words else 0)
            if next_size > overlap:
                break
            overlap_size = next_size
            overlap_words += 1
        start = max(start + 1, end - overlap_words)
    return result


def load_parts(folder: Path, max_chars: int = 700, overlap: int = 80) -> list[TextPart]:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"documents folder does not exist: {folder}")

    parts: list[TextPart] = []
    for path in sorted(folder.rglob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for number, chunk in enumerate(chunk_text(text, max_chars=max_chars, overlap=overlap), start=1):
            parts.append(TextPart(document=str(path.relative_to(folder)), part=number, text=chunk))
    return parts
