from pathlib import Path

from mini_rag.config import Settings
from mini_rag.service import RAGService


class FakeOllama:
    def embed(self, model: str, inputs: list[str]) -> list[list[float]]:
        return [[float("holiday" in text.lower()), float("car" in text.lower()), 1.0] for text in inputs]

    def generate(self, model: str, prompt: str) -> str:
        assert "holiday" in prompt.lower()
        return "В документе указано правило об отпуске."


def test_build_and_ask_use_local_vector_store(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Holiday leave is 28 calendar days.", encoding="utf-8")
    settings = Settings(vector_dir=tmp_path / "vectors", max_distance=0.8)
    service = RAGService(settings, ollama=FakeOllama())

    built = service.build(docs)
    answer = service.ask("How many holiday days?")

    assert built["status"] == "built"
    assert built["parts"] == 1
    assert answer["status"] == "supported"
    assert answer["evidence"][0]["document"] == "guide.txt"


def test_unknown_question_returns_controlled_refusal(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("Holiday leave is 28 calendar days.", encoding="utf-8")
    settings = Settings(vector_dir=tmp_path / "vectors", max_distance=0.01)
    service = RAGService(settings, ollama=FakeOllama())
    service.build(docs)

    answer = service.ask("What is the price of a car?")

    assert answer["status"] == "not_supported"
    assert answer["evidence"] == []
