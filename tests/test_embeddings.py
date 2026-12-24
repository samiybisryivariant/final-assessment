from mini_rag.embeddings import OllamaClient, OllamaError


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        return FakeResponse(self.payload)


def test_embedding_client_uses_batch_api():
    session = FakeSession({"embeddings": [[1.0, 2.0], [3.0, 4.0]]})
    client = OllamaClient("http://ollama", session=session)

    result = client.embed("embed-model", ["one", "two"])

    assert result == [[1.0, 2.0], [3.0, 4.0]]
    assert session.calls[0][0] == "http://ollama/api/embed"
    assert session.calls[0][1]["input"] == ["one", "two"]


def test_embedding_client_rejects_bad_shape():
    client = OllamaClient("http://ollama", session=FakeSession({"embeddings": []}))

    try:
        client.embed("embed-model", ["one"])
    except OllamaError as exc:
        assert "unexpected shape" in str(exc)
    else:
        raise AssertionError("expected OllamaError")
