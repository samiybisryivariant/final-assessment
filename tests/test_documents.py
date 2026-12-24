from mini_rag.documents import chunk_text


def test_chunk_text_keeps_small_document_as_one_piece():
    assert chunk_text("A short note.", max_chars=100) == ["A short note."]


def test_chunk_text_splits_long_document_with_stable_order():
    text = "one two three four five six"
    chunks = chunk_text(text, max_chars=15, overlap=5)

    assert chunks == ["one two three", "three four five", "five six"]
