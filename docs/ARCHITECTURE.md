# Архитектура локального RAG

## Компоненты

| Компонент | Ответственность |
|---|---|
| `documents.py` | читает UTF-8 TXT и делает chunks |
| `embeddings.py` | обращается к локальному Ollama embedding API |
| `vector_store.py` | сохраняет и ищет в Chroma |
| `service.py` | связывает indexing, retrieval и generation |
| `cli.py` | предоставляет `build` и `ask` |
| Ollama | embeddings и генерация |
| Chroma | локальное persistent vector store |

## Поток build

```mermaid
sequenceDiagram
    participant U as User
    participant C as CLI
    participant D as TXT folder
    participant E as Ollama embedding
    participant V as Chroma
    U->>C: build --documents
    C->>D: read TXT
    C->>E: batch text embeddings
    E-->>C: vectors
    C->>V: recreate educational collection
    V-->>U: built JSON
```

## Поток ask

```mermaid
sequenceDiagram
    participant U as User
    participant C as CLI
    participant E as Ollama embedding
    participant V as Chroma
    participant G as Ollama generation
    U->>C: ask --question
    C->>E: question embedding
    E-->>C: query vector
    C->>V: similarity search
    V-->>C: top passages above threshold
    alt context found
        C->>G: question + passages
        G-->>C: short answer
        C-->>U: supported JSON with evidence
    else no context
        C-->>U: not_supported JSON
    end
```

## Why local

Нет веб-сервера, удалённой базы, облачного API или ключей. На компьютере нужны Python, Chroma-зависимость и две Ollama-модели.
