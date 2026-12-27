# RAG-Based Knowledge Assistant

![CI](https://github.com/shreshsakhare23/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-00599C)
![License](https://img.shields.io/badge/License-MIT-blue)

A modular Retrieval-Augmented Generation (RAG) API built with **LangChain** (`langchain-core` + `langchain-text-splitters`), **FAISS**, and **FastAPI**. It ingests documents, chunks text with overlap, indexes L2-normalized vectors in FAISS for cosine similarity search, returns **source-grounded answers with inline chunk citations**, and triggers an explicit **insufficient-context fallback** when retrieval confidence falls below threshold.

## Highlights

- **Zero-download local mode out of the box:** Defaults to a deterministic signed feature-hashing embedder (`HashedNgramEmbedder`) over word unigrams, word bigrams, and character trigrams so tests and local demos run instantly with zero API keys or large model downloads.
- **Optional neural embeddings:** Plug in `SentenceTransformerEmbedder("all-MiniLM-L6-v2")` via `pip install -e ".[neural]"`.
- **LangChain chunking:** Uses `RecursiveCharacterTextSplitter` and `Document` metadata propagation.
- **FAISS retrieval:** Uses `faiss.IndexFlatIP` on L2-normalized vectors for exact cosine similarity search, with clean rebuild support on updates and deletes.
- **Grounding & fallback:** Returns inline chunk citations (`doc_id#chunk-N`) and refuses to guess when the top similarity score is below `min_score`.

## Quick Start

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

### Run the FastAPI service

```bash
uvicorn rag_assistant.api:app --reload
```

Or with Docker:

```bash
docker build -t rag-knowledge-assistant .
docker run -p 8000:8000 rag-knowledge-assistant
```

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and indexed document count |
| `POST` | `/api/v1/ingest` | Ingest or update one or more documents |
| `GET` | `/api/v1/documents` | List indexed documents and chunk counts |
| `DELETE` | `/api/v1/documents/{doc_id}` | Remove a document and rebuild the FAISS index |
| `POST` | `/api/v1/query` | Retrieve top-k chunks and return grounded answer or fallback |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How should composite indexes be ordered in PostgreSQL?", "top_k": 3}'
```

## Project Structure

```text
src/rag_assistant/
  api.py          # FastAPI routes and sample doc preloading
  embeddings.py   # Offline hashed n-gram embedder & optional SentenceTransformer backend
  models.py       # Pydantic v2 request/response schemas
  pipeline.py     # LangChain splitter + FAISS index + grounded synthesis + fallback
sample_docs/
  fastapi_deployment.md
  postgres_indexing.md
tests/
  test_pipeline_and_api.py
```

## License

MIT — see [LICENSE](LICENSE).
