from pathlib import Path

from fastapi.testclient import TestClient

from rag_assistant.api import create_app
from rag_assistant.models import DocumentInput
from rag_assistant.pipeline import INSUFFICIENT_CONTEXT_MSG, RAGPipeline


def test_pipeline_ingest_retrieve_and_cite():
    pipeline = RAGPipeline(chunk_size=220, chunk_overlap=40)
    res = pipeline.ingest(
        [
            DocumentInput(
                doc_id="pg-guide",
                title="PostgreSQL Indexing Guide",
                content=(
                    "B-tree indexes accelerate equality and range queries. "
                    "In composite indexes, put equality columns before range columns."
                ),
            ),
            DocumentInput(
                doc_id="docker-guide",
                title="Docker Best Practices",
                content=(
                    "Use multi-stage builds and slim base images to shrink container size "
                    "and reduce attack surface."
                ),
            ),
        ]
    )
    assert res.total_documents == 2
    assert res.total_chunks >= 2

    answer = pipeline.query("How should I order columns in a PostgreSQL composite index?")
    assert answer.grounded is True
    assert answer.fallback_triggered is False
    assert answer.citations[0].doc_id == "pg-guide"
    assert "pg-guide#chunk-" in answer.answer


def test_pipeline_triggers_fallback_for_unrelated_question():
    pipeline = RAGPipeline()
    pipeline.ingest(
        [
            DocumentInput(
                doc_id="api",
                title="REST APIs",
                content="Use HTTP 201 for created resources and HTTP 404 when missing.",
            )
        ]
    )
    answer = pipeline.query("What is the recipe for sourdough bread?", min_score=0.3)
    assert answer.grounded is False
    assert answer.fallback_triggered is True
    assert answer.citations == []
    assert answer.answer == INSUFFICIENT_CONTEXT_MSG


def test_pipeline_delete_rebuilds_index():
    pipeline = RAGPipeline()
    pipeline.ingest(
        [
            DocumentInput(doc_id="d1", title="Redis", content="Redis caches keys in memory."),
            DocumentInput(doc_id="d2", title="Nginx", content="Nginx routes HTTP traffic."),
        ]
    )
    assert pipeline.delete_document("d1") is True
    assert pipeline.delete_document("missing") is False
    assert [d.doc_id for d in pipeline.list_documents()] == ["d2"]


def test_api_end_to_end(tmp_path: Path):
    (tmp_path / "notes.md").write_text(
        "# CI Pipelines\n\nRun ruff linting and pytest suites on every pull request.",
        encoding="utf-8",
    )
    app = create_app(sample_docs_dir=tmp_path)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok", "indexed_documents": 1}
    assert len(client.get("/api/v1/documents").json()) == 1

    q = client.post("/api/v1/query", json={"question": "What checks run in CI pipelines?"})
    assert q.status_code == 200
    body = q.json()
    assert body["grounded"] is True
    assert body["citations"][0]["doc_id"] == "notes"

    ing = client.post(
        "/api/v1/ingest",
        json={
            "documents": [
                {
                    "doc_id": "auth",
                    "title": "JWT Security",
                    "content": "Always verify token signatures and expiration claims.",
                }
            ]
        },
    )
    assert ing.status_code == 200
    assert ing.json()["total_documents"] == 2

    assert client.delete("/api/v1/documents/auth").status_code == 200
    assert client.delete("/api/v1/documents/auth").status_code == 404
