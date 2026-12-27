"""FastAPI service wrapping the LangChain + FAISS RAG knowledge assistant."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from rag_assistant.models import (
    DocumentSummary,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag_assistant.pipeline import RAGPipeline


def create_app(sample_docs_dir: str | Path | None = None) -> FastAPI:
    """Create the FastAPI application and optionally preload sample docs."""
    pipeline = RAGPipeline()
    if sample_docs_dir is not None and Path(sample_docs_dir).is_dir():
        pipeline.ingest_directory(sample_docs_dir)

    app = FastAPI(
        title="RAG-Based Knowledge Assistant",
        version="0.1.0",
        description="Document ingestion, LangChain chunking, FAISS semantic retrieval, "
        "citation-grounded Q&A, and insufficient-context fallback.",
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "indexed_documents": len(pipeline.list_documents()),
        }

    @app.post("/api/v1/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        return pipeline.ingest(request.documents)

    @app.get("/api/v1/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return pipeline.list_documents()

    @app.delete("/api/v1/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, str]:
        removed = pipeline.delete_document(doc_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": doc_id}

    @app.post("/api/v1/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        return pipeline.query(
            question=request.question,
            top_k=request.top_k,
            min_score=request.min_score,
        )

    return app


_DEFAULT_SAMPLE_DOCS = Path(__file__).resolve().parents[2] / "sample_docs"
app = create_app(sample_docs_dir=_DEFAULT_SAMPLE_DOCS)
