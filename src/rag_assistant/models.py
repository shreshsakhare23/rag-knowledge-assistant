"""Pydantic schemas for document ingestion, retrieval, citations, and query responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    """Input document to chunk, embed, and store in the FAISS index."""

    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Batch document ingestion payload."""

    documents: list[DocumentInput] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    """Summary of ingested documents and generated chunks."""

    ingested_documents: int
    chunks_added: int
    total_documents: int
    total_chunks: int


class DocumentSummary(BaseModel):
    """Metadata summary for an indexed document."""

    doc_id: str
    title: str
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """Semantic search and grounded answer request."""

    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    min_score: float = Field(default=0.18, ge=0.0, le=1.0)


class SourceCitation(BaseModel):
    """Retrieved source chunk backing a grounded answer."""

    doc_id: str
    title: str
    chunk_id: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    """Source-grounded answer or explicit insufficient-context fallback."""

    question: str
    answer: str
    grounded: bool
    fallback_triggered: bool
    top_score: float
    citations: list[SourceCitation] = Field(default_factory=list)
