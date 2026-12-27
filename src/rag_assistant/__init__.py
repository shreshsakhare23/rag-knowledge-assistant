"""RAG-Based Knowledge Assistant built with LangChain text splitters, FAISS, and FastAPI."""

from rag_assistant.models import DocumentInput, QueryRequest, QueryResponse, SourceCitation
from rag_assistant.pipeline import RAGPipeline

__all__ = [
    "DocumentInput",
    "QueryRequest",
    "QueryResponse",
    "RAGPipeline",
    "SourceCitation",
]
