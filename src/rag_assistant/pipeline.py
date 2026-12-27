"""Core RAG pipeline using LangChain text splitters and FAISS cosine-similarity search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_assistant.embeddings import Embedder, HashedNgramEmbedder
from rag_assistant.models import (
    DocumentInput,
    DocumentSummary,
    IngestResponse,
    QueryResponse,
    SourceCitation,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

INSUFFICIENT_CONTEXT_MSG = (
    "I do not have enough relevant context in the indexed knowledge base "
    "to answer that question reliably."
)


@dataclass
class _IndexedChunk:
    doc_id: str
    title: str
    chunk_id: str
    text: str


class RAGPipeline:
    """Document ingestion, chunking, FAISS indexing, retrieval, and grounded answering."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 80,
    ) -> None:
        self.embedder: Embedder = embedder or HashedNgramEmbedder(dim=512)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._documents: dict[str, DocumentInput] = {}
        self._doc_chunk_counts: dict[str, int] = {}
        self._chunks: list[_IndexedChunk] = []
        self._index = faiss.IndexFlatIP(self.embedder.dim)

    def _rebuild_index(self) -> None:
        self._chunks = []
        self._doc_chunk_counts = {}
        self._index = faiss.IndexFlatIP(self.embedder.dim)

        texts_to_embed: list[str] = []
        for doc_id, doc in self._documents.items():
            lc_doc = Document(
                page_content=doc.content,
                metadata={"doc_id": doc_id, "title": doc.title, **doc.metadata},
            )
            split_docs = self.splitter.split_documents([lc_doc])
            self._doc_chunk_counts[doc_id] = len(split_docs)
            for idx, chunk in enumerate(split_docs):
                chunk_id = f"{doc_id}#chunk-{idx + 1}"
                self._chunks.append(
                    _IndexedChunk(
                        doc_id=doc_id,
                        title=doc.title,
                        chunk_id=chunk_id,
                        text=chunk.page_content.strip(),
                    )
                )
                texts_to_embed.append(f"{doc.title}\n{chunk.page_content.strip()}")

        if texts_to_embed:
            vectors = self.embedder.embed_texts(texts_to_embed)
            self._index.add(vectors)

    def ingest(self, documents: list[DocumentInput]) -> IngestResponse:
        """Ingest or replace documents and update the FAISS vector index."""
        new_chunk_total = 0
        for doc in documents:
            self._documents[doc.doc_id] = doc

        self._rebuild_index()
        new_chunk_total = sum(self._doc_chunk_counts[d.doc_id] for d in documents)

        return IngestResponse(
            ingested_documents=len(documents),
            chunks_added=new_chunk_total,
            total_documents=len(self._documents),
            total_chunks=len(self._chunks),
        )

    def ingest_directory(self, directory: str | Path) -> IngestResponse:
        """Ingest all `.md` and `.txt` files from a local directory."""
        root = Path(directory)
        docs: list[DocumentInput] = []
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                text = path.read_text(encoding="utf-8").strip()
                if not text:
                    continue
                first_line = text.splitlines()[0].lstrip("#").strip()
                docs.append(
                    DocumentInput(
                        doc_id=path.stem,
                        title=first_line or path.stem,
                        content=text,
                        metadata={"source_file": path.name},
                    )
                )
        if not docs:
            return IngestResponse(
                ingested_documents=0,
                chunks_added=0,
                total_documents=len(self._documents),
                total_chunks=len(self._chunks),
            )
        return self.ingest(docs)

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and rebuild the index. Returns True if removed."""
        if doc_id not in self._documents:
            return False
        del self._documents[doc_id]
        self._rebuild_index()
        return True

    def list_documents(self) -> list[DocumentSummary]:
        """Return metadata summaries for all currently indexed documents."""
        return [
            DocumentSummary(
                doc_id=doc.doc_id,
                title=doc.title,
                chunk_count=self._doc_chunk_counts.get(doc.doc_id, 0),
                metadata=doc.metadata,
            )
            for doc in self._documents.values()
        ]

    def _synthesize_grounded_answer(
        self,
        question: str,
        citations: list[SourceCitation],
    ) -> str:
        """Select highest-overlap sentences from retrieved chunks with inline citations."""
        q_terms = set(_WORD_RE.findall(question.lower()))
        scored_sentences: list[tuple[int, float, str, str]] = []
        for cite in citations:
            for sent in _SENTENCE_SPLIT_RE.split(cite.excerpt.replace("\n", " ")):
                cleaned = sent.strip()
                if len(cleaned) < 20:
                    continue
                overlap = len(q_terms & set(_WORD_RE.findall(cleaned.lower())))
                scored_sentences.append((overlap, cite.score, cleaned, cite.chunk_id))

        if not scored_sentences:
            top = citations[0]
            return f"{top.excerpt} [{top.chunk_id}]"

        scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen: list[str] = []
        seen: set[str] = set()
        for _, _, sentence, chunk_id in scored_sentences:
            if sentence in seen:
                continue
            seen.add(sentence)
            chosen.append(f"{sentence} [{chunk_id}]")
            if len(chosen) >= 2:
                break
        return " ".join(chosen)

    def query(
        self,
        question: str,
        top_k: int = 3,
        min_score: float = 0.18,
    ) -> QueryResponse:
        """Retrieve relevant chunks from FAISS and produce a source-grounded answer."""
        if not self._chunks or self._index.ntotal == 0:
            return QueryResponse(
                question=question,
                answer=INSUFFICIENT_CONTEXT_MSG,
                grounded=False,
                fallback_triggered=True,
                top_score=0.0,
                citations=[],
            )

        q_vec = self.embedder.embed_texts([question])
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(q_vec, k)

        candidates: list[SourceCitation] = []
        best_score = 0.0
        for raw_score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            score = round(float(np.clip(raw_score, -1.0, 1.0)), 4)
            best_score = max(best_score, score)
            if score >= min_score:
                chunk = self._chunks[int(idx)]
                candidates.append(
                    SourceCitation(
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        chunk_id=chunk.chunk_id,
                        score=score,
                        excerpt=chunk.text,
                    )
                )

        if not candidates:
            return QueryResponse(
                question=question,
                answer=INSUFFICIENT_CONTEXT_MSG,
                grounded=False,
                fallback_triggered=True,
                top_score=round(best_score, 4),
                citations=[],
            )

        answer = self._synthesize_grounded_answer(question, candidates)
        return QueryResponse(
            question=question,
            answer=answer,
            grounded=True,
            fallback_triggered=False,
            top_score=round(best_score, 4),
            citations=candidates,
        )
