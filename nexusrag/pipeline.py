"""Unified high-level orchestrator for NexusRAG multi-agent hybrid pipeline."""

import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Iterator

from nexusrag.config import NexusSettings
from nexusrag.ingestion import DocumentParser, SemanticChunker, DocumentChunk
from nexusrag.retriever import HybridRetriever
from nexusrag.agents import QueryExpansionAgent, RelevanceEvaluatorAgent, SynthesisAgent, RAGResponse


class NexusEngine:
    """Enterprise RAG engine tying together chunking, hybrid retrieval, and agent evaluation."""

    def __init__(self, settings: Optional[NexusSettings] = None):
        self.settings = settings or NexusSettings()
        self.chunker = SemanticChunker(self.settings.chunking)
        self.retriever = HybridRetriever(self.settings.retriever)
        self.expansion_agent = QueryExpansionAgent()
        self.evaluator_agent = RelevanceEvaluatorAgent(self.settings.agent)
        self.synthesis_agent = SynthesisAgent(self.settings.agent)
        self.all_chunks: List[DocumentChunk] = []

    def ingest_file(self, file_path: Path) -> int:
        """Parse, chunk, and index a single document file."""
        path = Path(file_path)
        text = DocumentParser.parse_file(path)
        chunks = self.chunker.chunk_text(text, source=path.name)
        self.all_chunks.extend(chunks)
        self.retriever.index_documents(self.all_chunks)
        return len(chunks)

    def ingest_text(self, text: str, source_name: str = "raw_input") -> int:
        """Directly chunk and index raw string text."""
        chunks = self.chunker.chunk_text(text, source=source_name)
        self.all_chunks.extend(chunks)
        self.retriever.index_documents(self.all_chunks)
        return len(chunks)

    def _retrieve_and_evaluate(self, user_query: str):
        expanded_queries = self.expansion_agent.expand(user_query)
        primary_query = expanded_queries[0]
        retrieved_chunks = self.retriever.retrieve(primary_query)
        eval_result = self.evaluator_agent.evaluate(user_query, retrieved_chunks)

        if not eval_result.is_sufficient and len(expanded_queries) > 1:
            retry_query = expanded_queries[1]
            retry_chunks = self.retriever.retrieve(retry_query)
            if retry_chunks:
                retrieved_chunks = retry_chunks
                eval_result = self.evaluator_agent.evaluate(retry_query, retrieved_chunks)

        return expanded_queries, retrieved_chunks, eval_result

    @staticmethod
    def _serialize_chunks(retrieved_chunks: List[Any]) -> List[Dict[str, Any]]:
        return [
            {
                "source": c.chunk.source,
                "chunk_id": c.chunk.chunk_id,
                "content": c.chunk.content,
                "fused_score": round(c.fused_score, 4),
                "sparse_score": round(c.sparse_score, 2),
                "dense_score": round(c.dense_score, 4),
            }
            for c in retrieved_chunks
        ]

    def query(self, user_query: str) -> Dict[str, Any]:
        """Execute the complete Agentic RAG retrieval, reflection, and synthesis cycle."""
        start_time = time.time()
        _, retrieved_chunks, eval_result = self._retrieve_and_evaluate(user_query)
        response: RAGResponse = self.synthesis_agent.synthesize(user_query, retrieved_chunks, eval_result)
        elapsed_ms = (time.time() - start_time) * 1000

        return {
            "query": user_query,
            "answer": response.answer,
            "citations": response.citations,
            "relevance_score": eval_result.relevance_score,
            "is_sufficient": eval_result.is_sufficient,
            "evaluation_reasoning": eval_result.reasoning,
            "model_used": response.model_used,
            "latency_ms": round(elapsed_ms, 2),
            "chunks_count": len(retrieved_chunks),
            "retrieved_chunks": self._serialize_chunks(retrieved_chunks),
        }

    def stream_query(self, user_query: str, words_per_event: int = 4) -> Iterator[Dict[str, Any]]:
        """Yield structured pipeline stages and answer tokens for SSE streaming."""
        start_time = time.time()
        expanded_queries = self.expansion_agent.expand(user_query)
        retrieved_chunks = self.retriever.retrieve(expanded_queries[0])

        yield {
            "stage": "retrieval",
            "expanded_queries": expanded_queries,
            "chunks_count": len(retrieved_chunks),
            "retrieved_chunks": self._serialize_chunks(retrieved_chunks),
        }

        eval_result = self.evaluator_agent.evaluate(user_query, retrieved_chunks)
        if not eval_result.is_sufficient and len(expanded_queries) > 1:
            retry_chunks = self.retriever.retrieve(expanded_queries[1])
            if retry_chunks:
                retrieved_chunks = retry_chunks
                eval_result = self.evaluator_agent.evaluate(expanded_queries[1], retrieved_chunks)

        yield {
            "stage": "crag",
            "relevance_score": eval_result.relevance_score,
            "is_sufficient": eval_result.is_sufficient,
            "evaluation_reasoning": eval_result.reasoning,
            "chunks_count": len(retrieved_chunks),
        }

        response: RAGResponse = self.synthesis_agent.synthesize(user_query, retrieved_chunks, eval_result)
        step = max(1, words_per_event)
        words = response.answer.split(" ") if response.answer else []
        for idx in range(0, len(words), step):
            piece = " ".join(words[idx : idx + step])
            if idx + step < len(words):
                piece += " "
            yield {"stage": "token", "text": piece}

        yield {
            "stage": "done",
            "query": user_query,
            "answer": response.answer,
            "citations": response.citations,
            "relevance_score": eval_result.relevance_score,
            "is_sufficient": eval_result.is_sufficient,
            "evaluation_reasoning": eval_result.reasoning,
            "model_used": response.model_used,
            "latency_ms": round((time.time() - start_time) * 1000, 2),
            "chunks_count": len(retrieved_chunks),
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return statistics about currently indexed documents and chunks."""
        unique_docs = len({c.source for c in self.all_chunks})
        total_chars = sum(len(c.content) for c in self.all_chunks)
        return {
            "indexed_documents": unique_docs,
            "total_chunks": len(self.all_chunks),
            "total_characters": total_chars,
            "retriever_type": "Hybrid (Okapi BM25 + Dense Semantic RRF)"
        }
