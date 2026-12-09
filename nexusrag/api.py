"""Production FastAPI REST interface for NexusRAG."""

import json
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nexusrag.benchmark import BenchmarkCase, BenchmarkEngine
from nexusrag.pipeline import NexusEngine

app = FastAPI(
    title="NexusRAG API",
    description="Enterprise Multi-Agent Hybrid Retrieval-Augmented Generation Service",
    version="1.1.0"
)

# Global in-memory engine instance
engine = NexusEngine()


class IngestTextRequest(BaseModel):
    content: str = Field(..., min_length=10, description="Raw text content to chunk and index")
    source: Optional[str] = Field("api_input", description="Identifier or document name")


class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    source: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="User question or search query")


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    relevance_score: float
    is_sufficient: bool
    evaluation_reasoning: str
    model_used: str
    latency_ms: float
    retrieved_chunks: List[Dict[str, Any]]


@app.get("/health")
def healthcheck():
    return {"status": "healthy", "service": "NexusRAG"}


@app.get("/api/v1/stats")
def get_stats():
    return engine.get_stats()


@app.post("/api/v1/ingest", response_model=IngestResponse)
def ingest_text(req: IngestTextRequest):
    try:
        created = engine.ingest_text(req.content, source_name=req.source or "api_input")
        return IngestResponse(status="success", chunks_created=created, source=req.source or "api_input")
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/v1/query", response_model=QueryResponse)
def run_query(req: QueryRequest):
    try:
        result = engine.query(req.query)
        return QueryResponse(**result)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


class BenchmarkItem(BaseModel):
    query: str = Field(..., min_length=2, description="Evaluation query")
    expected_source: Optional[str] = Field(None, description="Expected matching document source substring")
    expected_substring: Optional[str] = Field(None, description="Expected matching chunk text substring")


class BenchmarkRequest(BaseModel):
    cases: List[BenchmarkItem] = Field(..., min_length=1, description="Labeled evaluation queries")
    k: int = Field(5, ge=1, le=50, description="Cutoff rank for MRR@k and Recall@k")


@app.post("/api/v1/query/stream")
def stream_query(req: QueryRequest):
    def event_stream():
        for event in engine.stream_query(req.query):
            stage = event.get("stage", "message")
            yield f"event: {stage}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/benchmark")
def run_benchmark(req: BenchmarkRequest):
    try:
        cases = [
            BenchmarkCase(
                query=item.query,
                expected_source=item.expected_source,
                expected_substring=item.expected_substring,
            )
            for item in req.cases
        ]
        return BenchmarkEngine.evaluate(engine, cases=cases, k=req.k).to_dict()
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))
