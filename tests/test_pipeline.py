"""End-to-end tests for the complete NexusRAG pipeline and agentic reflection."""

from nexusrag.pipeline import NexusEngine


def test_end_to_end_query():
    engine = NexusEngine()
    sample_text = (
        "PostgreSQL is a powerful, open-source object-relational database system.\n\n"
        "Redis is an in-memory data structure store used as a database, cache, and message broker."
    )
    engine.ingest_text(sample_text, source_name="databases.txt")

    res = engine.query("What is Redis used for?")

    assert res["query"] == "What is Redis used for?"
    assert len(res["answer"]) > 10
    assert res["chunks_count"] > 0
    assert "Redis" in res["answer"]
    assert res["latency_ms"] >= 0.0


def test_empty_knowledge_base_query():
    engine = NexusEngine()
    res = engine.query("Hello test")
    assert res["chunks_count"] == 0
    assert "No relevant" in res["answer"]


def test_stream_query_stages():
    engine = NexusEngine()
    engine.ingest_text(
        "NexusRAG v1.1 adds SSE streaming responses and MRR@5 retrieval benchmarking.",
        source_name="release_notes.md",
    )
    events = list(engine.stream_query("What does NexusRAG v1.1 add?"))
    stages = [e["stage"] for e in events]
    assert stages[0] == "retrieval"
    assert stages[1] == "crag"
    assert "token" in stages
    assert stages[-1] == "done"

    streamed_text = "".join(e["text"] for e in events if e["stage"] == "token")
    assert streamed_text == events[-1]["answer"]
    assert any("release_notes.md" in c for c in events[-1]["citations"])


def test_benchmark_engine_mrr_and_recall():
    engine = NexusEngine()
    engine.ingest_text(
        "Kubernetes PodDisruptionBudget protects stateless workloads during node drains.",
        source_name="k8s_guide.md",
    )
    engine.ingest_text(
        "Reciprocal Rank Fusion combines BM25 sparse scores with dense embeddings.",
        source_name="fusion_paper.md",
    )
    engine.ingest_text(
        "PostgreSQL GIN indexes accelerate JSONB containment queries at scale.",
        source_name="pg_tuning.md",
    )

    from nexusrag.benchmark import BenchmarkCase, BenchmarkEngine

    cases = [
        BenchmarkCase(query="PodDisruptionBudget node drains", expected_source="k8s_guide.md"),
        BenchmarkCase(query="BM25 dense embeddings fusion", expected_substring="Reciprocal Rank Fusion"),
        BenchmarkCase(query="JSONB GIN index postgresql", expected_source="pg_tuning.md"),
    ]
    report = BenchmarkEngine.evaluate(engine, cases=cases, k=5)

    assert report.k == 5
    assert report.total_cases == 3
    assert set(report.strategies.keys()) == {"bm25", "dense", "hybrid"}
    assert report.strategies["hybrid"].recall_at_k == 1.0
    assert 0.0 < report.strategies["hybrid"].mrr_at_k <= 1.0
    assert report.winner in {"bm25", "dense", "hybrid"}
    assert report.to_dict()["winner"] == report.winner

    empty_report = BenchmarkEngine.evaluate(engine, cases=[], k=5)
    assert empty_report.total_cases == 0
    assert empty_report.strategies["hybrid"].mrr_at_k == 0.0

    import pytest
    with pytest.raises(ValueError):
        BenchmarkEngine.evaluate(engine, cases=cases, k=0)


def test_api_stream_and_benchmark_endpoints():
    import asyncio
    import json
    from nexusrag import api

    api.engine = NexusEngine()
    ingest_res = api.ingest_text(
        api.IngestTextRequest(
            content="Prometheus alert rules evaluate recording expressions every 30 seconds.",
            source="monitoring.md",
        )
    )
    assert ingest_res.status == "success"

    bench_payload = api.run_benchmark(
        api.BenchmarkRequest(
            cases=[
                api.BenchmarkItem(
                    query="Prometheus alert rules evaluation",
                    expected_source="monitoring.md",
                )
            ],
            k=3,
        )
    )
    assert bench_payload["k"] == 3
    assert bench_payload["strategies"]["hybrid"]["hits"] == 1

    sse_resp = api.stream_query(api.QueryRequest(query="How often do Prometheus alert rules evaluate?"))
    assert sse_resp.media_type == "text/event-stream"

    async def _collect_sse():
        chunks = []
        async for part in sse_resp.body_iterator:
            chunks.append(part.decode("utf-8") if isinstance(part, bytes) else part)
        return "".join(chunks)

    raw_sse = asyncio.run(_collect_sse())
    assert "event: retrieval" in raw_sse
    assert "event: crag" in raw_sse
    assert "event: token" in raw_sse
    assert "event: done" in raw_sse

    done_line = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")][-1]
    done_obj = json.loads(done_line[len("data: ") :])
    assert done_obj["stage"] == "done"
    assert any("monitoring.md" in c for c in done_obj["citations"])

