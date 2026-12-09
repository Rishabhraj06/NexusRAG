"""Retrieval evaluation benchmark harness comparing BM25, Dense, and Hybrid RRF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

if TYPE_CHECKING:
    from nexusrag.pipeline import NexusEngine


@dataclass(frozen=True)
class BenchmarkCase:
    """Single labeled evaluation query expecting a matching source or snippet."""

    query: str
    expected_source: Optional[str] = None
    expected_substring: Optional[str] = None


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Aggregated retrieval metrics for a single retriever strategy."""

    strategy: str
    mrr_at_k: float
    recall_at_k: float
    hits: int
    total_cases: int
    avg_latency_ms: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Comparison report across BM25, Dense Vector, and Hybrid RRF retrieval."""

    k: int
    total_cases: int
    indexed_chunks: int
    strategies: Dict[str, BenchmarkMetrics]
    winner: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize benchmark report into JSON-compatible dictionary."""
        return {
            "k": self.k,
            "total_cases": self.total_cases,
            "indexed_chunks": self.indexed_chunks,
            "winner": self.winner,
            "strategies": {name: asdict(metrics) for name, metrics in self.strategies.items()},
        }


def _chunk_matches(chunk: Any, case: BenchmarkCase) -> bool:
    has_source_rule = bool(case.expected_source)
    has_substr_rule = bool(case.expected_substring)
    if not has_source_rule and not has_substr_rule:
        return False

    source_ok = True
    if has_source_rule:
        chunk_source = getattr(chunk, "source", "") or ""
        source_ok = case.expected_source.lower() in chunk_source.lower()  # type: ignore[union-attr]

    substr_ok = True
    if has_substr_rule:
        chunk_content = getattr(chunk, "content", "") or ""
        substr_ok = case.expected_substring.lower() in chunk_content.lower()  # type: ignore[union-attr]

    return source_ok and substr_ok


class BenchmarkEngine:
    """Evaluates retrieval quality (MRR@k, Recall@k) across NexusRAG strategies."""

    @staticmethod
    def _coerce_cases(cases: Iterable[BenchmarkCase | Dict[str, Any]]) -> List[BenchmarkCase]:
        normalized: List[BenchmarkCase] = []
        for item in cases:
            if isinstance(item, BenchmarkCase):
                normalized.append(item)
            else:
                normalized.append(
                    BenchmarkCase(
                        query=str(item["query"]),
                        expected_source=item.get("expected_source"),
                        expected_substring=item.get("expected_substring"),
                    )
                )
        return normalized

    @classmethod
    def evaluate(
        cls,
        engine: "NexusEngine",
        cases: Iterable[BenchmarkCase | Dict[str, Any]],
        k: int = 5,
    ) -> BenchmarkReport:
        """Run BM25, Dense, and Hybrid retrieval over labeled benchmark cases."""
        if k < 1:
            raise ValueError("k must be >= 1")

        case_list = cls._coerce_cases(cases)
        indexed_chunks = len(getattr(engine.retriever, "indexed_chunks", []))

        strategies: Dict[str, BenchmarkMetrics] = {}
        strategy_runners = {
            "bm25": lambda q: [c for c, _ in engine.retriever.bm25.search(q, top_k=k)[:k]],
            "dense": lambda q: [c for c, _ in engine.retriever.dense.search(q, top_k=k)[:k]],
            "hybrid": lambda q: [sc.chunk for sc in engine.retriever.retrieve(q)[:k]],
        }

        for name, runner in strategy_runners.items():
            rr_sum = 0.0
            hits = 0
            total_ms = 0.0

            for case in case_list:
                start = time.perf_counter()
                chunks = runner(case.query)
                total_ms += (time.perf_counter() - start) * 1000.0

                matched_rank: Optional[int] = None
                for idx, chunk in enumerate(chunks[:k], start=1):
                    if _chunk_matches(chunk, case):
                        matched_rank = idx
                        break

                if matched_rank is not None:
                    hits += 1
                    rr_sum += 1.0 / matched_rank

            count = len(case_list)
            strategies[name] = BenchmarkMetrics(
                strategy=name,
                mrr_at_k=round(rr_sum / count, 4) if count else 0.0,
                recall_at_k=round(hits / count, 4) if count else 0.0,
                hits=hits,
                total_cases=count,
                avg_latency_ms=round(total_ms / count, 3) if count else 0.0,
            )

        tie_order = {"hybrid": 2, "bm25": 1, "dense": 0}
        winner = max(
            strategies.keys(),
            key=lambda s: (
                strategies[s].mrr_at_k,
                strategies[s].recall_at_k,
                tie_order.get(s, 0),
                -strategies[s].avg_latency_ms,
            ),
        )

        return BenchmarkReport(
            k=k,
            total_cases=len(case_list),
            indexed_chunks=indexed_chunks,
            strategies=strategies,
            winner=winner,
        )
