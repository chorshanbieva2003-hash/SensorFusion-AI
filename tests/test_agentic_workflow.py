"""Tests for conditional routing and bounded retries (scripted fake retriever)."""

import pytest

from data.scenarios.library import get_scenario
from rag.retriever import RetrievalError, RetrievedEvidence
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

GOOD = RetrievedEvidence(
    1, "kb.md::000", "kb.md", "Good", "Header\n\n"
    "degraded confidence outlier disagreement timestamp stale missing dropout", 0.60,
)
WEAK = RetrievedEvidence(1, "kb.md::009", "kb.md", "Weak", "Header\n\nnothing useful", 0.10)


class ScriptedRetriever:
    """Returns one scripted response per call (the last one repeats)."""

    def __init__(self, *responses: list[RetrievedEvidence], error: Exception | None = None) -> None:
        self.responses = list(responses)
        self.error = error
        self.queries: list[str] = []

    def retrieve(self, query, top_k=None, min_score=None):
        self.queries.append(query)
        if self.error:
            raise self.error
        return list(self.responses[min(len(self.queries) - 1, len(self.responses) - 1)])


def _run(fake: ScriptedRetriever, **kwargs):
    graph = build_diagnostic_graph(fake, min_score=0.30, **kwargs)
    return run_diagnosis(get_scenario("camera_occlusion"), "Why?", graph)


def _nodes(result) -> list[str]:
    return [t.split(":")[0] for t in result["trace"]]


def test_sufficient_first_try_does_not_retry() -> None:
    fake = ScriptedRetriever([GOOD])
    result = _run(fake, max_retries=2)
    assert len(fake.queries) == 1
    assert result["retry_count"] == 0
    assert _nodes(result) == ["diagnose", "retrieve", "grade", "report"]
    assert result["evidence_grade"].sufficient


def test_weak_then_good_retries_once() -> None:
    fake = ScriptedRetriever([WEAK], [GOOD])
    result = _run(fake, max_retries=2)
    assert len(fake.queries) == 2
    assert fake.queries[0] != fake.queries[1]
    assert result["retry_count"] == 1
    assert _nodes(result) == [
        "diagnose", "retrieve", "grade", "rewrite", "retrieve", "grade", "report",
    ]
    assert result["evidence_grade"].sufficient
    assert "kb.md::000" in result["report"]


def test_always_weak_stops_at_retry_limit() -> None:
    fake = ScriptedRetriever([WEAK])
    result = _run(fake, max_retries=2)
    assert len(fake.queries) == 3
    assert result["retry_count"] == 2
    assert not result["evidence_grade"].sufficient
    assert "INSUFFICIENT after 3 retrieval attempt(s)" in result["report"]
    assert _nodes(result)[-1] == "report"


@pytest.mark.parametrize("limit", [0, 1, 2, 3])
def test_retrieval_count_is_bounded_by_limit(limit: int) -> None:
    fake = ScriptedRetriever([WEAK])
    _run(fake, max_retries=limit)
    assert len(fake.queries) == limit + 1


def test_retrieval_failure_is_not_retried() -> None:
    fake = ScriptedRetriever(error=RetrievalError("index missing"))
    result = _run(fake, max_retries=2)
    assert len(fake.queries) == 1
    assert result["retry_count"] == 0
    assert any("index missing" in e for e in result["errors"])
    assert "rewrite" not in _nodes(result)


def test_query_history_is_complete_and_unique() -> None:
    fake = ScriptedRetriever([WEAK])
    result = _run(fake, max_retries=2)
    assert result["query_history"] == fake.queries
    assert len(set(result["query_history"])) == 3


def test_graph_structure_has_retry_nodes() -> None:
    nodes = set(build_diagnostic_graph(ScriptedRetriever([GOOD])).get_graph().nodes)
    assert {"diagnose", "retrieve", "grade", "rewrite", "report"} <= nodes


def test_min_score_override_changes_grade() -> None:
    graph = build_diagnostic_graph(ScriptedRetriever([GOOD]), max_retries=0, min_score=0.95)
    result = run_diagnosis(get_scenario("camera_occlusion"), "", graph)
    assert not result["evidence_grade"].sufficient