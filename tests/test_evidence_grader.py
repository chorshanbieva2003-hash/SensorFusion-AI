"""Tests for evidence grading and query rewriting."""

import pytest

from agents.evidence_grader import describe_grade, grade_evidence
from agents.query_rewriter import rewrite_query
from data.scenarios.library import get_scenario
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import diagnose_scenario


def _ev(score: float, text: str = "unrelated text", n: int = 1) -> RetrievedEvidence:
    return RetrievedEvidence(n, f"doc.md::00{n}", "doc.md", "Sec", text, score)


def _diag(scenario_id: str):
    return diagnose_scenario(get_scenario(scenario_id))


# ------------------------------------------------------------------ grader
def test_no_evidence_is_insufficient() -> None:
    grade = grade_evidence([], _diag("camera_occlusion"))
    assert not grade.sufficient
    assert grade.reason == "no evidence was retrieved"
    assert grade.best_score == 0.0


def test_all_below_threshold_is_insufficient() -> None:
    grade = grade_evidence([_ev(0.05), _ev(0.10, n=2)], _diag("lidar_outlier"), threshold=0.30)
    assert not grade.sufficient
    assert grade.relevant == ()
    assert grade.best_score == 0.10
    assert "relevance threshold" in grade.reason


def test_relevant_and_covering_is_sufficient() -> None:
    text = "An outlier sensor deviates from the median."
    grade = grade_evidence([_ev(0.5, text)], _diag("lidar_outlier"), threshold=0.30)
    assert grade.sufficient
    assert grade.uncovered_labels == ()


def test_uncovered_issue_makes_it_insufficient() -> None:
    text = "An outlier sensor deviates from the median."
    grade = grade_evidence([_ev(0.5, text)], _diag("camera_occlusion"), threshold=0.30)
    assert not grade.sufficient
    assert set(grade.uncovered_labels) == {"degraded_status", "low_confidence"}
    assert len(grade.relevant) == 1


def test_no_issues_needs_one_relevant_chunk() -> None:
    normal = _diag("normal_agreement")
    assert grade_evidence([_ev(0.5)], normal, threshold=0.30).sufficient
    assert not grade_evidence([_ev(0.1)], normal, threshold=0.30).sufficient


def test_threshold_is_inclusive() -> None:
    assert grade_evidence([_ev(0.30)], _diag("normal_agreement"), threshold=0.30).sufficient


def test_only_relevant_chunks_are_kept() -> None:
    grade = grade_evidence([_ev(0.6), _ev(0.1, n=2)], _diag("normal_agreement"), threshold=0.30)
    assert [e.chunk_id for e in grade.relevant] == ["doc.md::001"]


def test_describe_grade_states_status() -> None:
    good = grade_evidence([_ev(0.5)], _diag("normal_agreement"), threshold=0.30)
    bad = grade_evidence([], _diag("normal_agreement"), threshold=0.30)
    assert "sufficient" in describe_grade(good, 1) and "INSUFFICIENT" not in describe_grade(good, 1)
    assert "INSUFFICIENT after 3 retrieval attempt(s)" in describe_grade(bad, 3)


# ---------------------------------------------------------------- rewriter
def test_first_rewrite_targets_uncovered_issues() -> None:
    diagnosis = _diag("camera_occlusion")
    grade = grade_evidence([_ev(0.5, "outlier deviates")], diagnosis, threshold=0.30)
    query = rewrite_query(["original"], diagnosis, grade, attempt=1)
    assert "camera" in query
    assert "degraded status" in query
    assert "outlier sensor deviates" not in query  # covered issue is not repeated


def test_second_rewrite_is_broad() -> None:
    diagnosis = _diag("timestamp_mismatch")
    grade = grade_evidence([], diagnosis, threshold=0.30)
    query = rewrite_query(["a", "b"], diagnosis, grade, attempt=2)
    assert query.startswith("sensor failure modes and diagnostic guidance")
    assert "timestamps not synchronized" in query


def test_rewrite_never_repeats_a_previous_query() -> None:
    diagnosis = _diag("lidar_outlier")
    grade = grade_evidence([], diagnosis, threshold=0.30)
    first = rewrite_query([], diagnosis, grade, attempt=1)
    again = rewrite_query([first], diagnosis, grade, attempt=1)
    assert again != first


def test_rewrite_fallback_for_normal_scenario() -> None:
    diagnosis = _diag("normal_agreement")
    grade = grade_evidence([], diagnosis, threshold=0.30)
    assert "sensor fusion principles" in rewrite_query([], diagnosis, grade, attempt=1)