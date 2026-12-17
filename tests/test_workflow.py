"""Tests for the LangGraph diagnostic workflow (uses a fake retriever)."""

import pytest

from data.scenarios.library import get_scenario, list_scenario_ids
from rag.retriever import RetrievalError, RetrievedEvidence
from tools.anomaly_detection import diagnose_scenario
from workflows.diagnostic_graph import (
    build_diagnostic_graph,
    build_retrieval_query,
    run_diagnosis,
)

EVIDENCE = RetrievedEvidence(
    rank=1,
    chunk_id="sensor_failure_modes.md::000",
    source="sensor_failure_modes.md",
    section="Camera occlusion and low confidence",
    text="Sensor Failure Modes > Camera occlusion\n\nOcclusion blocks the camera view and shortens the estimate.",
    score=0.42,
)


class FakeRetriever:
    """Returns canned evidence (or raises) and records the queries it got."""

    def __init__(self, evidence=None, error=None) -> None:
        self.evidence = [EVIDENCE] if evidence is None else evidence
        self.error = error
        self.queries: list[str] = []

    def retrieve(self, query, top_k=None, min_score=None):
        self.queries.append(query)
        if self.error:
            raise self.error
        return list(self.evidence)


@pytest.mark.parametrize("scenario_id", list_scenario_ids())
def test_graph_runs_for_every_scenario(scenario_id: str) -> None:
    scenario = get_scenario(scenario_id)
    result = run_diagnosis(scenario, "What is wrong?", build_diagnostic_graph(FakeRetriever()))
    assert set(result["diagnosis"].issue_labels) == set(scenario.expected_issues)
    nodes = [t.split(":")[0] for t in result["trace"]]
    assert nodes[0] == "diagnose" and nodes[-1] == "report"
    assert nodes.count("retrieve") <= 3
    assert result["report"].startswith("# Diagnostic report")
    assert result["errors"] == []


def test_graph_structure() -> None:
    nodes = set(build_diagnostic_graph(FakeRetriever()).get_graph().nodes)
    assert {"diagnose", "retrieve", "report"} <= nodes


def test_query_names_sensors_and_issues() -> None:
    diagnosis = diagnose_scenario(get_scenario("camera_occlusion"))
    query = build_retrieval_query(diagnosis, "Why is it unreliable?")
    assert "camera" in query
    assert "outlier" in query
    assert "low confidence" in query
    assert query.endswith("Why is it unreliable?")


def test_query_fallback_for_normal_scenario() -> None:
    diagnosis = diagnose_scenario(get_scenario("normal_agreement"))
    assert "normal sensor agreement" in build_retrieval_query(diagnosis)


def test_retriever_receives_built_query() -> None:
    fake = FakeRetriever()
    result = run_diagnosis(get_scenario("radar_multipath"), "", build_diagnostic_graph(fake))
    assert fake.queries == result["query_history"]
    assert "radar" in fake.queries[0]


def test_retrieval_failure_is_recorded_not_raised() -> None:
    fake = FakeRetriever(error=RetrievalError("index missing"))
    result = run_diagnosis(get_scenario("lidar_outlier"), "", build_diagnostic_graph(fake))
    assert result["evidence"] == []
    assert any("index missing" in e for e in result["errors"])
    assert "No technical evidence was retrieved." in result["report"]
    assert "## Processing notes" in result["report"]


def test_report_separates_confirmed_from_possible() -> None:
    result = run_diagnosis(
        get_scenario("camera_occlusion"), "", build_diagnostic_graph(FakeRetriever())
    )
    report = result["report"]
    confirmed = report.index("## Confirmed observations")
    possible = report.index("## Possible explanations")
    assert confirmed < possible
    assert "23.40 m" in report[confirmed:possible]
    assert "sensor_failure_modes.md::000" not in report[confirmed:possible]
    assert "sensor_failure_modes.md::000" in report[possible:]


def test_report_shows_missing_measurement() -> None:
    result = run_diagnosis(
        get_scenario("radar_dropout"), "", build_diagnostic_graph(FakeRetriever())
    )
    assert "radar: no measurement (status missing)" in result["report"]


def test_report_has_disclaimer() -> None:
    result = run_diagnosis(
        get_scenario("normal_agreement"), "", build_diagnostic_graph(FakeRetriever())
    )
    assert "not a real-time vehicle controller" in result["report"]
    assert "No inconsistencies detected" in result["report"]

def test_query_adds_failure_mode_hint_for_the_faulty_sensor() -> None:
    query = build_retrieval_query(diagnose_scenario(get_scenario("camera_occlusion")))
    assert "occlusion" in query
    assert query.count("occlusion") == 1  # one hint, even though three issues name the camera


def test_query_hints_for_radar_and_lidar() -> None:
    assert "multipath" in build_retrieval_query(diagnose_scenario(get_scenario("radar_multipath")))
    assert "spurious" in build_retrieval_query(diagnose_scenario(get_scenario("lidar_outlier")))


def test_no_hints_for_disagreement_timing_or_dropout() -> None:
    for scenario_id in ("sensor_disagreement", "timestamp_mismatch", "radar_dropout"):
        query = build_retrieval_query(diagnose_scenario(get_scenario(scenario_id)))
        assert not any(word in query for word in ("occlusion", "multipath", "spurious"))