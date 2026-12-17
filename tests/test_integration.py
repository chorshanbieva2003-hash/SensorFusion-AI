"""Integration tests: real embeddings, a real (temporary) ChromaDB index, the full graph."""

import dataclasses
import os
import re
from pathlib import Path

import pytest

from agents import llm_reporter
from agents.llm_reporter import OllamaReportWriter
#from config.settings import settings
from data.scenarios.library import get_scenario, list_scenario_ids
from rag.indexer import build_index
from rag.retriever import Retriever
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

COLLECTION = "integration_kb"

# The failure-mode chunk each simulated scenario should bring back.
EXPECTED_EVIDENCE = {
    "camera_occlusion": "sensor_failure_modes.md::000",
    "lidar_outlier": "sensor_failure_modes.md::001",
    "radar_multipath": "sensor_failure_modes.md::002",
    "timestamp_mismatch": "sensor_failure_modes.md::003",
    "sensor_disagreement": "sensor_failure_modes.md::004",
    "radar_dropout": "sensor_failure_modes.md::005",
}


@pytest.fixture(scope="module")
def retriever(tmp_path_factory: pytest.TempPathFactory) -> Retriever:
    persist_dir = tmp_path_factory.mktemp("chroma_integration")
    build_index(persist_dir=persist_dir, collection_name=COLLECTION)
    return Retriever(persist_dir=persist_dir, collection_name=COLLECTION)


@pytest.mark.parametrize(("scenario_id", "expected_chunk"), list(EXPECTED_EVIDENCE.items()))
def test_pipeline_retrieves_matching_failure_mode(
    retriever: Retriever, scenario_id: str, expected_chunk: str
) -> None:
    graph = build_diagnostic_graph(retriever)
    state = run_diagnosis(get_scenario(scenario_id), "", graph)
    retrieved = [e.chunk_id for e in state["evidence"]]
    assert expected_chunk in retrieved, f"{expected_chunk} not in {retrieved}"


@pytest.mark.parametrize("scenario_id", list_scenario_ids())
def test_every_scenario_completes_with_a_valid_report(retriever: Retriever, scenario_id: str) -> None:
    state = run_diagnosis(get_scenario(scenario_id), "", build_diagnostic_graph(retriever))
    report = state["report"]
    assert state["errors"] == []
    for heading in ("## Confirmed observations", "## Possible explanations", "## Limitations"):
        assert heading in report
    assert f"**Overall severity:** {state['diagnosis'].severity.value.upper()}" in report


def test_normal_scenario_needs_no_retries(retriever: Retriever) -> None:
    state = run_diagnosis(get_scenario("normal_agreement"), "", build_diagnostic_graph(retriever))
    assert state["diagnosis"].issues == ()
    assert state["evidence_grade"].sufficient
    assert state["retry_count"] == 0
    assert "No inconsistencies detected" in state["report"]


def test_report_citations_exist_in_retrieved_evidence(retriever: Retriever) -> None:
    state = run_diagnosis(get_scenario("camera_occlusion"), "", build_diagnostic_graph(retriever))
    cited = set(re.findall(r"\[([\w.]+::\d{3})]", state["report"]))
    assert cited, "the report should cite at least one chunk"
    assert cited <= {e.chunk_id for e in state["evidence"]}


def test_missing_index_degrades_gracefully(tmp_path: Path) -> None:
    broken = Retriever(persist_dir=tmp_path, collection_name="nothing_here")
    state = run_diagnosis(get_scenario("lidar_outlier"), "", build_diagnostic_graph(broken))
    assert state["evidence"] == []
    assert any("retrieval failed" in e.lower() for e in state["errors"])
    assert "No technical evidence was retrieved." in state["report"]
    assert "## Processing notes" in state["report"]
    assert state["diagnosis"].severity.value == "high"  # the deterministic part still works


def test_unreachable_ollama_falls_back_to_template(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = dataclasses.replace(
        llm_reporter.settings,
        ollama_base_url="http://localhost:9",
        llm_timeout_s=5.0,
    )
    monkeypatch.setitem(llm_reporter.__dict__, "settings", dead)

    graph = build_diagnostic_graph(
        retriever, report_writer=OllamaReportWriter()
    )
    report = run_diagnosis(
        get_scenario("camera_occlusion"), "", graph
    )["report"]

    assert "AI report unavailable" in report
    assert "**Report mode:**" not in report
    assert "## Confirmed observations" in report


def test_negative_retry_limit_is_rejected(retriever: Retriever) -> None:
    with pytest.raises(ValueError):
        build_diagnostic_graph(retriever, max_retries=-1)


@pytest.mark.live
@pytest.mark.skipif(
    not os.environ.get("RUN_OLLAMA_TESTS"),
    reason="set RUN_OLLAMA_TESTS=1 to run tests that need a live Ollama server",
)
def test_live_ollama_produces_a_validated_ai_report(retriever: Retriever) -> None:
    graph = build_diagnostic_graph(retriever, report_writer=OllamaReportWriter())
    state = run_diagnosis(
        get_scenario("radar_multipath"), "Why is the radar distance too long?", graph
    )
    assert "## Confirmed observations" in state["report"]
    assert "AI-assisted" in state["report"]

def test_camera_occlusion_ranks_its_failure_mode_near_the_top(retriever: Retriever) -> None:
    graph = build_diagnostic_graph(retriever)
    state = run_diagnosis(
        get_scenario("camera_occlusion"), "What is wrong with the sensors, and why?", graph
    )
    ranked = [e.chunk_id for e in state["evidence"]]
    assert "sensor_failure_modes.md::000" in ranked[:2], ranked