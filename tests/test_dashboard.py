"""Tests for the dashboard helpers and the Streamlit app (via AppTest)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.view_helpers import (
    export_filename,
    export_json,
    index_chunk_count,
    readings_dataframe,
    severity_badge,
)
from data.scenarios.library import get_scenario
from rag.indexer import build_index
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import Severity, diagnose_scenario
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


class _FixedRetriever:
    def retrieve(self, query, top_k=None, min_score=None):
        text = "Header\n\ndegraded confidence outlier deviates disagreement timestamp stale missing dropout"
        return [RetrievedEvidence(1, "kb.md::000", "kb.md", "Good", text, 0.6)]


# ---------------------------------------------------------------- helpers
def test_severity_badge_covers_every_level() -> None:
    badges = {level: severity_badge(level) for level in Severity}
    assert len(set(badges.values())) == 4
    for level, badge in badges.items():
        assert level.value.upper() in badge


def test_severity_badge_accepts_plain_string() -> None:
    assert severity_badge("high") == severity_badge(Severity.HIGH)


def test_readings_without_diagnosis_has_no_deviation_column() -> None:
    frame = readings_dataframe(get_scenario("radar_dropout"))
    assert list(frame["Sensor"]) == ["LiDAR", "Camera", "Radar"]
    assert "Deviation from median (m)" not in frame.columns
    assert pd.isna(frame.loc[frame["Sensor"] == "Radar", "Distance (m)"].iloc[0])


def test_readings_with_diagnosis_shows_deviation() -> None:
    scenario = get_scenario("camera_occlusion")
    frame = readings_dataframe(scenario, diagnose_scenario(scenario))
    deviation = frame.loc[frame["Sensor"] == "Camera", "Deviation from median (m)"].iloc[0]
    assert deviation == pytest.approx(-6.29, abs=0.01)


def test_export_filename() -> None:
    assert export_filename("camera_occlusion", "md") == "sensorfusion_camera_occlusion.md"
    assert export_filename("x", ".json") == "sensorfusion_x.json"


def test_export_json_contains_full_result() -> None:
    graph = build_diagnostic_graph(_FixedRetriever())
    state = run_diagnosis(get_scenario("camera_occlusion"), "Why?", graph)
    data = json.loads(export_json(state))
    assert data["diagnosis"]["severity"] == "high"
    assert data["scenario"]["scenario_id"] == "camera_occlusion"
    assert data["report_markdown"] == state["report"]
    assert data["retrieval"]["grade"]["sufficient"] is True
    assert data["retrieval"]["evidence"][0]["chunk_id"] == "kb.md::000"
    assert data["trace"][0].startswith("diagnose")


def test_index_chunk_count_is_none_for_missing_index(tmp_path: Path) -> None:
    assert index_chunk_count(tmp_path, "nothing_here") is None


def test_index_chunk_count_for_built_index(tmp_path: Path) -> None:
    build_index(persist_dir=tmp_path, collection_name="dash_test")
    assert index_chunk_count(tmp_path, "dash_test") == 17


# -------------------------------------------------------------------- app
def test_app_loads_without_errors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert len(at.selectbox(key="scenario").options) == 7


def test_app_runs_a_diagnosis_with_template_report() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.selectbox(key="scenario").select_index(1)  # camera_occlusion
    at.checkbox(key="use_llm").set_value(False)
    at.button(key="run_diagnosis").click()
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Overall severity"] == "HIGH"
    assert metrics["Issues detected"] == "3"
    assert len(at.download_button) == 2


def test_app_hides_results_when_scenario_changes() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.selectbox(key="scenario").select_index(1)
    at.checkbox(key="use_llm").set_value(False)
    at.button(key="run_diagnosis").click()
    at.run()
    at.selectbox(key="scenario").select_index(2)
    at.run()
    assert not at.exception
    assert len(at.metric) == 0