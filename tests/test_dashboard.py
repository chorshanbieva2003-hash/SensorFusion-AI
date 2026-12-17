"""Tests for the dashboard helpers and the Streamlit app (via AppTest)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.view_helpers import (
    INTRO_PREFIXES,
    clean_section,
    distance_chart,
    export_filename,
    export_json,
    get_section,
    headline,
    index_chunk_count,
    plain_findings,
    readings_dataframe,
    report_mode,
    severity_badge,
    short_excerpt,
    split_report_sections,
)
from data.models import MeasurementStatus, Scenario, SensorObservation, SensorType
from data.scenarios.library import get_scenario, list_scenario_ids
from rag.indexer import build_index
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import Severity, diagnose_scenario
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


class _FixedRetriever:
    def retrieve(self, query, top_k=None, min_score=None):
        text = "Header\n\ndegraded confidence outlier deviates disagreement timestamp stale missing dropout"
        return [RetrievedEvidence(1, "kb.md::000", "kb.md", "Good", text, 0.6)]


def _state(scenario_id: str = "camera_occlusion") -> dict:
    graph = build_diagnostic_graph(_FixedRetriever())
    return run_diagnosis(get_scenario(scenario_id), "Why?", graph)


def _run_app(scenario_index: int) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.selectbox(key="scenario").select_index(scenario_index)
    at.checkbox(key="use_llm").set_value(False)
    at.button(key="run_diagnosis").click()
    return at.run()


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
    state = _state()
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


def test_plain_findings_use_plain_words() -> None:
    findings = plain_findings(diagnose_scenario(get_scenario("camera_occlusion")))
    texts = [text for _, text in findings]
    assert len(findings) == 3
    assert all("Camera" in t for t in texts)
    assert any("degraded status" in t for t in texts)
    assert any("far from the others" in t for t in texts)


def test_plain_findings_plural_wording() -> None:
    findings = plain_findings(diagnose_scenario(get_scenario("sensor_disagreement")))
    assert len(findings) == 1
    assert "Camera and Radar" in findings[0][1]
    assert "do not agree" in findings[0][1]


def test_headline_wording() -> None:
    assert "no problems" in headline(diagnose_scenario(get_scenario("normal_agreement")))
    assert "3 problems found" in headline(diagnose_scenario(get_scenario("camera_occlusion")))
    assert "1 problem found" in headline(diagnose_scenario(get_scenario("lidar_outlier")))


def test_split_report_sections() -> None:
    sections = split_report_sections(_state()["report"])
    assert {"Confirmed observations", "Limitations"} <= set(sections)
    assert "23.40 m" in get_section(sections, "Confirmed")
    assert get_section(sections, "Does not exist") == ""


def test_clean_section_drops_boilerplate_paragraphs() -> None:
    body = "AI-generated from the documentation.\n\n- check the lens\n- compare sensors"
    assert clean_section(body, INTRO_PREFIXES) == "- check the lens\n- compare sensors"


def test_report_mode_detection() -> None:
    assert report_mode("**Report mode:** AI-assisted (x), checked") == "ai"
    assert report_mode(_state()["report"]) == "template"


def test_short_excerpt_keeps_short_text_and_drops_header() -> None:
    assert short_excerpt("Title > Section\n\nShort body.") == "Short body."


def test_short_excerpt_cuts_long_text_at_a_boundary() -> None:
    body = "First sentence is here. " + "Another sentence follows. " * 30
    result = short_excerpt(f"Title > Section\n\n{body}", limit=100)
    assert result.endswith("...")
    assert len(result) <= 104
    assert "Title" not in result


def test_distance_chart_is_valid_for_every_scenario() -> None:
    for scenario_id in list_scenario_ids():
        scenario = get_scenario(scenario_id)
        for diagnosis in (None, diagnose_scenario(scenario)):
            chart = distance_chart(scenario, diagnosis)
            assert chart is not None
            chart.to_dict()  # raises if the chart specification is invalid


def test_distance_chart_is_none_without_any_distance() -> None:
    observations = tuple(
        SensorObservation(s, "obj_1", 10.0, None, 0.0, MeasurementStatus.MISSING) for s in SensorType
    )
    scenario = Scenario("none", "None", "No distances.", 10.0, observations)
    assert distance_chart(scenario) is None


# -------------------------------------------------------------------- app
def test_app_loads_without_errors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert len(at.selectbox(key="scenario").options) == 7


def test_app_shows_guided_steps_before_running() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    steps = [s.value for s in at.subheader]
    assert "1. Choose a scenario" in steps
    assert "2. Sensor readings" in steps
    assert "3. Run the diagnosis" in steps
    assert len(at.metric) == 0


def test_app_runs_a_diagnosis_with_template_report() -> None:
    at = _run_app(1)  # camera_occlusion
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Overall severity"] == "HIGH"
    assert metrics["Issues detected"] == "3"
    assert len(at.download_button) == 2


def test_app_shows_problem_banner_after_run() -> None:
    at = _run_app(1)
    assert any("3 problems found" in e.value for e in at.error)


def test_app_shows_success_banner_for_normal_scenario() -> None:
    at = _run_app(0)  # normal_agreement
    assert not at.exception
    assert any("no problems found" in s.value for s in at.success)


def test_app_hides_results_when_scenario_changes() -> None:
    at = _run_app(1)
    at.selectbox(key="scenario").select_index(2)
    at.run()
    assert not at.exception
    assert len(at.metric) == 0