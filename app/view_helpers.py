"""Pure helper functions for the Streamlit dashboard (no Streamlit imports)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from agents.diagnostic_agent import DISCLAIMER
from data.models import Scenario
from rag.indexer import IndexingError, get_collection
from tools.anomaly_detection import DiagnosticResult, Severity

SENSOR_LABELS: dict[str, str] = {"lidar": "LiDAR", "camera": "Camera", "radar": "Radar"}

_SEVERITY_STYLE: dict[Severity, tuple[str, str]] = {
    Severity.NONE: ("🟢", "green"),
    Severity.LOW: ("🔵", "blue"),
    Severity.MEDIUM: ("🟠", "orange"),
    Severity.HIGH: ("🔴", "red"),
}


def severity_badge(severity: Severity | str) -> str:
    """Markdown for a coloured severity indicator, e.g. '🔴 :red[**HIGH**]'."""
    level = Severity(severity)
    icon, color = _SEVERITY_STYLE[level]
    return f"{icon} :{color}[**{level.value.upper()}**]"


def readings_dataframe(
    scenario: Scenario, diagnosis: DiagnosticResult | None = None
) -> pd.DataFrame:
    """One row per sensor; adds the deviation column once a diagnosis exists."""
    deviations = {d.sensor: d.deviation_m for d in diagnosis.deviations} if diagnosis else {}
    rows: list[dict[str, Any]] = []
    for obs in scenario.observations:
        row: dict[str, Any] = {
            "Sensor": SENSOR_LABELS.get(obs.sensor.value, obs.sensor.value),
            "Distance (m)": obs.distance_m,
            "Confidence": obs.confidence,
            "Status": obs.status.value,
            "Timestamp (s)": obs.timestamp,
        }
        if diagnosis is not None:
            row["Deviation from median (m)"] = deviations.get(obs.sensor)
        rows.append(row)
    return pd.DataFrame(rows)


def export_filename(scenario_id: str, extension: str) -> str:
    """File name for downloaded results, e.g. sensorfusion_camera_occlusion.md."""
    return f"sensorfusion_{scenario_id}.{extension.lstrip('.')}"


def result_to_export_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Collect everything worth exporting from a finished workflow state."""
    grade = state.get("evidence_grade")
    return {
        "app": "SensorFusion AI",
        "disclaimer": DISCLAIMER,
        "scenario": state["scenario"].to_dict(),
        "question": state.get("question", ""),
        "diagnosis": state["diagnosis"].to_dict(),
        "retrieval": {
            "queries": list(state.get("query_history", [])),
            "retry_count": state.get("retry_count", 0),
            "evidence": [e.to_dict() for e in state.get("evidence", [])],
            "grade": None
            if grade is None
            else {
                "sufficient": grade.sufficient,
                "best_score": grade.best_score,
                "reason": grade.reason,
                "uncovered_labels": list(grade.uncovered_labels),
                "relevant_chunk_ids": [e.chunk_id for e in grade.relevant],
            },
        },
        "errors": list(state.get("errors", [])),
        "trace": list(state.get("trace", [])),
        "report_markdown": state.get("report", ""),
    }


def export_json(state: dict[str, Any]) -> str:
    """Pretty-printed JSON export of a workflow state."""
    return json.dumps(result_to_export_dict(state), indent=2, ensure_ascii=False)


def index_chunk_count(
    persist_dir: str | Path | None = None, collection_name: str | None = None
) -> int | None:
    """Number of chunks in the vector index, or None if it does not exist."""
    try:
        return get_collection(persist_dir, collection_name).count()
    except IndexingError:
        return None