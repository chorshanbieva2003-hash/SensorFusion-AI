"""Pure helper functions for the Streamlit dashboard (no Streamlit imports)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd

from agents.diagnostic_agent import DISCLAIMER, chunk_body
from data.models import Scenario
from rag.indexer import IndexingError, get_collection
from tools.anomaly_detection import DiagnosticResult, Severity
from tools.sensor_diagnostics import compute_median_distance

SENSOR_LABELS: dict[str, str] = {"lidar": "LiDAR", "camera": "Camera", "radar": "Radar"}

_SEVERITY_STYLE: dict[Severity, tuple[str, str]] = {
    Severity.NONE: ("🟢", "green"),
    Severity.LOW: ("🔵", "blue"),
    Severity.MEDIUM: ("🟠", "orange"),
    Severity.HIGH: ("🔴", "red"),
}

# Plain-language wording per issue: (one sensor, several sensors).
_PLAIN_ISSUES: dict[str, tuple[str, str]] = {
    "missing_measurement": ("sent no measurement", "sent no measurement"),
    "degraded_status": ("reports a degraded status", "report a degraded status"),
    "low_confidence": ("reports low confidence", "report low confidence"),
    "distance_outlier": (
        "gives a distance far from the others",
        "give a distance far from the others",
    ),
    "sensor_disagreement": ("does not agree with the others", "do not agree with each other"),
    "timestamp_mismatch": ("is out of sync in time", "are out of sync in time"),
    "stale_measurement": ("sent old data", "sent old data"),
}

# Paragraphs at the start of report sections that the dashboard hides.
INTRO_PREFIXES: tuple[str, ...] = (
    "AI-generated candidate causes",
    "AI-generated from the documentation",
    "Retrieved from the knowledge base",
    "Evidence graded",
)


def severity_badge(severity: Severity | str) -> str:
    """Markdown for a coloured severity indicator, e.g. '🔴 :red[**HIGH**]'."""
    level = Severity(severity)
    icon, color = _SEVERITY_STYLE[level]
    return f"{icon} :{color}[**{level.value.upper()}**]"


# ------------------------------------------------------------- plain language
def _join_names(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def plain_findings(diagnosis: DiagnosticResult) -> list[tuple[Severity, str]]:
    """One plain-English sentence per detected issue, in the same order."""
    findings: list[tuple[Severity, str]] = []
    for issue in diagnosis.issues:
        names = [SENSOR_LABELS.get(s.value, s.value) for s in issue.sensors]
        fallback = issue.label.replace("_", " ")
        singular, plural = _PLAIN_ISSUES.get(issue.label, (fallback, fallback))
        verb = singular if len(names) == 1 else plural
        findings.append((issue.severity, f"**{_join_names(names)}** {verb}."))
    return findings


def headline(diagnosis: DiagnosticResult) -> str:
    """One-sentence verdict for the top of the results."""
    count = len(diagnosis.issues)
    if count == 0:
        return "All sensors agree - no problems found."
    noun = "problem" if count == 1 else "problems"
    return f"{count} {noun} found ({diagnosis.severity.value} severity)."


# ------------------------------------------------------------- report parsing
def split_report_sections(report: str) -> dict[str, str]:
    """Split a Markdown report into {heading: body} for its '## ' sections."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in report.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {heading: "\n".join(lines).strip() for heading, lines in sections.items()}


def get_section(sections: dict[str, str], prefix: str) -> str:
    """Body of the first section whose heading starts with the prefix ('' if none)."""
    for heading, body in sections.items():
        if heading.startswith(prefix):
            return body
    return ""


def clean_section(body: str, drop_prefixes: Sequence[str] = INTRO_PREFIXES) -> str:
    """Remove boilerplate paragraphs (by prefix) from a section body."""
    kept = [p for p in body.split("\n\n") if not p.strip().startswith(tuple(drop_prefixes))]
    return "\n\n".join(kept).strip()


def report_mode(report: str) -> str:
    """'ai' if the report was written by the AI model, else 'template'."""
    return "ai" if "**Report mode:** AI-assisted" in report else "template"


def short_excerpt(text: str, limit: int = 280) -> str:
    """Chunk body without its header line, cut at a sentence or word boundary."""
    body = chunk_body(text)
    if len(body) <= limit:
        return body
    cut = body[:limit]
    sentence_end = cut.rfind(". ")
    if sentence_end >= limit // 2:
        cut = cut[: sentence_end + 1]
    else:
        cut = cut[: cut.rfind(" ")] if " " in cut else cut
    return cut.rstrip() + " ..."


# --------------------------------------------------------------------- tables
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


def distance_chart(
    scenario: Scenario, diagnosis: DiagnosticResult | None = None
) -> alt.Chart | alt.LayerChart | None:
    """Bar chart of reported distances with a dashed median line.

    Sensors named in any detected issue are drawn in red. Returns None if no
    sensor delivered a distance.
    """
    flagged = {s for issue in diagnosis.issues for s in issue.sensors} if diagnosis else set()
    rows = [
        {
            "Sensor": SENSOR_LABELS.get(obs.sensor.value, obs.sensor.value),
            "Distance": obs.distance_m,
            "State": "Flagged" if obs.sensor in flagged else "OK",
        }
        for obs in scenario.observations
        if obs.distance_m is not None
    ]
    if not rows:
        return None
    bars = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar()
        .encode(
            x=alt.X("Sensor:N", sort=None, axis=alt.Axis(labelAngle=0), title=None),
            y=alt.Y("Distance:Q", title="Distance (m)", scale=alt.Scale(zero=True)),
            color=alt.Color(
                "State:N",
                scale=alt.Scale(domain=["OK", "Flagged"], range=["#2E86AB", "#D1495B"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=["Sensor", "Distance", "State"],
        )
    )
    median = compute_median_distance(scenario.observations)
    if median is None:
        return bars.properties(height=300)
    rule = (
        alt.Chart(pd.DataFrame({"Distance": [median]}))
        .mark_rule(strokeDash=[6, 4], color="#444444")
        .encode(y="Distance:Q")
    )
    return (bars + rule).properties(height=300)


# --------------------------------------------------------------------- export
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