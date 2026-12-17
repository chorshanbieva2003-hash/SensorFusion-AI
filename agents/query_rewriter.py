"""Deterministic query rewriting for retrieval retries."""

from __future__ import annotations

from collections.abc import Sequence

from agents.evidence_grader import EvidenceGrade
from tools.anomaly_detection import DiagnosticResult

# Phrases written in the vocabulary of the knowledge base.
REWRITE_PHRASES: dict[str, str] = {
    "missing_measurement": "sensor dropout no distance delivered, redundancy reduced",
    "degraded_status": "occlusion or contamination causes degraded status and unreliable estimate",
    "low_confidence": "low confidence means the estimate should be down-weighted",
    "distance_outlier": "outlier sensor deviates from the median while the others agree",
    "sensor_disagreement": "several sensors disagree, calibration error or association mistake",
    "timestamp_mismatch": "timestamps not synchronized, clock drift and latency",
    "stale_measurement": "stale data much older than the reference time, pipeline delay",
}

_FALLBACK = "sensor fusion principles cross-checking distance estimates confidence"


def rewrite_query(
    previous_queries: Sequence[str],
    diagnosis: DiagnosticResult,
    grade: EvidenceGrade,
    attempt: int,
) -> str:
    """Produce a new retrieval query that differs from all earlier ones.

    Attempt 1 targets the issues the evidence did not cover. Later attempts
    broaden the search to failure modes and diagnostic guidance for all issues.
    """
    sensors_by_label = {
        issue.label: " ".join(s.value for s in issue.sensors) for issue in diagnosis.issues
    }
    all_labels = list(sensors_by_label)

    def phrases(labels: Sequence[str]) -> list[str]:
        return [
            f"{sensors_by_label.get(label, '')} {REWRITE_PHRASES.get(label, label)}".strip()
            for label in labels
        ]

    if attempt <= 1:
        targets = list(grade.uncovered_labels) or all_labels
        parts = phrases(targets) or [_FALLBACK]
        query = ". ".join(parts)
    else:
        parts = phrases(all_labels) or [_FALLBACK]
        query = "sensor failure modes and diagnostic guidance. " + ". ".join(parts)

    seen = {q.strip().lower() for q in previous_queries}
    while query.strip().lower() in seen:
        query += " troubleshooting"
    return query