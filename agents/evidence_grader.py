"""Deterministic grading of retrieved evidence (relevance and sufficiency)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from config.settings import settings
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import DiagnosticResult

# Words that show a chunk actually discusses an issue type.
COVERAGE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "missing_measurement": ("missing", "dropout"),
    "degraded_status": ("degraded",),
    "low_confidence": ("confidence",),
    "distance_outlier": ("outlier", "deviat", "discrepan"),
    "sensor_disagreement": ("disagree",),
    "timestamp_mismatch": ("timestamp",),
    "stale_measurement": ("stale",),
}


@dataclass(frozen=True)
class EvidenceGrade:
    """Result of grading one retrieval attempt.

    Attributes:
        sufficient: True if the evidence can support a report.
        relevant: Retrieved chunks that reached the relevance threshold.
        uncovered_labels: Detected issues no relevant chunk discusses.
        best_score: Highest similarity among all retrieved chunks.
        reason: Short explanation when the evidence is insufficient.
    """

    sufficient: bool
    relevant: tuple[RetrievedEvidence, ...]
    uncovered_labels: tuple[str, ...]
    best_score: float
    reason: str


def grade_evidence(
    evidence: Sequence[RetrievedEvidence],
    diagnosis: DiagnosticResult,
    threshold: float | None = None,
) -> EvidenceGrade:
    """Grade evidence: keep relevant chunks, then check issue coverage."""
    limit = settings.evidence_min_score if threshold is None else threshold
    labels = tuple(dict.fromkeys(issue.label for issue in diagnosis.issues))
    best = max((e.score for e in evidence), default=0.0)

    if not evidence:
        return EvidenceGrade(False, (), labels, best, "no evidence was retrieved")

    relevant = tuple(e for e in evidence if e.score >= limit)
    if not relevant:
        return EvidenceGrade(
            False, (), labels, best,
            f"no retrieved chunk reached the relevance threshold ({limit:g})",
        )

    texts = [e.text.lower() for e in relevant]
    uncovered: list[str] = []
    for label in labels:
        keywords = COVERAGE_KEYWORDS.get(label)
        if keywords and not any(k in t for t in texts for k in keywords):
            uncovered.append(label)

    if uncovered:
        return EvidenceGrade(
            False, relevant, tuple(uncovered), best,
            f"relevant chunks do not cover: {', '.join(uncovered)}",
        )
    return EvidenceGrade(True, relevant, (), best, "")


def describe_grade(grade: EvidenceGrade, attempts: int) -> str:
    """One-sentence summary of the grade for the report."""
    tries = f"{attempts} retrieval attempt(s)"
    if grade.sufficient:
        return (
            f"Evidence graded sufficient after {tries}: "
            f"{len(grade.relevant)} relevant chunk(s), best similarity {grade.best_score:.2f}."
        )
    note = f"Evidence graded INSUFFICIENT after {tries}: {grade.reason}."
    return note + " Treat the explanations below with extra caution."