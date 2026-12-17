"""Report building blocks and the deterministic template report."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from data.models import Scenario
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import DiagnosticResult

DISCLAIMER = (
    "This is a research and diagnostic aid working on simulated data. "
    "It is not a real-time vehicle controller or a certified safety system."
)

# A report writer takes (scenario, diagnosis, evidence, question, errors,
# evidence_note) and returns Markdown.
ReportWriter = Callable[..., str]

_EXCERPT_CHARS = 320


def chunk_body(text: str) -> str:
    """Return a chunk's text without its 'Title > Section' header line."""
    return text.split("\n\n", 1)[-1].strip()


def _excerpt(text: str) -> str:
    body = chunk_body(text)
    if len(body) <= _EXCERPT_CHARS:
        return body
    return body[:_EXCERPT_CHARS].rsplit(" ", 1)[0] + " ..."


def observation_lines(scenario: Scenario, diagnosis: DiagnosticResult) -> list[str]:
    """Bullet lines describing every sensor reading plus the summary numbers."""
    lines: list[str] = []
    for obs in scenario.observations:
        if obs.distance_m is None:
            lines.append(f"- {obs.sensor.value}: no measurement (status {obs.status.value})")
        else:
            lines.append(
                f"- {obs.sensor.value}: {obs.distance_m:.2f} m, "
                f"confidence {obs.confidence:.2f}, status {obs.status.value}"
            )
    if diagnosis.median_distance_m is not None:
        lines.append(f"- Median distance: {diagnosis.median_distance_m:.2f} m")
    lines.append(f"- Timestamp spread: {diagnosis.timestamp_spread_s:.3f} s")
    return lines


def issue_lines(diagnosis: DiagnosticResult) -> list[str]:
    """Bullet lines describing every detected issue."""
    if not diagnosis.issues:
        return ["- No inconsistencies detected by the deterministic checks."]
    return [
        f"- [{issue.severity.value.upper()}] {issue.label}: {issue.description}"
        for issue in diagnosis.issues
    ]


def header_lines(scenario: Scenario, diagnosis: DiagnosticResult, question: str) -> list[str]:
    """Title, severity, and question."""
    lines = [
        f"# Diagnostic report: {scenario.name}",
        "",
        f"**Overall severity:** {diagnosis.severity.value.upper()}",
    ]
    if question.strip():
        lines.append(f"**Question:** {question.strip()}")
    return lines


def confirmed_lines(scenario: Scenario, diagnosis: DiagnosticResult) -> list[str]:
    """The 'Confirmed observations' section (always deterministic)."""
    return [
        "",
        "## Confirmed observations",
        "",
        "Computed by deterministic tools from the sensor data.",
        "",
        *observation_lines(scenario, diagnosis),
        "",
        *issue_lines(diagnosis),
    ]


def evidence_lines(evidence: Sequence[RetrievedEvidence]) -> list[str]:
    """Citation plus excerpt for each evidence chunk."""
    if not evidence:
        return ["No technical evidence was retrieved."]
    lines: list[str] = []
    for item in evidence:
        lines.append(f"- **{item.citation}** (similarity {item.score:.2f})")
        lines.append(f"  {_excerpt(item.text)}")
    return lines


def closing_lines(errors: Sequence[str]) -> list[str]:
    """Processing notes (if any) and the limitations statement."""
    lines: list[str] = []
    if errors:
        lines += ["", "## Processing notes", "", *[f"- {error}" for error in errors]]
    lines += ["", "## Limitations", "", DISCLAIMER]
    return lines


def build_template_report(
    scenario: Scenario,
    diagnosis: DiagnosticResult,
    evidence: Sequence[RetrievedEvidence],
    question: str = "",
    errors: Sequence[str] = (),
    evidence_note: str = "",
) -> str:
    """Build a Markdown report with confirmed observations kept separate
    from possible explanations drawn from the knowledge base."""
    lines = [
        *header_lines(scenario, diagnosis, question),
        *confirmed_lines(scenario, diagnosis),
        "",
        "## Possible explanations from technical documentation",
        "",
        "Retrieved from the knowledge base. These are candidate causes, not confirmed facts.",
        "",
    ]
    if evidence_note:
        lines += [evidence_note, ""]
    lines += evidence_lines(evidence)
    lines += closing_lines(errors)
    return "\n".join(lines)