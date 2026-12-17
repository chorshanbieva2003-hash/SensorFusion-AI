"""LangGraph diagnostic workflow with evidence grading and bounded retries.

START -> diagnose -> retrieve -> grade -> report -> END
                        ^          |
                        +- rewrite +   (only while evidence is insufficient
                                        and retries remain)
"""

import logging
import sys
from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph

from agents.diagnostic_agent import ReportWriter, build_template_report
from agents.evidence_grader import describe_grade, grade_evidence
from agents.query_rewriter import rewrite_query
from config.settings import settings
from data.models import Scenario
from data.scenarios.library import get_scenario
from rag.retriever import RetrievalError, RetrievedEvidence, Retriever
from tools.anomaly_detection import DiagnosticResult, diagnose_scenario
from workflows.state import DiagnosticState, initial_state

logger = logging.getLogger(__name__)

NODE_DIAGNOSE = "diagnose"
NODE_RETRIEVE = "retrieve"
NODE_GRADE = "grade"
NODE_REWRITE = "rewrite"
NODE_REPORT = "report"

_FALLBACK_QUERY = "normal sensor agreement cross-checking distance estimates"

_LABEL_PHRASES: dict[str, str] = {
    "missing_measurement": "missing measurement sensor dropout",
    "degraded_status": "degraded sensor status",
    "low_confidence": "low confidence reading",
    "distance_outlier": "distance outlier deviating from the other sensors",
    "sensor_disagreement": "sensor disagreement, no single sensor to blame",
    "timestamp_mismatch": "timestamp mismatch synchronization",
    "stale_measurement": "stale measurement old data",
}

# When ONE sensor is at fault, also search for that sensor's typical failure
# mode, in the vocabulary of the knowledge base.
_HINTED_LABELS = frozenset({"degraded_status", "low_confidence", "distance_outlier"})
_SENSOR_HINTS: dict[str, str] = {
    "camera": "camera occlusion lens contamination glare",
    "radar": "radar multipath ghost targets reflections",
    "lidar": "lidar spurious return from reflective surfaces",
}


class EvidenceRetriever(Protocol):
    """Anything that can retrieve evidence; lets tests inject a fake."""

    def retrieve(
        self, query: str, top_k: int | None = None, min_score: float | None = None
    ) -> list[RetrievedEvidence]: ...


def build_retrieval_query(diagnosis: DiagnosticResult, question: str = "") -> str:
    """Turn detected issues (and the user's question) into a search query."""
    parts: list[str] = []
    hints: dict[str, None] = {}  # ordered, de-duplicated
    for issue in diagnosis.issues:
        sensors = " ".join(s.value for s in issue.sensors)
        parts.append(f"{sensors} {_LABEL_PHRASES.get(issue.label, issue.label)}")
        if issue.label in _HINTED_LABELS:
            for sensor in issue.sensors:
                hint = _SENSOR_HINTS.get(sensor.value)
                if hint:
                    hints[hint] = None
    parts.extend(hints)
    if not parts:
        parts.append(_FALLBACK_QUERY)
    if question.strip():
        parts.append(question.strip())
    return ". ".join(parts)


def build_diagnostic_graph(
    retriever: EvidenceRetriever | None = None,
    max_retries: int | None = None,
    min_score: float | None = None,
    report_writer: ReportWriter | None = None,
) -> Any:
    """Build and compile the diagnostic workflow.

    Args:
        retriever: Evidence source (default: the ChromaDB-backed Retriever).
        max_retries: Maximum query rewrites (default: settings.max_retrieval_retries).
        min_score: Relevance threshold (default: settings.evidence_min_score).
        report_writer: Function that writes the final report (default: the
            deterministic template; pass OllamaReportWriter() for the AI report).
    """
    evidence_source: EvidenceRetriever = retriever or Retriever()
    retry_limit = settings.max_retrieval_retries if max_retries is None else max_retries
    threshold = settings.evidence_min_score if min_score is None else min_score
    if retry_limit < 0:
        raise ValueError(f"max_retries must be >= 0, got {retry_limit}")
    writer: ReportWriter = report_writer or build_template_report

    def diagnose_node(state: DiagnosticState) -> dict[str, Any]:
        diagnosis = diagnose_scenario(state["scenario"])
        return {
            "diagnosis": diagnosis,
            "trace": [
                f"diagnose: {len(diagnosis.issues)} issue(s), severity {diagnosis.severity.value}"
            ],
        }

    def retrieve_node(state: DiagnosticState) -> dict[str, Any]:
        query = state.get("retrieval_query") or build_retrieval_query(
            state["diagnosis"], state.get("question", "")
        )
        try:
            evidence = evidence_source.retrieve(query, top_k=settings.retrieval_top_k)
        except RetrievalError as exc:
            logger.warning("Retrieval failed: %s", exc)
            return {
                "retrieval_query": query,
                "query_history": [query],
                "evidence": [],
                "retrieval_failed": True,
                "errors": [f"Evidence retrieval failed: {exc}"],
                "trace": ["retrieve: failed, continuing without evidence"],
            }
        best = f", best score {evidence[0].score:.3f}" if evidence else ""
        return {
            "retrieval_query": query,
            "query_history": [query],
            "evidence": evidence,
            "retrieval_failed": False,
            "trace": [f"retrieve: {len(evidence)} chunk(s){best}"],
        }

    def grade_node(state: DiagnosticState) -> dict[str, Any]:
        grade = grade_evidence(state.get("evidence", []), state["diagnosis"], threshold)
        if grade.sufficient:
            summary = (
                f"grade: sufficient ({len(grade.relevant)} relevant chunk(s), "
                f"best score {grade.best_score:.3f})"
            )
        else:
            summary = f"grade: insufficient ({grade.reason})"
        return {"evidence_grade": grade, "trace": [summary]}

    def route_after_grade(state: DiagnosticState) -> str:
        if state["evidence_grade"].sufficient or state.get("retrieval_failed", False):
            return NODE_REPORT
        if state.get("retry_count", 0) >= retry_limit:
            return NODE_REPORT
        return NODE_REWRITE

    def rewrite_node(state: DiagnosticState) -> dict[str, Any]:
        attempt = state.get("retry_count", 0) + 1
        query = rewrite_query(
            state.get("query_history", []),
            state["diagnosis"],
            state["evidence_grade"],
            attempt,
        )
        return {
            "retrieval_query": query,
            "retry_count": attempt,
            "trace": [f"rewrite: attempt {attempt}/{retry_limit} -> {query}"],
        }

    def report_node(state: DiagnosticState) -> dict[str, Any]:
        grade = state.get("evidence_grade")
        evidence = list(grade.relevant) if grade else state.get("evidence", [])
        note = describe_grade(grade, len(state.get("query_history", []))) if grade else ""
        report = writer(
            state["scenario"],
            state["diagnosis"],
            evidence,
            state.get("question", ""),
            state.get("errors", []),
            note,
        )
        return {"report": report, "trace": [f"report: {len(report)} characters"]}

    builder = StateGraph(DiagnosticState)
    builder.add_node(NODE_DIAGNOSE, diagnose_node)
    builder.add_node(NODE_RETRIEVE, retrieve_node)
    builder.add_node(NODE_GRADE, grade_node)
    builder.add_node(NODE_REWRITE, rewrite_node)
    builder.add_node(NODE_REPORT, report_node)
    builder.add_edge(START, NODE_DIAGNOSE)
    builder.add_edge(NODE_DIAGNOSE, NODE_RETRIEVE)
    builder.add_edge(NODE_RETRIEVE, NODE_GRADE)
    builder.add_conditional_edges(
        NODE_GRADE,
        route_after_grade,
        {NODE_REPORT: NODE_REPORT, NODE_REWRITE: NODE_REWRITE},
    )
    builder.add_edge(NODE_REWRITE, NODE_RETRIEVE)
    builder.add_edge(NODE_REPORT, END)
    return builder.compile()


def run_diagnosis(
    scenario: Scenario, question: str = "", graph: Any | None = None
) -> dict[str, Any]:
    """Run the workflow for one scenario and return the final state."""
    compiled = graph or build_diagnostic_graph()
    return compiled.invoke(initial_state(scenario, question))


def main() -> None:
    """Command-line demo: python -m workflows.diagnostic_graph [--llm] [scenario_id] [question]."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    use_llm = "--llm" in args
    args = [a for a in args if a != "--llm"]
    scenario_id = args[0] if args else "camera_occlusion"
    question = " ".join(args[1:]) or "What is wrong with the sensors, and why?"

    report_writer = None
    if use_llm:
        from agents.llm_reporter import OllamaReportWriter

        report_writer = OllamaReportWriter()
    graph = build_diagnostic_graph(report_writer=report_writer)
    result = run_diagnosis(get_scenario(scenario_id), question, graph)
    print("\n".join(result["trace"]))
    print()
    print(result["report"])


if __name__ == "__main__":
    main()