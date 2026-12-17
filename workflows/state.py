"""State shared by all nodes of the diagnostic workflow."""

import operator
from typing import Annotated

from typing_extensions import TypedDict

from agents.evidence_grader import EvidenceGrade
from data.models import Scenario
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import DiagnosticResult


class DiagnosticState(TypedDict, total=False):
    """Data flowing through the diagnostic graph.

    Inputs: scenario, question.
    Written by nodes: diagnosis, retrieval_query, evidence, retrieval_failed,
        evidence_grade, retry_count, report.
    Accumulated across nodes (reducer = list concatenation): query_history,
        errors, trace.
    """

    scenario: Scenario
    question: str
    diagnosis: DiagnosticResult
    retrieval_query: str
    evidence: list[RetrievedEvidence]
    retrieval_failed: bool
    evidence_grade: EvidenceGrade
    retry_count: int
    query_history: Annotated[list[str], operator.add]
    report: str
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]


def initial_state(scenario: Scenario, question: str = "") -> DiagnosticState:
    """Build the starting state for one diagnostic run."""
    return {
        "scenario": scenario,
        "question": question,
        "retry_count": 0,
        "retrieval_failed": False,
        "query_history": [],
        "errors": [],
        "trace": [],
    }