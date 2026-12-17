"""Evidence-grounded report writing with a local Ollama model.

The model only writes the explanatory parts (summary, possible causes,
recommended checks). Confirmed observations always come from deterministic
code, and everything the model writes is validated against the evidence.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from agents.diagnostic_agent import (
    build_template_report,
    chunk_body,
    closing_lines,
    confirmed_lines,
    evidence_lines,
    header_lines,
    issue_lines,
    observation_lines,
)
from config.settings import settings
from data.models import Scenario
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import DiagnosticResult

logger = logging.getLogger(__name__)

MAX_CAUSES = 3
MAX_CHECKS = 4
MAX_ATTEMPTS = 2  # the second attempt only happens after a rejected answer
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SENSOR_NAMES = ("lidar", "camera", "radar")
_SUMMARY_MAX_CHARS = 400
_STUFFED_RE = re.compile(r"(?i)possible causes?|recommended checks?|\b\d[.)]\s")

# Topics that may only appear in AI text if the data actually shows that issue.
_TOPIC_GATES: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (
        ("timestamp", "time-stamp", "synchroniz", "clock", "stale", "latency"),
        frozenset({"timestamp_mismatch", "stale_measurement"}),
    ),
    (("dropout", "missing"), frozenset({"missing_measurement"})),
)

SYSTEM_PROMPT = (
    "You are a careful assistant for autonomous-vehicle sensor diagnostics. "
    "You explain results that were already computed by deterministic tools. "
    "Rules: "
    "1) Use ONLY the confirmed observations and the numbered evidence you are given. "
    "2) Never invent measurements or numbers. "
    "3) Describe causes as possibilities, never as facts. "
    "4) Every possible cause must cite evidence IDs copied exactly from the evidence list. "
    "5) If the evidence does not support a cause, do not mention it. "
    "6) Do not blame a sensor that the confirmed observations show as consistent with the others. "
    "7) Keep the summary to two or three sentences; put causes and checks only in their own fields."
)


class PossibleCause(BaseModel):
    """One candidate cause with the evidence that supports it."""

    cause: str = Field(description="One possible cause, phrased as a possibility, in one or two sentences.")
    evidence_ids: list[str] = Field(
        description="IDs of the evidence chunks that support this cause, copied exactly."
    )


class LLMExplanation(BaseModel):
    """Structured output requested from the model."""

    summary: str = Field(
        description="Two or three sentences summarising the situation using only the confirmed observations."
    )
    possible_causes: list[PossibleCause] = Field(description="At most three possible causes.")
    recommended_checks: list[str] = Field(
        description="At most four practical checks suggested by the evidence."
    )


class ReportGenerationError(RuntimeError):
    """Raised when the model output cannot be used."""


Explainer = Callable[[str], LLMExplanation]


# ----------------------------------------------------------------- prompt
def build_prompt(
    scenario: Scenario,
    diagnosis: DiagnosticResult,
    evidence: Sequence[RetrievedEvidence],
    question: str,
    feedback: str = "",
) -> str:
    """Build the user prompt: confirmed facts, numbered evidence, question.

    Args:
        feedback: If given, why the previous answer was rejected (used for the
            second attempt).
    """
    facts = "\n".join([*observation_lines(scenario, diagnosis), *issue_lines(diagnosis)])
    blocks = "\n\n".join(
        f"[{e.chunk_id}] ({e.source}, {e.section})\n{chunk_body(e.text)}" for e in evidence
    )
    asked = question.strip() or "What is wrong with the sensors, and why?"
    prompt = (
        f"CONFIRMED OBSERVATIONS (computed by tools, treat as true):\n{facts}\n\n"
        f"EVIDENCE (retrieved documentation; it may or may not explain the observations):\n{blocks}\n\n"
        f"QUESTION: {asked}\n\n"
        "Write a short summary of the confirmed observations, up to 3 possible causes "
        "(each citing evidence IDs) and up to 4 recommended checks."
    )
    if feedback.strip():
        valid_ids = ", ".join(e.chunk_id for e in evidence)
        prompt += (
            f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: {feedback.strip()}\n"
            f"Answer again. Valid evidence IDs: {valid_ids}. "
            "Only describe causes that match the confirmed observations above."
        )
    return prompt


# ------------------------------------------------------------- validation
def _numbers(text: str) -> set[float]:
    return {round(float(m), 2) for m in _NUMBER_RE.findall(text)}


def _has_unsupported_numbers(text: str, allowed: set[float]) -> bool:
    """True if text contains a number not found in the allowed set.

    Whole numbers up to 10 are ignored ("all 3 sensors" is harmless).
    """
    for match in _NUMBER_RE.findall(text):
        if "." not in match and int(match) <= 10:
            continue
        if round(float(match), 2) not in allowed:
            return True
    return False


def _mentioned_sensors(text: str) -> set[str]:
    lowered = text.lower()
    return {name for name in _SENSOR_NAMES if name in lowered}


def _contradicted_topic(text: str, detected_labels: set[str] | None) -> str:
    """Return the topic if the text discusses an issue type the data does not show."""
    if detected_labels is None:
        return ""
    lowered = text.lower()
    for keywords, labels in _TOPIC_GATES:
        if not (labels & detected_labels) and any(k in lowered for k in keywords):
            return keywords[0]
    return ""


def validate_explanation(
    explanation: LLMExplanation,
    allowed_ids: set[str],
    allowed_text: str,
    fallback_summary: str,
    involved_sensors: set[str] | None = None,
    detected_labels: set[str] | None = None,
) -> tuple[LLMExplanation, list[str]]:
    """Remove anything the evidence or the data does not support.

    Args:
        involved_sensors: Sensors named in a detected issue. A cause that
            mentions sensors but none of these is dropped (None disables this).
        detected_labels: Issue labels the data shows. Text about timestamps or
            dropouts is dropped unless such an issue was detected (None disables this).

    Returns the cleaned explanation and processing notes.

    Raises:
        ReportGenerationError: If no possible cause survives validation. The
            message says why the causes were rejected.
    """
    allowed_numbers = _numbers(allowed_text)
    notes: list[str] = []
    reasons: list[str] = []
    removed = 0

    summary = explanation.summary.strip()
    bad_summary = ""
    if not summary:
        bad_summary = "empty"
    elif len(summary) > _SUMMARY_MAX_CHARS:
        bad_summary = f"too long, {len(summary)} characters"
    elif _STUFFED_RE.search(summary):
        bad_summary = "it contained causes or checks"
    elif _has_unsupported_numbers(summary, allowed_numbers):
        bad_summary = "it contained numbers that are not in the data"
    if bad_summary:
        if summary:
            notes.append(f"The AI summary was replaced by a deterministic summary ({bad_summary}).")
        summary = fallback_summary

    causes: list[PossibleCause] = []
    for item in explanation.possible_causes:
        raw_ids = [x.strip(" []") for x in item.evidence_ids]
        ids = [i for i in dict.fromkeys(raw_ids) if i in allowed_ids]
        text = item.cause.strip()
        mentioned = _mentioned_sensors(text)
        problem = ""
        if not text:
            problem = "empty cause"
        elif not ids:
            problem = f"unknown evidence id(s) {raw_ids}"
        elif _has_unsupported_numbers(text, allowed_numbers):
            problem = "number not found in the data"
        elif involved_sensors is not None and mentioned and not (mentioned & involved_sensors):
            problem = f"blames {sorted(mentioned)} but no detected issue involves it"
        elif topic := _contradicted_topic(text, detected_labels):
            problem = f"discusses '{topic}' but no such issue was detected"
        if problem:
            removed += 1
            reasons.append(f"'{text[:40]}': {problem}")
            continue
        causes.append(PossibleCause(cause=text, evidence_ids=ids))
    if len(causes) > MAX_CAUSES:
        removed += len(causes) - MAX_CAUSES
        causes = causes[:MAX_CAUSES]

    checks: list[str] = []
    for check in explanation.recommended_checks:
        text = check.strip()
        if (
            not text
            or _has_unsupported_numbers(text, allowed_numbers)
            or _contradicted_topic(text, detected_labels)
        ):
            removed += 1
            continue
        checks.append(text)
    if len(checks) > MAX_CHECKS:
        removed += len(checks) - MAX_CHECKS
        checks = checks[:MAX_CHECKS]

    if removed:
        notes.append(
            f"{removed} AI-generated item(s) were removed because they cited unknown evidence, "
            "contained numbers not found in the data, blamed an uninvolved sensor, "
            "or exceeded the limits."
        )
    if not causes:
        detail = "; ".join(reasons[:3]) if reasons else "the model returned no causes"
        raise ReportGenerationError(
            f"the model produced no possible cause supported by the retrieved evidence ({detail})"
        )
    return LLMExplanation(summary=summary, possible_causes=causes, recommended_checks=checks), notes


# ----------------------------------------------------------------- writer
class OllamaReportWriter:
    """Report writer that asks a local Ollama model to explain the results.

    If the first answer is rejected by validation, the model gets one more
    attempt with the rejection reasons. Any other failure (Ollama down,
    timeout, invalid JSON, or two rejected answers) produces the deterministic
    template report with a visible note.
    """

    def __init__(self, explainer: Explainer | None = None, model_name: str | None = None) -> None:
        """Create a writer.

        Args:
            explainer: Function mapping a prompt to an LLMExplanation. Defaults
                to a ChatOllama call; tests inject a fake.
            model_name: Ollama model (default: settings.ollama_model).
        """
        self.model_name = model_name or settings.ollama_model
        self._explainer = explainer

    def _get_explainer(self) -> Explainer:
        if self._explainer is None:
            llm = ChatOllama(
                model=self.model_name,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
                num_predict=settings.llm_max_tokens,
                client_kwargs={"timeout": settings.llm_timeout_s},
            )
            structured = llm.with_structured_output(LLMExplanation)

            def explain(prompt: str) -> LLMExplanation:
                result = structured.invoke([("system", SYSTEM_PROMPT), ("human", prompt)])
                if not isinstance(result, LLMExplanation):
                    raise ReportGenerationError("the model did not return the requested structure")
                return result

            self._explainer = explain
        return self._explainer

    def _explain_validated(
        self,
        scenario: Scenario,
        diagnosis: DiagnosticResult,
        evidence: Sequence[RetrievedEvidence],
        question: str,
    ) -> tuple[LLMExplanation, list[str]]:
        """Ask the model, validate, and retry once if the answer was rejected."""
        explainer = self._get_explainer()
        allowed_text = "\n".join(
            [
                *observation_lines(scenario, diagnosis),
                *issue_lines(diagnosis),
                *(f"{e.chunk_id} {chunk_body(e.text)}" for e in evidence),
            ]
        )
        fallback = (
            f"The deterministic checks found {len(diagnosis.issues)} issue(s); "
            f"overall severity is {diagnosis.severity.value}."
        )
        allowed_ids = {e.chunk_id for e in evidence}
        involved = {s.value for issue in diagnosis.issues for s in issue.sensors}
        detected = {issue.label for issue in diagnosis.issues}

        feedback = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            raw = explainer(build_prompt(scenario, diagnosis, evidence, question, feedback))
            try:
                explanation, notes = validate_explanation(
                    raw, allowed_ids, allowed_text + " " + fallback, fallback, involved, detected
                )
            except ReportGenerationError as exc:
                if attempt == MAX_ATTEMPTS:
                    raise ReportGenerationError(f"after {attempt} attempts, {exc}") from exc
                logger.info("AI answer rejected (attempt %d): %s", attempt, exc)
                feedback = str(exc)
                continue
            if attempt > 1:
                notes.insert(
                    0, "The first AI answer was rejected by the checks; the second attempt is shown."
                )
            return explanation, notes
        raise ReportGenerationError("no AI answer was produced")  # not reachable

    def __call__(
        self,
        scenario: Scenario,
        diagnosis: DiagnosticResult,
        evidence: Sequence[RetrievedEvidence],
        question: str = "",
        errors: Sequence[str] = (),
        evidence_note: str = "",
    ) -> str:
        """Return a Markdown report (AI-assisted, or the template on failure)."""
        if not diagnosis.issues:
            return build_template_report(
                scenario,
                diagnosis,
                evidence,
                question,
                [*errors, "AI explanation skipped: no issues were detected, so there is nothing to explain."],
                evidence_note,
            )
        if not evidence:
            return build_template_report(
                scenario,
                diagnosis,
                evidence,
                question,
                [*errors, "AI report skipped: there is no relevant evidence to ground it."],
                evidence_note,
            )
        try:
            explanation, notes = self._explain_validated(scenario, diagnosis, evidence, question)
        except Exception as exc:  # connection, timeout, parsing, validation
            logger.warning("AI report failed: %s", exc)
            reason = f"{type(exc).__name__}: {str(exc)[:500]}"
            return build_template_report(
                scenario,
                diagnosis,
                evidence,
                question,
                [*errors, f"AI report unavailable ({reason}); showing the template report instead."],
                evidence_note,
            )
        return self._assemble(
            scenario, diagnosis, evidence, question, [*errors, *notes], evidence_note, explanation
        )

    def _assemble(
        self,
        scenario: Scenario,
        diagnosis: DiagnosticResult,
        evidence: Sequence[RetrievedEvidence],
        question: str,
        notes: Sequence[str],
        evidence_note: str,
        explanation: LLMExplanation,
    ) -> str:
        citations = {e.chunk_id: e.citation for e in evidence}
        lines = [
            *header_lines(scenario, diagnosis, question),
            f"**Report mode:** AI-assisted ({self.model_name}), checked against the retrieved evidence",
            *confirmed_lines(scenario, diagnosis),
            "",
            "## Summary",
            "",
            "AI-generated from the confirmed observations above.",
            "",
            explanation.summary,
            "",
            "## Possible explanations from technical documentation",
            "",
            "AI-generated candidate causes, each tied to retrieved documents. "
            "They are not confirmed facts.",
            "",
        ]
        if evidence_note:
            lines += [evidence_note, ""]
        for number, cause in enumerate(explanation.possible_causes, start=1):
            sources = "; ".join(citations[i] for i in cause.evidence_ids)
            lines.append(f"{number}. {cause.cause}")
            lines.append(f"   Sources: {sources}")
        if explanation.recommended_checks:
            lines += ["", "## Recommended checks", "", "AI-generated from the documentation.", ""]
            lines += [f"- {check}" for check in explanation.recommended_checks]
        lines += ["", "## Retrieved evidence", "", *evidence_lines(evidence)]
        lines += closing_lines(notes)
        return "\n".join(lines)