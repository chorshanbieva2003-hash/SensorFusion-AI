"""Tests for the Ollama report writer, using a fake explainer (no LLM needed)."""

import pytest

from agents.diagnostic_agent import build_template_report
from agents.llm_reporter import LLMExplanation, OllamaReportWriter, PossibleCause, build_prompt
from data.scenarios.library import get_scenario
from rag.retriever import RetrievedEvidence
from tools.anomaly_detection import diagnose_scenario
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

BODY = "Header\n\nOcclusion blocks the camera view and shortens the estimate."


def _ev(n: int) -> RetrievedEvidence:
    return RetrievedEvidence(n + 1, f"kb.md::00{n}", "kb.md", f"Sec{n}", BODY, 0.5)


EVIDENCE = [_ev(0), _ev(1)]
SCENARIO = get_scenario("camera_occlusion")
DIAGNOSIS = diagnose_scenario(SCENARIO)


def _cause(text: str, *ids: str) -> PossibleCause:
    return PossibleCause(cause=text, evidence_ids=list(ids) or ["kb.md::000"])


def _expl(causes=None, checks=None, summary="The camera deviates from the other sensors.") -> LLMExplanation:
    return LLMExplanation(
        summary=summary,
        possible_causes=[_cause("The view may be occluded.")] if causes is None else causes,
        recommended_checks=["Inspect the lens."] if checks is None else checks,
    )


def _write(explainer, evidence=EVIDENCE, errors=()) -> str:
    writer = OllamaReportWriter(explainer=explainer, model_name="fake-model")
    return writer(SCENARIO, DIAGNOSIS, evidence, "Why?", errors, "note")


def test_successful_report_structure() -> None:
    report = _write(lambda prompt: _expl())
    order = [
        "## Confirmed observations", "## Summary", "## Possible explanations",
        "## Recommended checks", "## Retrieved evidence", "## Limitations",
    ]
    positions = [report.index(h) for h in order]
    assert positions == sorted(positions)
    assert "AI-assisted (fake-model)" in report
    assert "Sources: kb.md, section 'Sec0' [kb.md::000]" in report


def test_confirmed_section_is_identical_to_template() -> None:
    ai = _write(lambda prompt: _expl())
    template = build_template_report(SCENARIO, DIAGNOSIS, EVIDENCE, "Why?", (), "note")
    ai_part = ai[ai.index("## Confirmed observations"): ai.index("## Summary")].strip()
    tpl_part = template[
        template.index("## Confirmed observations"): template.index("## Possible")
    ].strip()
    assert ai_part == tpl_part


def test_unknown_evidence_id_is_dropped() -> None:
    expl = _expl(causes=[_cause("Possible occlusion."), _cause("Made up.", "nope.md::009")])
    report = _write(lambda prompt: expl)
    assert "1. Possible occlusion." in report
    assert "Made up." not in report
    assert "AI-generated item(s) were removed" in report


def test_all_causes_invalid_falls_back_to_template() -> None:
    report = _write(lambda prompt: _expl(causes=[_cause("Made up.", "nope.md::009")]))
    assert "AI report unavailable" in report
    assert "**Report mode:**" not in report
    assert "## Confirmed observations" in report


def test_explainer_exception_falls_back() -> None:
    def boom(prompt: str) -> LLMExplanation:
        raise ConnectionError("ollama is down")

    report = _write(boom)
    assert "AI report unavailable (ConnectionError" in report
    assert "## Possible explanations" in report


def test_no_evidence_skips_the_model() -> None:
    def must_not_run(prompt: str) -> LLMExplanation:
        raise AssertionError("explainer must not be called without evidence")

    report = _write(must_not_run, evidence=[])
    assert "AI report skipped" in report
    assert "No technical evidence was retrieved." in report


def test_unsupported_number_in_cause_is_dropped() -> None:
    expl = _expl(causes=[_cause("The distance may be 47.3 m."), _cause("Possible occlusion.")])
    report = _write(lambda prompt: expl)
    assert "47.3" not in report
    assert "Possible occlusion." in report


def test_number_matching_ignores_trailing_zero() -> None:
    expl = _expl(causes=[_cause("The reading of 23.4 m may be affected by occlusion.")])
    assert "23.4 m may be affected" in _write(lambda prompt: expl)


def test_summary_with_invented_number_is_replaced() -> None:
    report = _write(lambda prompt: _expl(summary="The camera is off by 99.9 m."))
    assert "99.9" not in report
    assert "The deterministic checks found" in report


def test_small_integers_are_allowed() -> None:
    expl = _expl(causes=[_cause("All 3 sensors should be compared.")])
    assert "All 3 sensors should be compared." in _write(lambda prompt: expl)


def test_lists_are_capped() -> None:
    causes = [_cause(f"Cause {c}.") for c in "ABCDE"]
    checks = [f"Check {c}." for c in "abcdef"]
    report = _write(lambda prompt: _expl(causes=causes, checks=checks))
    assert "3. Cause C." in report and "Cause D." not in report
    assert "Check d." in report and "Check e." not in report


def test_bracketed_ids_are_normalised() -> None:
    expl = _expl(causes=[_cause("Possible occlusion.", "[kb.md::000]")])
    assert "Possible occlusion." in _write(lambda prompt: expl)


def test_prompt_contains_facts_evidence_and_question() -> None:
    prompt = build_prompt(SCENARIO, DIAGNOSIS, EVIDENCE, "Why is it odd?")
    assert "camera: 23.40 m" in prompt
    assert "distance_outlier" in prompt
    assert "[kb.md::000]" in prompt and "[kb.md::001]" in prompt
    assert "QUESTION: Why is it odd?" in prompt


class _FixedRetriever:
    def __init__(self) -> None:
        text = "Header\n\ndegraded confidence outlier deviates disagreement timestamp stale missing dropout"
        self.items = [RetrievedEvidence(1, "kb.md::000", "kb.md", "Good", text, 0.6)]

    def retrieve(self, query, top_k=None, min_score=None):
        return list(self.items)


def test_graph_uses_injected_report_writer() -> None:
    graph = build_diagnostic_graph(_FixedRetriever(), report_writer=lambda *args: "CUSTOM REPORT")
    assert run_diagnosis(SCENARIO, "", graph)["report"] == "CUSTOM REPORT"


def test_graph_end_to_end_with_ai_writer() -> None:
    writer = OllamaReportWriter(explainer=lambda prompt: _expl(), model_name="fake-model")
    graph = build_diagnostic_graph(_FixedRetriever(), report_writer=writer)
    report = run_diagnosis(SCENARIO, "Why?", graph)["report"]
    assert "AI-assisted (fake-model)" in report
    assert "Sources: kb.md, section 'Good' [kb.md::000]" in report

def test_no_issues_skips_the_model() -> None:
    normal = get_scenario("normal_agreement")

    def must_not_run(prompt: str) -> LLMExplanation:
        raise AssertionError("explainer must not be called when there is nothing to explain")

    writer = OllamaReportWriter(explainer=must_not_run, model_name="fake-model")
    report = writer(normal, diagnose_scenario(normal), EVIDENCE, "", (), "")
    assert "AI explanation skipped" in report
    assert "No inconsistencies detected" in report
    assert "**Report mode:**" not in report


def test_stuffed_summary_is_replaced() -> None:
    summary = "Possible causes are multipath. Recommended checks are: 1) look around."
    report = _write(lambda prompt: _expl(summary=summary))
    assert "Possible causes are multipath" not in report
    assert "The deterministic checks found" in report


def test_cause_blaming_uninvolved_sensor_is_dropped() -> None:
    expl = _expl(causes=[_cause("LiDAR may be returning spurious reflections."), _cause("Possible occlusion.")])
    report = _write(lambda prompt: expl)
    assert "spurious" not in report
    assert "Possible occlusion." in report


def test_cause_naming_involved_sensor_is_kept() -> None:
    expl = _expl(causes=[_cause("The camera lens may be dirty.")])
    assert "The camera lens may be dirty." in _write(lambda prompt: expl)


def test_failure_reason_is_reported() -> None:
    report = _write(lambda prompt: _expl(causes=[_cause("Made up.", "nope.md::009")]))
    assert "AI report unavailable" in report
    assert "unknown evidence id" in report

def test_timestamp_cause_dropped_when_no_timestamp_issue() -> None:
    expl = _expl(causes=[_cause("A timestamp mismatch may be present."), _cause("Possible occlusion.")])
    report = _write(lambda prompt: expl)
    assert "A timestamp mismatch may be present." not in report
    assert "Possible occlusion." in report


def test_sync_check_dropped_when_no_timestamp_issue() -> None:
    report = _write(lambda prompt: _expl(checks=["Check clock synchronization.", "Inspect the lens."]))
    assert "Check clock synchronization." not in report
    assert "Inspect the lens." in report


def test_timestamp_cause_kept_when_timestamp_issue_exists() -> None:
    scenario = get_scenario("timestamp_mismatch")
    expl = _expl(causes=[_cause("A timestamp mismatch may exist between sensors.")])
    writer = OllamaReportWriter(explainer=lambda prompt: expl, model_name="fake-model")
    report = writer(scenario, diagnose_scenario(scenario), EVIDENCE, "", (), "")
    assert "A timestamp mismatch may exist between sensors." in report


def test_long_summary_reason_is_reported() -> None:
    report = _write(lambda prompt: _expl(summary="The camera deviates. " * 30))
    assert "replaced by a deterministic summary (too long" in report

def test_second_attempt_is_used_after_a_rejected_answer() -> None:
    answers = [_expl(causes=[_cause("Made up.", "nope.md::009")]), _expl()]
    prompts: list[str] = []

    def explainer(prompt: str) -> LLMExplanation:
        prompts.append(prompt)
        return answers[len(prompts) - 1]

    report = _write(explainer)
    assert len(prompts) == 2
    assert "REJECTED" not in prompts[0]
    assert "REJECTED" in prompts[1] and "unknown evidence id" in prompts[1]
    assert "AI-assisted (fake-model)" in report
    assert "second attempt is shown" in report


def test_two_rejected_answers_fall_back_to_template() -> None:
    calls: list[str] = []

    def explainer(prompt: str) -> LLMExplanation:
        calls.append(prompt)
        return _expl(causes=[_cause("Made up.", "nope.md::009")])

    report = _write(explainer)
    assert len(calls) == 2
    assert "AI report unavailable" in report
    assert "after 2 attempts" in report
    assert "**Report mode:**" not in report


def test_connection_errors_are_not_retried() -> None:
    calls: list[str] = []

    def explainer(prompt: str) -> LLMExplanation:
        calls.append(prompt)
        raise ConnectionError("ollama is down")

    report = _write(explainer)
    assert len(calls) == 1
    assert "AI report unavailable (ConnectionError" in report


def test_feedback_prompt_lists_valid_evidence_ids() -> None:
    prompt = build_prompt(SCENARIO, DIAGNOSIS, EVIDENCE, "Q", "the cause cited a wrong id")
    assert "YOUR PREVIOUS ANSWER WAS REJECTED: the cause cited a wrong id" in prompt
    assert "Valid evidence IDs: kb.md::000, kb.md::001" in prompt
