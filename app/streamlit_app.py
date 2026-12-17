"""SensorFusion AI - Streamlit dashboard.

Run from the project root:  streamlit run app/streamlit_app.py
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from agents.diagnostic_agent import DISCLAIMER  # noqa: E402
from agents.evidence_grader import describe_grade  # noqa: E402
from app.view_helpers import (  # noqa: E402
    export_filename,
    export_json,
    index_chunk_count,
    readings_dataframe,
    severity_badge,
)
from config.settings import settings  # noqa: E402
from data.scenarios.library import build_all_scenarios, list_scenario_ids  # noqa: E402
from rag.indexer import build_index  # noqa: E402
from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis  # noqa: E402

DEFAULT_QUESTION = "What is wrong with the sensors, and why?"

st.set_page_config(page_title="SensorFusion AI", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Loading the diagnostic workflow...")
def get_graph(use_llm: bool):
    """Compile the workflow once per report mode and reuse it."""
    if use_llm:
        from agents.llm_reporter import OllamaReportWriter

        return build_diagnostic_graph(report_writer=OllamaReportWriter())
    return build_diagnostic_graph()


def render_sidebar(scenarios: dict) -> tuple[str, str, bool, bool]:
    """Draw the controls; return (scenario_id, question, use_llm, run_clicked)."""
    with st.sidebar:
        st.title("SensorFusion AI")
        st.caption("Autonomous vehicle sensor fusion diagnostics")
        scenario_id = st.selectbox(
            "Scenario",
            list_scenario_ids(),
            format_func=lambda sid: scenarios[sid].name,
            key="scenario",
        )
        question = st.text_input("Question", value=DEFAULT_QUESTION, key="question")
        use_llm = st.checkbox(
            f"Write the report with the local AI model ({settings.ollama_model})",
            value=True,
            key="use_llm",
            help="Needs Ollama running. If it is unreachable, the app falls back to a template report.",
        )
        run_clicked = st.button("Run diagnosis", type="primary", key="run_diagnosis")

        st.divider()
        if st.button("Rebuild knowledge index", key="rebuild_index"):
            with st.spinner("Indexing the knowledge base..."):
                try:
                    stats = build_index()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")
                else:
                    st.cache_resource.clear()
                    st.success(f"Indexed {stats.chunks} chunks from {stats.documents} documents.")
        count = index_chunk_count()
        if count is None:
            st.warning("Knowledge index not found. Click 'Rebuild knowledge index'.")
        else:
            st.caption(f"Knowledge index: {count} chunks")
        st.caption(DISCLAIMER)
    return scenario_id, question, use_llm, run_clicked


def run_workflow(scenario, scenario_id: str, question: str, use_llm: bool) -> None:
    """Run the LangGraph workflow and keep the result in session state."""
    try:
        with st.spinner("Running the diagnostic workflow..."):
            started = time.perf_counter()
            state = run_diagnosis(scenario, question, get_graph(use_llm))
            elapsed = time.perf_counter() - started
    except Exception as exc:
        st.session_state.pop("result", None)
        st.error(f"The diagnostic workflow failed: {type(exc).__name__}: {exc}")
        return
    st.session_state["result"] = {
        "scenario_id": scenario_id,
        "state": state,
        "elapsed_s": elapsed,
    }


def render_overview(scenario) -> None:
    st.header("Project overview")
    st.write(
        "SensorFusion AI simulates LiDAR, camera, and radar distance observations, checks them "
        "with deterministic Python tools, retrieves engineering documentation (RAG), and writes "
        "an evidence-grounded diagnostic report with a local LLM."
    )
    st.markdown(
        "**Pipeline:** 1. diagnose (Python tools) -> 2. retrieve evidence (ChromaDB) -> "
        "3. grade evidence, rewrite the query and retry if it is weak (bounded) -> "
        "4. write the report (Ollama)."
    )
    st.info(DISCLAIMER)
    st.subheader(scenario.name)
    st.write(scenario.description)
    expected = ", ".join(scenario.expected_issues) or "no issues"
    st.caption(f"Ground truth for this simulated scenario: {expected}")


def render_sensors(scenario, state) -> None:
    st.header("Sensor measurements")
    diagnosis = state["diagnosis"] if state else None
    frame = readings_dataframe(scenario, diagnosis)
    st.dataframe(frame, hide_index=True)
    st.bar_chart(frame.set_index("Sensor")["Distance (m)"])
    if diagnosis is None:
        st.caption("Run the diagnosis to add each sensor's deviation from the median.")


def render_diagnosis(state) -> None:
    st.header("Diagnosis")
    diagnosis = state["diagnosis"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall severity", diagnosis.severity.value.upper())
    col2.metric("Issues detected", len(diagnosis.issues))
    median = diagnosis.median_distance_m
    col3.metric("Median distance", "n/a" if median is None else f"{median:.2f} m")
    col4.metric("Timestamp spread", f"{diagnosis.timestamp_spread_s:.3f} s")
    st.markdown(f"Severity: {severity_badge(diagnosis.severity)}")

    if not diagnosis.issues:
        st.success("No inconsistencies detected by the deterministic checks.")
    for issue in diagnosis.issues:
        sensors = ", ".join(s.value for s in issue.sensors)
        st.markdown(
            f"{severity_badge(issue.severity)} **{issue.label}** ({sensors})  \n{issue.description}"
        )

    with st.expander("Agent workflow trace"):
        st.code("\n".join(state["trace"]), language=None)
        st.caption(f"Query rewrites used: {state.get('retry_count', 0)}")


def render_evidence(state) -> None:
    st.header("Retrieved technical evidence")
    for error in state.get("errors", []):
        st.error(error)
    grade = state.get("evidence_grade")
    if grade is not None:
        message = describe_grade(grade, len(state.get("query_history", [])))
        (st.success if grade.sufficient else st.warning)(message)
    with st.expander("Retrieval queries used"):
        for number, query in enumerate(state.get("query_history", []), start=1):
            st.write(f"{number}. {query}")
    relevant_ids = {e.chunk_id for e in grade.relevant} if grade else set()
    evidence = state.get("evidence", [])
    if not evidence:
        st.info("No evidence was retrieved.")
    for item in evidence:
        mark = "relevant" if item.chunk_id in relevant_ids else "below threshold"
        with st.expander(f"{item.rank}. {item.citation} - similarity {item.score:.2f} ({mark})"):
            st.write(item.text)


def render_report(state, scenario_id: str, elapsed_s: float) -> None:
    st.header("Diagnostic report")
    st.caption(f"Generated in {elapsed_s:.1f} s")
    st.markdown(state["report"])
    st.divider()
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download report (Markdown)",
        data=state["report"],
        file_name=export_filename(scenario_id, "md"),
        mime="text/markdown",
        key="download_md",
    )
    col2.download_button(
        "Download full results (JSON)",
        data=export_json(state),
        file_name=export_filename(scenario_id, "json"),
        mime="application/json",
        key="download_json",
    )


def main() -> None:
    scenarios = build_all_scenarios()
    scenario_id, question, use_llm, run_clicked = render_sidebar(scenarios)
    scenario = scenarios[scenario_id]

    if run_clicked:
        run_workflow(scenario, scenario_id, question, use_llm)

    result = st.session_state.get("result")
    if result is not None and result["scenario_id"] != scenario_id:
        result = None  # belongs to a different scenario
    state = result["state"] if result else None

    tabs = st.tabs(["Overview", "Sensor measurements", "Diagnosis", "Evidence", "Report"])
    with tabs[0]:
        render_overview(scenario)
    with tabs[1]:
        render_sensors(scenario, state)
    for index, render in ((2, render_diagnosis), (3, render_evidence)):
        with tabs[index]:
            if state is None:
                st.info("Choose a scenario and click 'Run diagnosis' in the sidebar.")
            else:
                render(state)
    with tabs[4]:
        if state is None:
            st.info("Choose a scenario and click 'Run diagnosis' in the sidebar.")
        else:
            render_report(state, scenario_id, result["elapsed_s"])


main()