"""SensorFusion AI - Streamlit dashboard.

Run from the project root:  python main.py app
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
    clean_section,
    distance_chart,
    export_filename,
    export_json,
    get_section,
    headline,
    index_chunk_count,
    plain_findings,
    readings_dataframe,
    report_mode,
    severity_badge,
    short_excerpt,
    split_report_sections,
)
from config.settings import settings  # noqa: E402
from data.scenarios.library import TRUE_DISTANCE_M, build_all_scenarios, list_scenario_ids  # noqa: E402
from rag.indexer import build_index  # noqa: E402
from tools.anomaly_detection import Severity  # noqa: E402
from workflows.diagnostic_graph import build_diagnostic_graph  # noqa: E402
from workflows.state import initial_state  # noqa: E402

DEFAULT_QUESTION = "What is wrong with the sensors, and why?"

STEP_LABELS = {
    "diagnose": "Checked whether the sensors agree",
    "retrieve": "Looked up technical documents",
    "grade": "Checked that the documents are relevant",
    "rewrite": "Searched again with better keywords",
    "report": "Wrote the report",
}

BANNERS = {
    Severity.NONE: st.success,
    Severity.LOW: st.info,
    Severity.MEDIUM: st.warning,
    Severity.HIGH: st.error,
}

st.set_page_config(
    page_title="SensorFusion AI",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading the diagnostic workflow...")
def get_graph(use_llm: bool):
    """Compile the workflow once per report mode and reuse it."""
    if use_llm:
        from agents.llm_reporter import OllamaReportWriter

        return build_diagnostic_graph(report_writer=OllamaReportWriter())
    return build_diagnostic_graph()


# ------------------------------------------------------------------- sidebar
def render_sidebar() -> int | None:
    """Knowledge-base controls and the disclaimer. Returns the index size."""
    with st.sidebar:
        st.header("About")
        st.write(
            "SensorFusion AI is a demo on simulated data. It is a research aid, "
            "not a vehicle controller or a certified safety system."
        )
        st.header("Knowledge base")
        st.caption("The technical documents the app searches for explanations.")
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
            st.warning("Knowledge index not found.")
        else:
            st.caption(f"Index ready: {count} chunks")
    return count


# ---------------------------------------------------------------------- hero
def render_hero() -> None:
    st.title("📡 SensorFusion AI")
    st.markdown(
        "#### Do a car's LiDAR, camera and radar agree on how far away an object is? "
        "Find out, and learn why they might not."
    )
    cards = [
        ("1. Simulate", "Pick a situation. Each sensor reports a distance to the same object."),
        ("2. Check", "Python tools compare the readings and flag outliers, low confidence and timing problems."),
        ("3. Explain", "The app looks up engineering documents and writes the most likely causes."),
    ]
    for column, (title, text) in zip(st.columns(3), cards):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)


# --------------------------------------------------------------------- steps
def render_step_scenario(scenarios: dict) -> str:
    st.subheader("1. Choose a scenario")
    scenario_id = st.selectbox(
        "Simulated situation",
        list_scenario_ids(),
        format_func=lambda sid: scenarios[sid].name,
        key="scenario",
    )
    st.info(scenarios[scenario_id].description)
    return scenario_id


def render_readings(scenario, state) -> None:
    diagnosis = state["diagnosis"] if state else None
    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        chart = distance_chart(scenario, diagnosis)
        if chart is None:
            st.warning("No sensor delivered a distance.")
        else:
            st.altair_chart(chart)
    with table_col:
        st.dataframe(readings_dataframe(scenario, diagnosis), hide_index=True)
    caption = (
        f"Each bar is the distance one sensor reports. The object is really {TRUE_DISTANCE_M:g} m "
        "away in this simulation. The dashed line is the median of the sensors."
    )
    if diagnosis is not None:
        caption += " Red bars are sensors the checks flagged."
    st.caption(caption)
    for obs in scenario.observations:
        if obs.distance_m is None:
            st.caption(f"{obs.sensor.value.capitalize()} sent no measurement.")


def render_run_controls() -> tuple[str, bool, bool]:
    st.subheader("3. Run the diagnosis")
    question = st.text_input("Your question (optional)", value=DEFAULT_QUESTION, key="question")
    use_llm = st.checkbox(
        f"Explain with the local AI model ({settings.ollama_model}) - slower, 10 to 60 seconds",
        value=True,
        key="use_llm",
        help="Needs Ollama running. If it is unavailable you still get a standard report.",
    )
    clicked = st.button("Run diagnosis", type="primary", key="run_diagnosis")
    return question, use_llm, clicked


def run_workflow(scenario, scenario_id: str, question: str, use_llm: bool) -> None:
    """Run the workflow with live progress and keep the result in session state."""
    graph = get_graph(use_llm)
    started = time.perf_counter()
    final = None
    shown = 0
    with st.status("Running the diagnosis...", expanded=True) as status:
        if use_llm:
            st.caption("The AI report can take up to a minute on a CPU.")
        try:
            for snapshot in graph.stream(initial_state(scenario, question), stream_mode="values"):
                final = snapshot
                trace = snapshot.get("trace", [])
                for line in trace[shown:]:
                    node = line.split(":")[0]
                    st.write(f"✅ {STEP_LABELS.get(node, node)}")
                shown = len(trace)
        except Exception as exc:
            status.update(label="The diagnosis failed", state="error")
            st.session_state.pop("result", None)
            st.error(f"{type(exc).__name__}: {exc}")
            return
        elapsed = time.perf_counter() - started
        status.update(label=f"Finished in {elapsed:.1f} s", state="complete", expanded=False)
    st.session_state["result"] = {
        "scenario_id": scenario_id,
        "state": final,
        "elapsed_s": elapsed,
        "use_llm": use_llm,
    }


# ------------------------------------------------------------------- results
def render_document_cards(state: dict) -> None:
    """Show the relevant retrieved documents as cards (used when no AI text exists)."""
    st.caption(
        "Passages from the technical documents that relate to these findings. "
        "They are possibilities, not confirmed facts."
    )
    grade = state.get("evidence_grade")
    items = list(grade.relevant) if grade else []
    if not items:
        st.info("No relevant technical documents were found.")
        return
    for item in items:
        with st.container(border=True):
            st.markdown(f"**{item.section or item.source}**")
            st.caption(f"{item.source} - match score {item.score:.2f}")
            st.write(short_excerpt(item.text))


def render_results(result: dict) -> None:
    state = result["state"]
    diagnosis = state["diagnosis"]
    report = state["report"]
    sections = split_report_sections(report)
    mode = report_mode(report)

    st.divider()
    st.header("Results")
    BANNERS[diagnosis.severity](f"**{headline(diagnosis)}**")
    col1, col2, col3 = st.columns(3)
    col1.metric("Overall severity", diagnosis.severity.value.upper())
    col2.metric("Issues detected", len(diagnosis.issues))
    median = diagnosis.median_distance_m
    col3.metric("Median distance", "n/a" if median is None else f"{median:.2f} m")

    if diagnosis.issues:
        st.subheader("What the checks found")
        for (severity, text), issue in zip(plain_findings(diagnosis), diagnosis.issues):
            st.markdown(f"{severity_badge(severity)} {text}")
            st.caption(issue.description)

        if result["use_llm"] and mode != "ai":
            st.warning(
                "The AI explanation was not used for this report (Ollama unavailable, or its answer "
                "did not pass the checks). Matching passages from the documents are shown instead. "
                "See 'Notes about this report' below."
            )
        st.subheader("Possible explanations")
        if mode == "ai":
            st.caption(
                "Written by the local AI model and checked against the retrieved documents. "
                "These are possibilities, not confirmed facts."
            )
            explanations = clean_section(get_section(sections, "Possible explanations"))
            st.markdown(explanations or "No technical evidence was retrieved.")
            checks = clean_section(get_section(sections, "Recommended checks"))
            if checks:
                st.subheader("What to check next")
                st.markdown(checks)
        else:
            render_document_cards(state)

    notes = get_section(sections, "Processing notes")
    if notes:
        with st.expander("Notes about this report"):
            st.markdown(notes)

    st.subheader("Save or share")
    left, right = st.columns(2)
    left.download_button(
        "Download report (Markdown)",
        data=report,
        file_name=export_filename(result["scenario_id"], "md"),
        mime="text/markdown",
        key="download_md",
    )
    right.download_button(
        "Download full results (JSON)",
        data=export_json(state),
        file_name=export_filename(result["scenario_id"], "json"),
        mime="application/json",
        key="download_json",
    )

    with st.expander("Full report"):
        st.markdown(report)
    with st.expander("Technical details"):
        render_technical_details(state, result["elapsed_s"])


def render_technical_details(state: dict, elapsed_s: float) -> None:
    scenario = state["scenario"]
    st.markdown("**Workflow steps**")
    st.code("\n".join(state["trace"]), language=None)
    st.caption(
        f"Finished in {elapsed_s:.1f} s. Search rewrites used: {state.get('retry_count', 0)}. "
        f"Built-in problems of this scenario: {', '.join(scenario.expected_issues) or 'none'}."
    )
    for error in state.get("errors", []):
        st.error(error)
    grade = state.get("evidence_grade")
    if grade is not None:
        message = describe_grade(grade, len(state.get("query_history", [])))
        (st.success if grade.sufficient else st.warning)(message)
    st.markdown("**Search queries used**")
    for number, query in enumerate(state.get("query_history", []), start=1):
        st.write(f"{number}. {query}")
    relevant_ids = {e.chunk_id for e in grade.relevant} if grade else set()
    st.markdown("**Documents retrieved**")
    evidence = state.get("evidence", [])
    if not evidence:
        st.caption("No documents were retrieved.")
    for item in evidence:
        mark = "relevant" if item.chunk_id in relevant_ids else "below the relevance threshold"
        with st.container(border=True):
            st.markdown(f"**{item.citation}**")
            st.caption(f"similarity {item.score:.2f} - {mark}")
            st.write(item.text)


# ---------------------------------------------------------------------- main
def main() -> None:
    scenarios = build_all_scenarios()
    index_count = render_sidebar()

    render_hero()
    if index_count is None:
        st.warning(
            "The knowledge index is missing, so no documents can be retrieved. "
            "Open the sidebar (top left) and click 'Rebuild knowledge index'."
        )
    scenario_id = render_step_scenario(scenarios)
    scenario = scenarios[scenario_id]

    st.subheader("2. Sensor readings")
    readings_slot = st.container()  # filled below, once we know whether a run happened

    question, use_llm, clicked = render_run_controls()
    if clicked:
        run_workflow(scenario, scenario_id, question, use_llm)

    result = st.session_state.get("result")
    if result is not None and result["scenario_id"] != scenario_id:
        result = None  # it belongs to a different scenario

    with readings_slot:
        render_readings(scenario, result["state"] if result else None)
    if result is not None:
        render_results(result)
    st.divider()
    st.caption(DISCLAIMER)


main()