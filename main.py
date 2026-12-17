"""SensorFusion AI command-line entry point.

Examples:
    python main.py scenarios
    python main.py index
    python main.py diagnose camera_occlusion "Why is the camera unreliable?" --llm
    python main.py app
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from config.settings import PROJECT_ROOT, settings
from data.scenarios.library import build_all_scenarios, get_scenario, list_scenario_ids

DEFAULT_QUESTION = "What is wrong with the sensors, and why?"


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "SensorFusion AI - autonomous vehicle sensor fusion diagnostics. "
            "A research aid, not a safety system."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="show the active configuration")
    sub.add_parser("scenarios", help="list the simulated scenarios")
    sub.add_parser("index", help="(re)build the knowledge-base vector index")
    diagnose = sub.add_parser("diagnose", help="run the diagnostic workflow for one scenario")
    diagnose.add_argument("scenario", help="scenario id (see: main.py scenarios)")
    diagnose.add_argument("question", nargs="*", help="optional question about the sensors")
    diagnose.add_argument("--llm", action="store_true", help="write the report with Ollama")
    diagnose.add_argument("--output", help="also save the Markdown report to this file")
    sub.add_parser("app", help="launch the Streamlit dashboard")
    return parser


def cmd_config(_: argparse.Namespace) -> int:
    print("SensorFusion AI - configuration")
    print(f"  Ollama model     : {settings.ollama_model} @ {settings.ollama_base_url}")
    print(f"  Embedding model  : {settings.embedding_model}")
    print(f"  Chroma directory : {settings.chroma_persist_dir}")
    print(f"  Knowledge base   : {settings.knowledge_base_dir}")
    print(f"  Chunking         : size={settings.chunk_size}, overlap={settings.chunk_overlap}")
    print(f"  Retrieval        : top_k={settings.retrieval_top_k}, max_retries={settings.max_retrieval_retries}")
    print(f"  Evidence grading : min_score={settings.evidence_min_score}")
    return 0


def cmd_scenarios(_: argparse.Namespace) -> int:
    for scenario_id, scenario in build_all_scenarios().items():
        print(f"{scenario_id:20} {scenario.name}")
    return 0


def cmd_index(_: argparse.Namespace) -> int:
    from rag.indexer import build_index

    stats = build_index()
    print(f"Indexed {stats.documents} documents into {stats.chunks} chunks.")
    print(f"Collection: {stats.collection}")
    print(f"Location  : {stats.persist_dir}")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    if args.scenario not in list_scenario_ids():
        print(
            f"Unknown scenario {args.scenario!r}. Available: {', '.join(list_scenario_ids())}",
            file=sys.stderr,
        )
        return 2

    from workflows.diagnostic_graph import build_diagnostic_graph, run_diagnosis

    writer = None
    if args.llm:
        from agents.llm_reporter import OllamaReportWriter

        writer = OllamaReportWriter()
    question = " ".join(args.question) or DEFAULT_QUESTION
    graph = build_diagnostic_graph(report_writer=writer)
    state = run_diagnosis(get_scenario(args.scenario), question, graph)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(state["trace"]))
    print()
    print(state["report"])
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state["report"], encoding="utf-8")
        print(f"\nReport saved to {path}")
    return 0


def cmd_app(_: argparse.Namespace) -> int:
    script = PROJECT_ROOT / "app" / "streamlit_app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)])


COMMANDS = {
    "config": cmd_config,
    "scenarios": cmd_scenarios,
    "index": cmd_index,
    "diagnose": cmd_diagnose,
    "app": cmd_app,
}


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen command; return the exit code."""
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())