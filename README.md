# SensorFusion AI

A local sensor-fusion diagnostic system that detects inconsistencies in simulated LiDAR, camera, and radar data and generates evidence-grounded diagnostic reports.

The system combines deterministic diagnostics, Retrieval-Augmented Generation (RAG), and a locally hosted LLM to explain detected issues and suggest further checks.

**Research prototype.** Uses simulated sensor data and is not intended for safety-critical applications.

## Key Features

- Simulates seven sensor scenarios.
- Detects outliers, missing data, stale readings, and sensor disagreements.
- Retrieves technical documentation using ChromaDB and Sentence Transformers.
- Evaluates retrieved evidence and rewrites queries when needed.
- Generates diagnostic reports using a local Ollama model.
- Validates generated explanations against diagnostic results and retrieved evidence.
- Provides a Streamlit dashboard with Markdown and JSON exports.

## Architecture

1. **Sensor Simulation** — Generates LiDAR, camera, and radar measurements.
2. **Diagnostic Analysis** — Applies deterministic Python rules to identify anomalies.
3. **Knowledge Retrieval** — Retrieves relevant technical documentation through RAG.
4. **Evidence Evaluation** — Assesses retrieval relevance and sufficiency.
5. **Report Generation** — Uses LangGraph and Ollama to generate explanations.
6. **Output Validation** — Checks generated content against available evidence.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Workflow orchestration | LangGraph |
| LLM | Ollama — Qwen 2.5 3B |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers |
| Interface | Streamlit |
| Testing | pytest |

## Getting Started

### Requirements

- Python 3.11
- [Ollama](https://ollama.com/) installed and running

### Installation

```bash
git clone https://github.com/chorshanbieva2003-hash/SensorFusion-AI.git
cd SensorFusion-AI

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
ollama pull qwen2.5:3b
```

### Build the Knowledge Index

```bash
python main.py index
```

### Run the Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Command-Line Usage

```bash
# List available scenarios
python main.py scenarios

# Run diagnostics
python main.py diagnose normal_agreement

# Generate an LLM-assisted report
python main.py diagnose camera_occlusion --llm
```

## Testing

```bash
python -m pytest
```

The test suite covers sensor simulation, diagnostic logic, retrieval, evidence validation, workflow execution, and dashboard behaviour.

## Project Structure

```text
SensorFusion-AI/
├── agents/          # Evidence grading and report generation
├── app/             # Streamlit dashboard
├── config/          # Application settings
├── data/            # Sensor simulation
├── knowledge_base/  # Technical reference documents
├── rag/             # Indexing and retrieval
├── tools/           # Deterministic diagnostic tools
├── workflows/       # LangGraph workflow
├── tests/           # Automated tests
├── docs/samples/    # Example diagnostic reports
└── main.py          # CLI entry point
```

## Limitations

- Uses simulated measurements for a single tracked object.
- Diagnostic thresholds are illustrative, not calibrated against real sensors.
- The knowledge base is a demonstration dataset, not an authoritative automotive standard.
