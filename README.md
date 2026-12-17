# SensorFusion AI

**Autonomous vehicle sensor fusion diagnostic agent** - a local, offline research assistant that
cross-checks simulated LiDAR, camera, and radar observations, retrieves engineering documentation,
and writes an evidence-grounded diagnostic report.

> **This is a research and diagnostic aid working on simulated data. It is not a real-time vehicle
> controller and not a certified safety system.**

Everything runs locally: no paid API, no OpenAI key. Local LLM via Ollama, local embeddings via
Sentence Transformers, local vector store via ChromaDB.

## What it does

1. **Simulates** LiDAR, camera, and radar distance observations in seven scenarios (normal agreement,
   camera occlusion, LiDAR outlier, radar multipath, timestamp mismatch, sensor disagreement,
   radar dropout).
2. **Diagnoses** them with deterministic Python tools: median cross-check, deviation, low confidence,
   missing and stale data, timestamp spread, and severity classification. No LLM touches the numbers.
3. **Retrieves** relevant technical evidence with RAG (Markdown, TXT, and PDF are supported).
4. **Grades** the evidence, rewrites the query and retries when it is weak (bounded retries).
5. **Writes** a report with a local LLM that keeps *confirmed observations* separate from *possible
   explanations*, then **validates** what the model wrote against the data and the evidence.
6. Shows everything in a **Streamlit dashboard** and exports Markdown and JSON.

## Architecture

```mermaid
flowchart LR
    S[Simulated scenario<br/>LiDAR, camera, radar] --> D[diagnose<br/>deterministic tools]
    D --> R[retrieve<br/>ChromaDB + MiniLM]
    R --> G{grade evidence}
    G -- insufficient, retries left --> W[rewrite query]
    W --> R
    G -- sufficient or retries used up --> P[report<br/>Ollama + validation]
    P --> O[Dashboard, Markdown, JSON]
```

The workflow is a LangGraph state machine (`workflows/diagnostic_graph.py`). Four layers, each testable
on its own:

| Layer | Folders | Role |
|---|---|---|
| Deterministic | `data/`, `tools/` | Simulation, diagnostics, validation. Same input, same output. |
| Knowledge | `rag/`, `knowledge_base/` | Load, chunk, embed, index, retrieve. Every chunk keeps its source and ID. |
| Agent | `agents/`, `workflows/` | Evidence grading, query rewriting, report writing, LangGraph orchestration. |
| Presentation | `app/`, `main.py` | Streamlit dashboard and command-line interface. |

**Key rule:** Python computes the facts, RAG supplies engineering context, and the LLM only explains.
The "Confirmed observations" section of every report is built by deterministic code.

### How the AI report is kept honest

The model returns structured JSON (summary, possible causes with evidence IDs, recommended checks).
Before anything is shown, validation:

- drops causes that cite unknown evidence IDs or none at all;
- drops text containing numbers that are in neither the sensor data nor the evidence;
- drops causes that blame a sensor no detected issue involves;
- drops text about timestamps or dropouts when no such issue was detected;
- replaces a summary that is too long or stuffed with causes and checks;
- skips the model entirely when there is nothing to explain or no evidence to ground it.

If Ollama is down, times out, or fails validation, the app shows a template report with a visible
note explaining why.

## Setup (Windows, PyCharm or any terminal)

Requirements: Python 3.11, [Ollama](https://ollama.com), about 2 GB of free disk space.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:3b
Copy-Item .env.example .env
python main.py index
```

The first `index` run downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB) once.

## Usage

```powershell
python main.py app                                   # launch the dashboard
python main.py scenarios                             # list scenarios
python main.py diagnose camera_occlusion "Why is the camera unreliable?" --llm
python main.py diagnose normal_agreement             # template report, no LLM
python main.py diagnose lidar_outlier --llm --output report.md
python main.py config                                # show active settings
python -m pytest                                     # run the test suite
```

In the dashboard, pick a scenario in the sidebar and click **Run diagnosis**. Tabs: Overview, Sensor
measurements, Diagnosis, Evidence, Report (with Markdown and JSON download).

### Adding your own documents

Copy `.md`, `.txt`, or `.pdf` files into `knowledge_base/` and run `python main.py index` (or use the
dashboard's **Rebuild knowledge index** button). No code changes are needed. Text-based PDFs work;
scanned PDFs without a text layer are skipped with a warning.

## Configuration

Settings come from environment variables (loaded from `.env`). Defaults are in `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local model (for example `llama3.2:3b`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_TIMEOUT_S` | `120` | LLM request timeout |
| `LLM_MAX_TOKENS` | `700` | Maximum generated tokens |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking (characters) |
| `RETRIEVAL_TOP_K` | `4` | Chunks retrieved per query |
| `EVIDENCE_MIN_SCORE` | `0.30` | Similarity needed to count as relevant |
| `MAX_RETRIEVAL_RETRIES` | `2` | Maximum query rewrites (at most 3 retrievals) |

## Project structure

```
SensorFusion-AI/
├── agents/        diagnostic_agent.py (report blocks, template), evidence_grader.py,
│                  query_rewriter.py, llm_reporter.py (Ollama + validation)
├── app/           streamlit_app.py (dashboard), view_helpers.py
├── config/        settings.py
├── data/          models.py, simulators.py, scenarios/library.py
├── docs/samples/  example reports
├── knowledge_base/ sensor_characteristics.md, sensor_fusion.md, sensor_failure_modes.md
├── rag/           document_loader.py, chunker.py, embeddings.py, indexer.py, retriever.py
├── tests/         pytest suite
├── tools/         sensor_diagnostics.py, anomaly_detection.py, data_validation.py
├── workflows/     state.py, diagnostic_graph.py
├── main.py        command-line interface
└── requirements.txt, .env.example, pytest.ini
```

## Testing

```powershell
python -m pytest
```

Over 220 tests cover simulation, diagnostics, validation, document loading, chunking, embeddings, the
ChromaDB index, retrieval quality for every scenario, LangGraph routing and bounded retries, the report
writer (with a fake LLM), the dashboard (Streamlit `AppTest`), and end-to-end pipelines. One opt-in test
needs a live Ollama server:

```powershell
$env:RUN_OLLAMA_TESTS = "1"; python -m pytest -m live
```

## Sample output

Excerpt from `python main.py diagnose camera_occlusion "Why is the camera unreliable?" --llm`
(full examples are in `docs/samples/`; AI wording varies between runs):

```
diagnose: 3 issue(s), severity high
retrieve: 4 chunk(s), best score 0.574
grade: sufficient (4 relevant chunk(s), best score 0.574)

## Confirmed observations
- lidar: 29.99 m, confidence 0.94, status ok
- camera: 23.40 m, confidence 0.35, status degraded
- radar: 29.69 m, confidence 0.92, status ok
- [MEDIUM] degraded_status: camera reported DEGRADED status.
- [LOW] low_confidence: Confidence below 0.6: camera 0.35.
- [HIGH] distance_outlier: camera reports 23.40 m, -6.29 m from the median (29.69 m).

## Recommended checks
- Verify camera lens for contamination, glare, or low-light conditions
- Confirm the camera's distance estimate against LiDAR and radar

## Processing notes
- The AI summary was replaced by a deterministic summary (too long, 569 characters).
- 4 AI-generated item(s) were removed because they cited unknown evidence, ...
```

## Known limitations

- **Simulated data only.** One tracked object, distance measurements only. The noise models and the
  thresholds (3.0 m outlier, 0.6 confidence, 0.1 s sync, 0.5 s stale) are illustrative and have not been
  validated against real sensors.
- **The knowledge base is illustrative.** The three documents are short general-knowledge summaries
  written for this demo, not authoritative standards. Numeric values in them are examples.
- **A 3B model has limits.** It can give generic or weak explanations. Validation catches bad citations,
  invented numbers, blame on uninvolved sensors, and a few contradicted topics, but it cannot judge
  whether a sentence is true. Recommended checks are not cited individually. Every AI section is labelled
  as AI-generated and as candidate causes, not facts. A larger model (change `OLLAMA_MODEL`) helps.
- **Retrieval uses one merged query** for all detected issues, so the most specific chunk can rank below
  more general ones. All scenarios still retrieve their failure-mode chunk, which the tests check.
  Per-issue retrieval would be a natural improvement.
- **Evidence grading is rule-based:** a similarity threshold plus keyword coverage, not a semantic
  judgement.
- **Not a real-time or certified system.** It is a research and demonstration tool.