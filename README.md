# local-agentops

Local-first platform for **LLM-powered agentic workflows and evaluation infrastructure** over private documents and support tickets. It combines hybrid retrieval and citation-grounded generation with bounded tool use, deterministic planning and orchestration, context management, trajectory analysis, automated graders, golden datasets, and regression suites. A FastAPI backend exposes the workflows and a durable evaluation job queue.

The project demonstrates backend and reliability patterns through executable code and simulated environments. Live LLM execution uses Ollama. Production deployment, large-scale distributed operation, and classical ML training are not established by this repository.

## Agent evaluation and backend engineering

- **Evaluation systems:** versioned datasets, golden cases, answer/evidence expectations, routing metrics, trajectory-level evals, and optional **LLM-as-judge** correctness and groundedness graders.
- **Regression suites in CI:** deterministic simulated tools and model responses, per-case regression checks, dataset fingerprint validation, JSON reports, and human review artifacts.
- **Agentic systems:** tool use, deterministic planning, workflow orchestration, bounded request-local memory and context management, and explicit failure handling.
- **Trajectory analysis and observability for LLM applications:** actual tool attempts, latency, retry counts, context identifiers, failure modes, and per-label evaluation slices.
- **Backend services and pipelines:** FastAPI endpoints and a SQLite evaluation queue with atomic claims, idempotency keys, expiring leases, heartbeat renewal, and stale-worker fencing.
- **Human-in-the-loop labeling and annotation:** export failed cases for review and promote explicitly approved corrections into a new golden dataset version.
- **Online/offline eval parity:** the live `/api/agent/run` endpoint and offline evaluator share the same execution runtime and trace contract.

Run the simulated agent evaluation suite without a model server:

```bash
python -m scripts.evaluate_agents \
  --scenarios tests/fixtures/agents/scenarios.json \
  --output data/eval/reports/agents.json
```

Omit `--scenarios` and supply a dataset for your indexed corpus to evaluate live retrieval and generation. Add `--judge-model <ollama-model>` to enable the LLM judge. Synthetic results validate the harness and failure handling; they do not measure live model quality.

See the [evaluation design and operating guide](docs/agent-evaluations.md) for metrics, regression gates, live evaluations, queued workers, annotation workflows, tradeoffs, and a capability map.

## Quickstart

```bash
git clone https://github.com/AyushGupta-Code/local-agentops.git
cd local-agentops
conda create -n local-agentops python=3.11
conda activate local-agentops
pip install -e .[dev]
cp .env.example .env
make run
```

Then, in a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/sources \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "document_id": "demo-doc-1",
        "source_type": "document",
        "connector_name": "manual-demo",
        "title": "Password Reset Guide",
        "content": "Reset your password from the login page. If the email is missing, check the spam folder.",
        "mime_type": "text/plain",
        "source_uri": "kb://password-reset"
      }
    ]
  }'

curl -X POST http://127.0.0.1:8000/api/index/refresh \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "default", "include_lexical": true}'

curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I reset my password?", "collection_name": "default", "top_k": 5}'
```

Open `http://127.0.0.1:8000/` for the demo UI and `http://127.0.0.1:8000/docs` for the FastAPI docs.

## Features

- Ingestion of local files and inline API-provided documents.
- Parsing of plain text, Markdown, PDF, JSON documents, and support-ticket style CSV/JSON rows.
- Deterministic chunking into retrieval-ready `DocumentChunk` records.
- Local index preparation for vector and lexical retrieval manifests.
- Hybrid retrieval over vector and lexical candidates with explicit provenance.
- Simple reranking via weighted normalized merging of vector and lexical scores.
- Prompt assembly and grounded answer generation with citation preservation.
- Validation and evaluation harnesses for citation checks, answer-structure checks, golden agent cases, trajectory grading, optional LLM-as-judge, and CI regression gates.
- Durable background evaluation jobs with lease recovery and human review exports.
- FastAPI endpoints plus a lightweight demo page for grounded query inspection.

## Architecture Overview

High-level pipeline:

```text
raw data
  -> ingestion
  -> parsing
  -> chunking
  -> indexing
  -> retrieval
  -> reranking
  -> generation
  -> validation/evaluation
  -> API/UI
```

How that maps to this repository:

1. `app.ingestion` discovers local files or accepts inline raw documents.
2. `app.parsing` normalizes source content into `ParsedDocument` objects.
3. `app.chunking` converts parsed content into `DocumentChunk` records.
4. `app.storage` persists parsed documents, chunks, and metadata under `data/`.
5. `app.indexing` writes vector and lexical manifests to `data/indexes/`.
6. `app.retrieval` performs hybrid retrieval and returns ranked evidence with citations.
7. `app.orchestration` classifies the request and selects a deterministic execution plan.
8. `app.generation` assembles prompts, calls a local backend abstraction, and preserves citations in the final answer.
9. `app.evaluation` runs validation rules and benchmark cases, then saves reports to `data/eval/`.
10. `app.api` exposes the pipeline through HTTP and serves the demo page.

Repository structure (current code, not planned structure):

```text
local-agentops/
├── .env.example
├── Makefile
├── pyproject.toml
├── README.md
├── app/
│   ├── api/
│   │   └── routes.py
│   ├── chunking/
│   │   ├── service.py
│   │   ├── strategies.py
│   │   └── utils.py
│   ├── core/
│   │   ├── config.py
│   │   └── logging.py
│   ├── evaluation/
│   │   ├── service.py
│   │   └── validation.py
│   ├── generation/
│   │   ├── backends.py
│   │   ├── prompting.py
│   │   └── service.py
│   ├── indexing/
│   │   ├── backends.py
│   │   ├── models.py
│   │   └── service.py
│   ├── ingestion/
│   │   ├── discovery.py
│   │   ├── loaders.py
│   │   ├── metadata.py
│   │   ├── models.py
│   │   └── service.py
│   ├── models/
│   │   └── schemas.py
│   ├── orchestration/
│   │   ├── router.py
│   │   └── service.py
│   ├── parsing/
│   │   ├── parsers.py
│   │   ├── pdf.py
│   │   └── service.py
│   ├── retrieval/
│   │   ├── backends.py
│   │   ├── embeddings.py
│   │   └── service.py
│   ├── storage/
│   │   └── service.py
│   └── main.py
├── data/
│   ├── eval/
│   ├── indexes/
│   ├── processed/
│   └── raw/
├── docs/
├── scripts/
│   ├── index_chunks.py
│   ├── run_benchmark.py
│   ├── run_generation_demo.py
│   └── run_retrieval.py
└── tests/
    ├── fixtures/
    ├── test_api_endpoints.py
    ├── test_evaluation_validation.py
    ├── test_generation_service.py
    ├── test_orchestration_service.py
    ├── test_retrieval_service.py
    └── ...
```

## Prerequisites

- Python `>=3.11`.
- Conda installed locally so you can create and activate a Python 3.11 environment.
- macOS, Linux, and Windows should all work for the Python parts of the project.
- PDF ingestion/parsing depends on `pypdf`.
- Retrieval dependencies include `rank-bm25`, `sentence-transformers`, and `faiss-cpu`.

Local model note:

- The current code includes a real Ollama backend adapter through `app.generation.backends.OllamaLocalModelBackend`.
- If `LOCAL_LLM_PROVIDER=ollama`, the API will attempt a live HTTP call to the configured local Ollama server.
- If the configured provider is unsupported or you intentionally choose a non-implemented provider value, the generation layer falls back to an explicit deterministic backend and reports that fallback state in API trace metadata.
- You do **not** need Ollama running just to start the API, inspect retrieval, or use the demo page, but real grounded answer generation requires a reachable Ollama server.

## Installation

Preferred install method: editable install from `pyproject.toml`.

Why this is the preferred path:

- The repository is a Python package with a `pyproject.toml` build configuration.
- `pip install -e .[dev]` installs the application and the dev tools (`pytest`, `ruff`, `mypy`) in one step.

Clone or open the repo:

```bash
git clone https://github.com/AyushGupta-Code/local-agentops.git
cd local-agentops
```

Create the Conda environment:

```bash
conda create -n local-agentops python=3.11
```

Activate it on macOS/Linux:

```bash
conda activate local-agentops
```

Activate it on Windows PowerShell:

```powershell
conda activate local-agentops
```

Install runtime and development dependencies:

```bash
pip install --upgrade pip
pip install -e .[dev]
```

You can also use the Makefile:

```bash
make install
```

## Environment Configuration

Create a local environment file from the checked-in example:

```bash
cp .env.example .env
```

Important environment variables used by the code:

| Variable | Default | What it controls |
| --- | --- | --- |
| `APP_NAME` | `Local AgentOps` | FastAPI title/metadata. |
| `APP_ENV` | `development` | Environment label used by settings and logs. |
| `APP_HOST` | `127.0.0.1` | Host used by local API startup commands. |
| `APP_PORT` | `8000` | API port. |
| `APP_LOG_LEVEL` | `INFO` | Root log level configured on startup. |
| `APP_DEBUG` | `true` | FastAPI debug mode. |
| `DATA_ROOT` | `./data` | Root directory for all local runtime artifacts. |
| `RAW_DATA_DIR` | `raw` | Raw source directory under `DATA_ROOT`. |
| `PROCESSED_DATA_DIR` | `processed` | Parsed documents and chunk output directory. |
| `INDEX_DATA_DIR` | `indexes` | Retrieval/index manifest directory. |
| `EVAL_DATA_DIR` | `eval` | Evaluation output directory. |
| `LOCAL_LLM_PROVIDER` | `ollama` | Local generation backend provider. `ollama` is supported directly. Unsupported values fall back explicitly. |
| `LOCAL_LLM_MODEL` | `llama3.1` | Local model name sent to the configured generation backend. |
| `LOCAL_LLM_BASE_URL` | `http://127.0.0.1:11434` | Base URL for the local Ollama server. |
| `LOCAL_LLM_TIMEOUT_SECONDS` | `60` | Timeout used for local model HTTP requests. |
| `LOCAL_EMBEDDING_MODEL` | `bge-small-en-v1.5` | Intended embedding model name for future live embedding integrations. |
| `DEFAULT_TOP_K` | `5` | Default retrieval depth. |
| `DEFAULT_CHUNK_SIZE` | `800` | Default chunk size used by `ChunkingService`. |
| `DEFAULT_CHUNK_OVERLAP` | `120` | Default overlap used by `ChunkingService`. |
| `MAX_CONTEXT_CHUNKS` | `12` | Max retrieval chunks intended for prompt context budgeting. |
| `CITATION_CHARACTER_LIMIT` | `280` | Max snippet/summary length used in citation-oriented formatting. |

## Data Setup

### Where to put raw data

The repository creates and uses these managed directories under `DATA_ROOT`:

- `data/raw/`: source material you want to ingest from the filesystem.
- `data/processed/parsed/`: persisted `ParsedDocument` JSON files.
- `data/processed/chunks/`: persisted `DocumentChunk` JSON files.
- `data/indexes/<collection>/`: vector, lexical, and manifest JSON files for a named collection.
- `data/eval/<dataset>/`: saved evaluation/benchmark reports.

### Supported input formats

Based on `app.ingestion.metadata.SUPPORTED_EXTENSIONS` and the ingestion loaders, the current filesystem ingestion code supports:

- `.txt`
- `.md`
- `.pdf`
- `.csv`
- `.json`

How those are interpreted:

- `txt` and `md` are loaded as document-style text.
- `pdf` is registered during ingestion and parsed later by the parsing layer.
- `csv` and some `json` payloads can expand into support-ticket style row records.
- Source type (`document` vs `support_ticket`) is inferred from filename and row keys such as `ticket_id`, `status`, `priority`, `customer_id`, and `subject`.

### Sample data already in the repo

Useful fixtures for local experimentation live under `tests/fixtures/`, including:

- `tests/fixtures/parsing/sample.txt`
- `tests/fixtures/parsing/sample.md`
- `tests/fixtures/parsing/sample.pdf`
- `tests/fixtures/parsing/sample.json`
- `tests/fixtures/parsing/tickets.csv`
- `tests/fixtures/parsing/tickets.json`
- `tests/fixtures/retrieval/`

## Running the Project

### 1. Run tests

```bash
pytest
```

Or via Make:

```bash
make test
```

### 2. Ingest data

There is no dedicated ingestion CLI script yet. The current happy path is the API.

Ingest inline documents:

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/sources \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "document_id": "demo-doc-1",
        "source_type": "document",
        "connector_name": "manual-demo",
        "title": "Password Reset Guide",
        "content": "Reset your password from the login page. If the email is missing, check the spam folder.",
        "mime_type": "text/plain",
        "source_uri": "kb://password-reset"
      }
    ]
  }'
```

Ingest from directories already on disk:

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/sources \
  -H "Content-Type: application/json" \
  -d '{
    "input_directories": ["./data/raw"],
    "recursive": true
  }'
```

### 3. Build or refresh the index

Using the API:

```bash
curl -X POST http://127.0.0.1:8000/api/index/refresh \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "default", "include_lexical": true}'
```

Using the script directly after chunks already exist:

```bash
python scripts/index_chunks.py --collection default
```

Vector-only manifest refresh:

```bash
python scripts/index_chunks.py --collection default --skip-lexical
```

### 4. Start the API

Using Make:

```bash
make run
```

Direct `uvicorn` command:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Useful URLs:

- Demo page: `http://127.0.0.1:8000/`
- OpenAPI docs: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health: `http://127.0.0.1:8000/api/health`

### 5. Query the system

Retrieve evidence only through the API:

```bash
curl -X POST http://127.0.0.1:8000/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I reset my password?",
    "collection_name": "default",
    "top_k": 5,
    "enable_hybrid": true
  }'
```

Run the full orchestrated query path:

```bash
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I reset my password?",
    "collection_name": "default",
    "top_k": 5
  }'
```

Use the retrieval script directly:

```bash
python scripts/run_retrieval.py --collection default --query "How do I reset my password?"
```

### 6. Run the evaluation harness

Run the demo benchmark script:

```bash
python scripts/run_benchmark.py
```

Run the evaluation endpoint:

```bash
curl -X POST http://127.0.0.1:8000/api/evaluation/run \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_name": "demo-benchmark",
    "save_results": true,
    "test_cases": [
      {
        "evaluation_id": "case-1",
        "query": "How do I reset my password?",
        "task_type": "document_qa",
        "retrieved_context": []
      }
    ]
  }'
```

### 7. Run the generation demo directly

```bash
python scripts/run_generation_demo.py
```

## Example Workflow

One realistic end-to-end example using the API:

1. Start the server:

```bash
make run
```

2. Ingest a document:

```bash
curl -X POST http://127.0.0.1:8000/api/ingest/sources \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "document_id": "kb-password-reset",
        "source_type": "document",
        "connector_name": "manual-demo",
        "title": "Password Reset Guide",
        "content": "Reset your password from the login page using the emailed reset link. If the email is missing, check your spam folder.",
        "mime_type": "text/plain",
        "source_uri": "kb://password-reset"
      }
    ]
  }'
```

3. Refresh the collection:

```bash
curl -X POST http://127.0.0.1:8000/api/index/refresh \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "default", "include_lexical": true}'
```

4. Ask a grounded question:

```bash
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do I reset my password?",
    "collection_name": "default",
    "top_k": 5
  }'
```

What to inspect in the response:

- `orchestration_plan`: why the query was routed the way it was.
- `retrieval_results`: the retrieved chunks, scores, provenance, and citation locators.
- `answer`: the final assembled answer.
- `answer.citations`: the structured citations preserved from retrieval.
- `trace_metadata`: whether generation ran successfully or was skipped.

## Development Notes

### Tests

All tests:

```bash
pytest
```

Individual examples:

```bash
pytest tests/test_retrieval_service.py
pytest tests/test_generation_service.py
pytest tests/test_evaluation_validation.py
pytest tests/test_api_endpoints.py
```

### Lint and type checking

Using Make:

```bash
make lint
```

Direct commands:

```bash
ruff check app tests
mypy app
```

Auto-fix Ruff issues configured in the Makefile:

```bash
make format
```

### Logging

- Logging is configured on FastAPI startup in `app.core.logging`.
- No dedicated file sink is configured in the current codebase.
- Expect logs on standard output/stderr when running the API locally.

### Debugging tips

- Run commands from the repository root so the package import path and `pytest` config match `pyproject.toml`.
- If retrieval is empty, inspect `data/processed/chunks/` and `data/indexes/<collection>/` first.
- If query answers do not include citations, inspect the generation backend being used. The default fallback backend is intentionally minimal.
- Use `POST /api/retrieve` before `POST /api/query` to separate retrieval issues from generation issues.
- The demo page at `/` is useful for visually checking evidence, citations, and trace metadata in one place.

## Troubleshooting

### `ModuleNotFoundError: app...`

Run commands from the repository root and install the package in editable mode:

```bash
pip install -e .[dev]
```

### Missing environment variables or unexpected data paths

Copy `.env.example` to `.env` and verify the directory-related values:

```bash
cp .env.example .env
```

If needed, clear cached settings by restarting the Python process or test run.

### Missing or unreachable local model service

The repository supports a real Ollama backend, but the local model service must be running and reachable. If Ollama is not running or the configured provider is unsupported:

- retrieval still works
- the API can still start
- the demo page still works
- generation either fails with a visible error or uses an explicit fallback path, depending on your configured provider

Recommended Ollama setup:

```bash
ollama serve
ollama pull llama3.1
```

And in `.env`:

```bash
LOCAL_LLM_PROVIDER=ollama
LOCAL_LLM_MODEL=llama3.1
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434
```

### `Requested collection has not been indexed yet`

You queried retrieval before creating manifests. Run ingestion first, then refresh the index:

```bash
curl -X POST http://127.0.0.1:8000/api/index/refresh \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "default", "include_lexical": true}'
```

### Empty retrieval results

Common causes:

- No chunks were persisted to `data/processed/chunks/`.
- The wrong collection name was queried.
- The query does not match the indexed content strongly enough.
- Retrieval filters excluded the available content.

Useful checks:

```bash
python scripts/run_retrieval.py --collection default --query "your query"
ls data/processed/chunks
ls data/indexes/default
```

### API starts but answers are not very useful

Check the query response `trace_metadata` first:

- If `generation_fallback_used` is `true`, you are not using a real local generation backend yet.
- If `generation_backend_kind` is `ollama` and `generation_error` is non-null, the API reached the real backend path but the local model call failed.
- If retrieval works but generation is weak, inspect the retrieved evidence first with `POST /api/retrieve`, then inspect prompt/generation quality.

## Known Gaps / TODOs

- Evaluation workers currently share a local SQLite database. Multi-host distributed systems, large-scale data processing frameworks, and production load testing remain future work.
- Classical ML model training, feature engineering, deployment, and model monitoring are not implemented.
- Live trajectories are persisted for inspection; automatic live-traffic sampling, grading, and telemetry export are not implemented.
- Ollama is the only live local generation backend currently implemented. `llama.cpp`, `vLLM`, and other providers still need concrete adapters.
- Retrieval currently uses a local manifest-based in-memory vector flow and lexical scoring; there is no persisted FAISS build/load path yet.
- Reranking is still a transparent weighted normalized merge of vector and lexical candidates, not a separate learned reranker.
- The embedding path is still deterministic and local-first rather than using a stronger model-backed embedding service.
- There is no dedicated ingestion CLI yet; ingestion is driven primarily through the API.
- Some benchmark/demo scripts intentionally use deterministic static backends so the pipeline remains testable without an external local model service.
