# Setup and usage

[Project overview](../README.md) · [Architecture](architecture.md) · [Agent evaluation guide](agent-evaluations.md)

## Prerequisites

- Python `>=3.11`.
- Conda if you use the installation steps below; the README also shows a standard Python virtual environment.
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
- `pip install -e ".[dev]"` installs the application and the dev tools (`pytest`, `ruff`, `mypy`) in one step.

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
pip install -e ".[dev]"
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
pip install -e ".[dev]"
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
