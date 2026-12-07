# local-agentops

Local-first agent workflows and LLM evaluation infrastructure for private documents and support tickets. Ingest data, retrieve evidence, generate answers with citations, and evaluate how reliably the workflow behaves.

## What it does

- **Grounded retrieval:** text, Markdown, PDF, CSV, and JSON ingestion; hybrid search, reranking, and citation-preserving generation.
- **Agent workflows:** tool use, deterministic planning and orchestration, bounded context management, retries, and failure handling.
- **Evaluation infrastructure:** golden datasets, automated graders, optional LLM-as-judge, trajectory-level metrics, and CI regression suites.
- **Observability:** execution traces, latency, tool attempts, and failure analysis shared across online and offline runs.
- **Backend reliability:** FastAPI services and a durable evaluation queue with idempotency keys, leases, and crash recovery.
- **Human review:** annotation exports and approved updates to versioned evaluation datasets.

## Quickstart

Requires Python 3.11+. From a terminal:

```bash
git clone https://github.com/AyushGupta-Code/local-agentops.git
cd local-agentops
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
make run
```

Open the [demo UI](http://127.0.0.1:8000/) or [API docs](http://127.0.0.1:8000/docs). Follow the [ingest → index → query examples](docs/setup-and-usage.md#running-the-project) to load your own data.

Live answer generation requires a running Ollama server and the configured model. The API, retrieval, and simulated evaluations can run without it. See [model setup and troubleshooting](docs/setup-and-usage.md#missing-or-unreachable-local-model-service).

## Run evaluations

```bash
make test
make evals
```

The simulated golden suite runs without a model server. For live evaluations, LLM-as-judge, baseline comparisons, and background workers, see the [evaluation guide](docs/agent-evaluations.md).

## Documentation

- [Setup, configuration, API examples, and troubleshooting](docs/setup-and-usage.md)
- [Architecture and pipeline](docs/architecture.md)
- [Agent evaluations, queues, observability, and annotation](docs/agent-evaluations.md)

## Scope

This is a local development platform with a deterministic planner and a single-host SQLite queue. Synthetic evaluations test workflow behavior; they do not establish live model quality or production-scale performance. Classical ML training and multi-host distributed operation remain future work.

[MIT license](LICENSE)
