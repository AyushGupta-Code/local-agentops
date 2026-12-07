# Architecture

[Project overview](../README.md) · [Setup and usage](setup-and-usage.md)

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

## Agent execution and evaluations

The bounded runtime in `app/orchestration/runtime.py` executes a deterministic plan, retrieves evidence into request-local memory, and calls grounded generation when the route requires it. It records each tool attempt, applies context limits, and reports failures explicitly.

The live `POST /api/agent/run` endpoint and offline evaluator use this same runtime. `app/evaluation/agents.py` grades golden cases; `app/evaluation/jobs.py` provides a durable SQLite job queue; and `app/evaluation/simulation.py` supplies synthetic environments for CI.

See the [evaluation design guide](agent-evaluations.md) for execution guarantees, metrics, queue leases, annotation workflows, and current limitations.
