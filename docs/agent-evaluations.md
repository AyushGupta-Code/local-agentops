# Agent evaluation and reliability design

The bounded agent runtime executes the existing deterministic planner, retrieval
tool, and citation-grounded LLM generation. `POST /api/agent/run` and the offline
evaluator call the same runtime. The original `/api/query` endpoint remains
available; use `/api/agent/run` for the new trajectory contract.

## Evaluation infrastructure

`tests/fixtures/agents/golden.json` is a versioned golden dataset with ten cases.
It covers all six task routes plus empty retrieval, retry recovery, retry
exhaustion, and fabricated citations. Cases specify expected tool sequences,
routing, answer terms, evidence document IDs, expected failures, labels, and
latency budgets. Duplicate IDs and cases without outcome expectations are rejected.

```bash
# Deterministic simulated environment; no model server required.
python -m scripts.evaluate_agents \
  --scenarios tests/fixtures/agents/scenarios.json \
  --output data/eval/reports/candidate.json \
  --review-queue data/eval/reports/review.jsonl

# Compare a later run against a previously accepted report of the same dataset.
python -m scripts.evaluate_agents \
  --scenarios tests/fixtures/agents/scenarios.json \
  --baseline data/eval/reports/candidate.json \
  --output data/eval/reports/next.json
```

The regression suite exits nonzero on a failed case by default. Baseline
comparison additionally rejects metric drops, individual case regressions, and
changes in dataset fingerprint, execution mode, or judge configuration. CI runs
the suite on pull requests and saves JSON reports and human review tasks. A
passing expected-failure case means the failure was handled as specified; it
does not count as a successful answer to a user.

Metrics include pass rate, trajectory accuracy, routing accuracy, p95 latency,
retry count, per-label slices, and failure-mode counts. Answer-term checks are
simple lexical checks; citation integrity verifies identity, not semantic truth.
Synthetic latency measures harness execution and must not be presented as live
LLM latency. Reports retain backend kind, tool attempts, and per-case outcomes.

## Live evaluations and LLM-as-judge

Prepare a golden dataset whose collection names and document IDs correspond to
your indexed corpus. Omit `--scenarios` to exercise live retrieval and the
configured local LLM. The supplied synthetic dataset will not create or ingest
a live collection automatically.

```bash
python -m scripts.evaluate_agents --dataset path/to/live-golden.json \
  --judge-model llama3.1 --output data/eval/reports/live.json
```

The optional automated grader uses a separate rubric prompt for correctness and
groundedness. It records rubric version, model name, scores, and rationale.
Malformed, missing, nonfinite, or out-of-range scores fail closed. Scores below
0.8 fail the judge check. Judge failures are included in the denominator. The
judge sees cited snippets, so it cannot establish full-corpus support. Calibrate
the judge against human annotations before relying on its scores. Pin the model
artifact externally when comparing runs; a model name alone does not guarantee
identical model weights.

## Trajectory analysis, context management, and observability

```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I reset my password?","collection_name":"default"}'
```

Each live run saves a JSON trajectory under `data/eval/agent-runs/`. Inspect
successful and failed tool attempts, retry count, elapsed time, selected context
IDs, backend kind, answer, and failure category. Use these observations to add
golden cases and improve prompts, tools, routing rules, and architectures.
Online/offline eval parity here means shared execution code and trace schemas;
the system does not automatically sample or grade production traffic.

The runtime maintains request-local working memory, capped by
`MAX_CONTEXT_CHUNKS`. Retrieval retries only `TimeoutError` and `ConnectionError`,
with two immediate attempts by default and a hard maximum of three. Generation
is not retried. The existing Ollama adapter supplies its configured HTTP timeout.
There is no global execution deadline or token-level context budget. Unknown
citations, empty retrieval, and deterministic fallback generation surface as
explicit failures. Routing and tool selection are constrained by a deterministic
plan; the LLM generates grounded output rather than selecting arbitrary tools.

## Pipelines, queues, services, and failure handling

```bash
curl -X POST http://127.0.0.1:8000/api/evaluation/jobs \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: nightly-live-v1' \
  --data-binary @path/to/live-golden.json
python -m scripts.evaluation_worker --once
curl http://127.0.0.1:8000/api/evaluation/jobs/nightly-live-v1
```

Without `--once`, the worker polls until interrupted. Multiple processes can
claim separate jobs from a shared local SQLite database. Atomic transactions
prevent duplicate simultaneous claims; idempotency keys reject conflicting
payloads. Workers renew 60-second leases every 15 seconds. A replacement worker
can reclaim an expired lease, while ownership tokens prevent stale workers from
overwriting results. Jobs stop after three claims. Unexpected evaluation errors
mark a job failed; process crashes recover through lease expiry. A `succeeded`
job means its report was produced, even if the report contains failed cases.

Execution is **at least once**: a reclaimed worker may repeat an LLM request.
The runtime exposes read-only retrieval and generation tools. Do not reuse this
queue for financial side effects without independent idempotency guarantees.
SQLite provides a single-host persistence and concurrency design, not a
multi-host distributed broker. Large-scale operation would require a broker,
shared artifact store, resource limits, backpressure, and load testing. Queued
jobs currently use deterministic graders; the optional LLM judge is CLI-only.

## Human-in-the-loop labeling and annotation

`--review-queue` exports failed cases, traces, dataset fingerprints, and empty
annotation fields as JSONL. A reviewer supplies a name, corrected answer,
failure category, notes, and explicit `golden_updates`, for example:

```json
{
  "reviewer": "reviewer-name",
  "correct_answer": "Use the reset link and check spam.",
  "failure_category": "answer_quality",
  "notes": "Reviewed against the source guide",
  "approved_for_golden_set": true,
  "golden_updates": {
    "reference_answer": "Use the reset link and check spam.",
    "expected_terms": ["reset link", "spam"]
  }
}
```

Replace the task's `annotation` object with that object, retain its case and
fingerprint, and promote reviewed changes into a new dataset version:

```bash
python -m scripts.promote_annotations \
  --dataset tests/fixtures/agents/golden.json \
  --annotations data/eval/reports/review.jsonl \
  --version 2 --output data/eval/reports/golden-v2.json
```

Promotion rejects unnamed reviewers, stale dataset revisions, duplicate cases,
unapproved changes, and changes outside the expectation fields. Approval is
reviewer-provided metadata, not an authentication mechanism. Review the new
dataset in code review before accepting it as a baseline.

## Capability map and remaining work

| Area | Implemented evidence |
| --- | --- |
| LLM and agentic workflows | Grounded generation, tool use, deterministic planning and workflow orchestration |
| Evaluation infrastructure | Golden datasets, automated graders, optional LLM-as-judge, regression suites, CI reports |
| Trajectory-level evals | Actual tool attempts, sequence checks, routing metrics, simulated environments |
| Memory and context management | Bounded request-local evidence memory with recorded context identifiers |
| Backend reliability | FastAPI services, durable evaluation queue, expiring leases, retries, stale-worker fencing |
| Observability and failure analysis | Persisted trajectories, failure taxonomy, latency metrics, label slices |
| Human-in-the-loop annotation | Review-task export, explicit approval, validated dataset promotion |
| Engineering quality | Behavioral tests, reproducible fixtures, design documentation, PR-based CI |

This repository does not demonstrate trained and deployed classical ML models,
feature engineering, model validation/monitoring, multi-host distributed systems,
large-scale data processing frameworks, or operated production deployments.
Those require additional implementation and operating evidence. This open-source
project provides inspectable code; it does not imply upstream contributions or
published research.
