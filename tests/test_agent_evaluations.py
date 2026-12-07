"""Behavioral checks for failure recovery, graders, regression gates, and queue ownership."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.evaluation.agents import (
    AgentEvaluator,
    AgentSuite,
    LLMJudge,
    regression_failures,
)
from app.evaluation.jobs import EvaluationQueue
from app.evaluation.simulation import Scenario, SimulatedEnvironment
from app.generation.backends import StaticJSONLocalModelBackend
from app.main import create_application
from app.orchestration.runtime import AgentRuntime
from scripts.promote_annotations import promote

FIXTURES = Path(__file__).parent / "fixtures" / "agents"


@pytest.fixture
def suite():
    return AgentSuite.model_validate_json((FIXTURES / "golden.json").read_text())


@pytest.fixture
def environment(tmp_path):
    scenarios = {
        key: Scenario.model_validate(value)
        for key, value in json.loads((FIXTURES / "scenarios.json").read_text()).items()
    }
    return SimulatedEnvironment(scenarios, Settings(DATA_ROOT=tmp_path))


def test_golden_trajectories_include_retries_failure_paths_and_retrieval_only(suite, environment):
    report = AgentEvaluator(environment.runtime()).run(suite, mode="simulated")
    assert report.metrics["pass_rate"] == 1
    results = {result.case_id: result for result in report.results}
    assert [s.status for s in results["retry-recovery"].trace.spans] == [
        "ok",
        "error",
        "ok",
        "ok",
    ]
    exhausted = results["retry-exhaustion"].trace
    assert exhausted.failure_mode == "TimeoutError"
    assert len([s for s in exhausted.spans if s.tool == "retrieve"]) == 2
    assert results["fabricated-citation"].trace.answer is None
    assert results["similar-ticket"].trace.answer is None
    assert results["empty-evidence"].trace.failure_mode == "empty_retrieval"


def test_context_budget_and_memory_are_request_local(suite, environment, tmp_path):
    scenario = environment.scenarios[suite.cases[0].request.query]
    scenario.evidence.append(scenario.evidence[0].model_copy(update={"chunk_id": "second"}))
    settings = Settings(DATA_ROOT=tmp_path, MAX_CONTEXT_CHUNKS=1)
    runtime = environment.runtime(settings)
    first = runtime.run(suite.cases[0].request, persist=True)
    second = runtime.run(suite.cases[6].request)
    assert len(first.context_chunk_ids) == 1
    assert second.context_chunk_ids == []
    saved = settings.resolve_eval_data_path(f"agent-runs/{first.run_id}.json")
    assert json.loads(saved.read_text())["run_id"] == first.run_id


def test_fallback_cannot_pass_as_real_generation(suite, environment, tmp_path):
    runtime = AgentRuntime(
        settings=Settings(DATA_ROOT=tmp_path, LOCAL_LLM_PROVIDER="custom"),
        retrieve=environment.retrieve,
    )
    trace = runtime.run(suite.cases[0].request)
    assert trace.failure_mode == "fallback_backend"
    assert trace.answer is None


@pytest.mark.parametrize(
    "payload",
    [
        {"correctness": 1.1, "groundedness": 1, "rationale": "bad range"},
        {"correctness": 1, "rationale": "missing groundedness"},
        {"correctness": 1, "groundedness": float("nan"), "rationale": "nonfinite"},
    ],
)
def test_judge_errors_fail_closed(suite, environment, payload):
    small = suite.model_copy(update={"cases": suite.cases[:1]})
    judge = LLMJudge(StaticJSONLocalModelBackend(payload))
    report = AgentEvaluator(environment.runtime(), judge).run(small, mode="simulated")
    assert report.metrics["pass_rate"] == 0
    assert report.metrics["judge_pass_rate"] == 0
    assert report.results[0].judge_error


def test_judge_and_regression_gate_detect_changed_answers_and_config(suite, environment):
    judge = LLMJudge(
        StaticJSONLocalModelBackend(
            {"correctness": 1, "groundedness": 1, "rationale": "Supported by evidence"}
        )
    )
    small = suite.model_copy(update={"cases": suite.cases[:1]})
    baseline = AgentEvaluator(environment.runtime(), judge).run(small, mode="simulated")
    assert regression_failures(baseline) == []
    environment.scenarios[small.cases[0].request.query].response["answer"] = "Unrelated answer"
    current = AgentEvaluator(environment.runtime(), judge).run(small, mode="simulated")
    failures = regression_failures(current, baseline)
    assert "pass_rate below minimum" in failures
    assert "Case regressed: password-reset" in failures
    assert current.failure_modes == {"grader_failure": 1}
    current.mode = "live"
    assert any("mismatch" in f for f in regression_failures(current, baseline))


def test_dataset_rejects_duplicates_and_unscored_cases(suite):
    data = suite.model_dump()
    data["cases"].append(data["cases"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        AgentSuite.model_validate(data)
    case = suite.cases[0].model_dump()
    case.update(expected_terms=[], expected_failure=None, expected_document_ids=[])
    with pytest.raises(ValueError, match="expectation"):
        AgentSuite.model_validate({**suite.model_dump(), "cases": [case]})


def test_queue_concurrent_claims_idempotency_and_stale_worker_fencing(suite, tmp_path):
    queue = EvaluationQueue(tmp_path / "jobs.sqlite")
    for number in range(8):
        queue.enqueue(suite, str(number))
    assert queue.enqueue(suite, "0") == "0"
    with pytest.raises(ValueError, match="different"):
        queue.enqueue(suite.model_copy(update={"version": "2"}), "0")
    with ThreadPoolExecutor(max_workers=8) as workers:
        claims = list(workers.map(lambda _: queue.claim(), range(8)))
    assert len({job["id"] for job in claims}) == 8
    assert queue.claim() is None
    stale = claims[0]
    with queue.connection() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time() - 1, stale["id"]))
    recovered = queue.claim()
    assert recovered["id"] == stale["id"]
    assert not queue.finish(stale["id"], stale["token"], result="{}")
    assert queue.renew(recovered["id"], recovered["token"])
    assert queue.finish(recovered["id"], recovered["token"], result='{"pass_rate": 1}')
    assert queue.get(stale["id"])["attempts"] == 2
    assert queue.get(stale["id"])["state"] == "succeeded"


def test_crashed_jobs_stop_after_three_attempts(suite, tmp_path):
    queue = EvaluationQueue(tmp_path / "jobs.sqlite")
    queue.enqueue(suite, "crash")
    for _ in range(3):
        assert queue.claim() is not None
        with queue.connection() as db:
            db.execute("UPDATE jobs SET lease_until=?", (time() - 1,))
    assert queue.claim() is None
    assert queue.get("crash")["state"] == "failed"


def test_worker_persists_a_complete_report(suite, environment, tmp_path, monkeypatch):
    from scripts import evaluation_worker

    settings = Settings(DATA_ROOT=tmp_path)
    queue = EvaluationQueue(settings.resolve_eval_data_path("jobs.sqlite"))
    queue.enqueue(suite, "worker-job")
    monkeypatch.setattr(evaluation_worker, "get_settings", lambda: settings)
    monkeypatch.setattr(evaluation_worker, "AgentRuntime", environment.runtime)
    monkeypatch.setattr("sys.argv", ["evaluation_worker", "--once"])
    assert evaluation_worker.main() == 0
    job = queue.get("worker-job")
    assert job["state"] == "succeeded"
    assert job["result"]["metrics"]["pass_rate"] == 1


def test_review_promotion_requires_approval_reviewer_and_matching_revision(suite):
    task = {
        "dataset_fingerprint": suite.fingerprint(),
        "case": {"case_id": "password-reset"},
        "annotation": {
            "reviewer": "human",
            "approved_for_golden_set": True,
            "golden_updates": {"reference_answer": "Reviewed reference"},
        },
    }
    updated = promote(suite, [task], "2")
    assert updated.cases[0].reference_answer == "Reviewed reference"
    assert updated.fingerprint() != suite.fingerprint()
    task["annotation"]["reviewer"] = ""
    with pytest.raises(ValueError, match="reviewer"):
        promote(suite, [task], "2")
    task["annotation"]["reviewer"] = "human"
    task["dataset_fingerprint"] = "stale"
    with pytest.raises(ValueError, match="revision"):
        promote(suite, [task], "2")


def test_live_api_and_offline_eval_share_runtime(suite, environment, monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    get_settings.cache_clear()
    app = create_application()
    app.state.generation_service = environment.generation
    monkeypatch.setattr(
        "app.orchestration.runtime.RetrievalService.from_collection", lambda **_: environment
    )
    client = TestClient(app)
    request = suite.cases[0].request.model_dump()
    online = client.post("/api/agent/run", json=request)
    assert online.status_code == 200
    small = suite.model_copy(update={"cases": suite.cases[:1]})
    offline = client.post("/api/evaluation/agents", json=small.model_dump())
    assert offline.status_code == 200
    trace = offline.json()["results"][0]["trace"]
    assert online.json()["answer"]["answer"] == trace["answer"]["answer"]
    assert [s["tool"] for s in online.json()["spans"]] == [s["tool"] for s in trace["spans"]]
    headers = {"Idempotency-Key": "api-job"}
    assert (
        client.post("/api/evaluation/jobs", json=small.model_dump(), headers=headers).status_code
        == 202
    )
    assert client.get("/api/evaluation/jobs/api-job").json()["state"] == "queued"
    assert client.get("/api/evaluation/jobs/missing").status_code == 404
    assert (
        client.post("/api/evaluation/jobs", json=suite.model_dump(), headers=headers).status_code
        == 409
    )
    get_settings.cache_clear()
