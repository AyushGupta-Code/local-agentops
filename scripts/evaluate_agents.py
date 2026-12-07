"""Run golden agent evaluations, export review tasks, and enforce CI regression gates."""

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.evaluation.agents import (
    AgentEvaluator,
    AgentReport,
    AgentSuite,
    LLMJudge,
    regression_failures,
)
from app.evaluation.simulation import Scenario, SimulatedEnvironment
from app.generation.backends import OllamaLocalModelBackend
from app.orchestration.runtime import AgentRuntime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("tests/fixtures/agents/golden.json"))
    parser.add_argument(
        "--scenarios",
        type=Path,
        help="Synthetic environment JSON; omit to evaluate live retrieval and LLM",
    )
    parser.add_argument("--output", type=Path, default=Path("data/eval/reports/agents.json"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--max-drop", type=float, default=0.0)
    parser.add_argument(
        "--judge-model", help="Optional Ollama judge model (separate rubric prompt)"
    )
    parser.add_argument(
        "--review-queue", type=Path, help="Export failed cases for human annotation"
    )
    args = parser.parse_args()
    suite = AgentSuite.model_validate_json(args.dataset.read_text(encoding="utf-8"))
    settings = get_settings()
    if args.scenarios:
        scenarios = {
            query: Scenario.model_validate(value)
            for query, value in json.loads(args.scenarios.read_text(encoding="utf-8")).items()
        }
        missing = {c.request.query for c in suite.cases} - set(scenarios)
        if missing:
            parser.error(f"Missing simulated scenarios: {sorted(missing)}")
        runtime = SimulatedEnvironment(scenarios, settings).runtime(settings)
    else:
        runtime = AgentRuntime(settings=settings)
    judge = None
    if args.judge_model:
        judge = LLMJudge(
            OllamaLocalModelBackend(
                base_url=settings.local_llm_base_url,
                model_name=args.judge_model,
                timeout_seconds=settings.local_llm_timeout_seconds,
            )
        )
    report = AgentEvaluator(runtime, judge).run(
        suite,
        mode="simulated" if args.scenarios else "live",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if args.review_queue:
        args.review_queue.parent.mkdir(parents=True, exist_ok=True)
        cases = {case.case_id: case for case in suite.cases}
        tasks = [
            {
                "dataset_fingerprint": suite.fingerprint(),
                "case": cases[r.case_id].model_dump(),
                "result": r.model_dump(mode="json"),
                "annotation": {
                    "reviewer": "",
                    "correct_answer": "",
                    "failure_category": "",
                    "notes": "",
                    "approved_for_golden_set": False,
                    "golden_updates": {},
                },
            }
            for r in report.results
            if not r.passed
        ]
        args.review_queue.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    baseline = (
        AgentReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))
        if args.baseline
        else None
    )
    failures = regression_failures(
        report, baseline, min_pass_rate=args.min_pass_rate, max_drop=args.max_drop
    )
    print(
        json.dumps(
            {
                "mode": report.mode,
                "metrics": report.metrics,
                "failure_modes": report.failure_modes,
                "gate_failures": failures,
            },
            indent=2,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
