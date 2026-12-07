"""Promote explicitly approved human annotations into a versioned golden dataset."""

import argparse
import json
from pathlib import Path

from app.evaluation.agents import AgentSuite, GoldenCase


def promote(suite: AgentSuite, tasks: list[dict], version: str) -> AgentSuite:
    cases = {case.case_id: case for case in suite.cases}
    seen = set()
    for task in tasks:
        annotation = task["annotation"]
        if not annotation.get("approved_for_golden_set"):
            continue
        if task["dataset_fingerprint"] != suite.fingerprint():
            raise ValueError("Annotation belongs to a different dataset revision")
        if not annotation.get("reviewer", "").strip():
            raise ValueError("Approved annotations require a named reviewer")
        case_id = task["case"]["case_id"]
        if case_id not in cases or case_id in seen:
            raise ValueError("Unknown or duplicate annotated case")
        seen.add(case_id)
        updates = annotation["golden_updates"]
        allowed = {
            "expected_terms",
            "reference_answer",
            "expected_document_ids",
            "expected_task",
            "expected_tools",
            "expected_failure",
            "labels",
        }
        if not updates or set(updates) - allowed:
            raise ValueError("Only explicit golden expectation updates may be promoted")
        cases[case_id] = GoldenCase.model_validate({**cases[case_id].model_dump(), **updates})
    if not seen or version == suite.version:
        raise ValueError("Promotion requires approved changes and a new dataset version")
    return AgentSuite(dataset_name=suite.dataset_name, version=version, cases=list(cases.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    suite = AgentSuite.model_validate_json(args.dataset.read_text(encoding="utf-8"))
    tasks = [
        json.loads(line)
        for line in args.annotations.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    updated = promote(suite, tasks, args.version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
