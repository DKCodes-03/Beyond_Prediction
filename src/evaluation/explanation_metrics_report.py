"""Export structured explanation metrics for a fixed reference benchmark."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.explanation_benchmark import (
    _content_hash,
    load_explanation_graph,
    validate_explanation_benchmark,
)
from src.graph.graph_utils import canonical_id
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write


def build_explanation_metrics_report(
    graph: TemporalGraph,
    qa_records: Sequence[Mapping[str, Any]],
    benchmark: Mapping[str, Any],
    submissions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one structured path per labeled QA/answer pair across all references."""
    reference_summary = validate_explanation_benchmark(graph, qa_records, benchmark)
    if not isinstance(submissions, (list, tuple)):
        raise ValueError("explanation submissions must be a JSON array")
    expected = {
        (record["qa_id"], record["answer_id"]) for record in benchmark["references"]
    }
    indexed = {}
    for record in submissions:
        if not isinstance(record, Mapping):
            raise ValueError("each explanation submission must be an object")
        key = (
            canonical_id(record.get("qa_id"), "submission qa_id"),
            canonical_id(record.get("answer_id"), "submission answer_id"),
        )
        if key not in expected:
            raise ValueError(f"submission has unexpected QA/answer pair {key!r}")
        if key in indexed:
            raise ValueError(f"duplicate explanation submission for {key!r}")
        indexed[key] = record

    qa_by_id = {canonical_id(qa["qa_id"], "qa_id"): qa for qa in qa_records}
    keys = sorted(expected)
    queries = []
    explanations = []
    # Give each QA/answer pair a unique evaluator ID so multiple answers can
    # share one original question and one graph lookup pass.
    for index, key in enumerate(keys):
        qa_id, answer_id = key
        evaluator_id = str(index)
        queries.append({**qa_by_id[qa_id], "qa_id": evaluator_id})
        submission = indexed.get(key)
        explanations.append({
            "qa_id": evaluator_id,
            "answer_id": answer_id,
            "supporting_path": [] if submission is None else submission.get("supporting_path"),
        })

    metrics = evaluate_explanations(graph, queries, explanations)
    failures: Counter[str] = Counter()
    for key, row in zip(keys, metrics["per_explanation"], strict=True):
        row["qa_id"], row["answer_id"] = key
        row["submission_present"] = key in indexed
        if not row["submission_present"]:
            row["path_failure_reasons"] = ["missing_explanation"]
        failures.update(row["path_failure_reasons"])
    return {
        "schema_version": 1,
        "report": "task100_structured_explanation_metrics",
        "input_sha256": {
            "benchmark": _content_hash(benchmark),
            "graph_facts": benchmark["graph_facts_sha256"],
            "qa_records": benchmark["qa_records_sha256"],
            "submissions": _content_hash(submissions),
        },
        "reference_summary": reference_summary,
        "submitted_explanation_count": len(indexed),
        "missing_explanation_count": len(expected) - len(indexed),
        "path_failure_counts": dict(failures),
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Task 100 structured explanation metrics.")
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--submissions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = build_explanation_metrics_report(
        load_explanation_graph(args.facts),
        json.loads(args.questions.read_text(encoding="utf-8")),
        json.loads(args.benchmark.read_text(encoding="utf-8")),
        json.loads(args.submissions.read_text(encoding="utf-8")),
    )
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
