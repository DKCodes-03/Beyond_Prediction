"""Run a paired graph-path control for temporal evidence ablation."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.explanation_benchmark import (
    _content_hash,
    load_explanation_graph,
    validate_explanation_benchmark,
)
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.explanation_targets import _render_path


def _witness(
    prediction: Mapping[str, Any], answer_id: str
) -> list[str]:
    return next(
        (path["fact_ids"] for path in prediction["witness_paths"] if path["answer_id"] == answer_id),
        [],
    )


def _intervention(
    facts: Sequence[Mapping[str, str]],
    qa: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    answer_id: str,
    removed_fact_id: str,
) -> dict[str, Any]:
    graph = build_temporal_graph(
        fact for fact in facts if fact["fact_id"] != removed_fact_id
    )
    prediction = graph_path_sanity_baseline(graph, qa)
    before = _witness(baseline, answer_id)
    after = _witness(prediction, answer_id)
    path = [graph.get_fact(fact_id) for fact_id in after]
    return {
        "removed_fact_id": removed_fact_id,
        "answer": {
            "predicted_answer_ids": prediction["predicted_answer_ids"],
            "status": prediction["status"],
            "answer_set_changed": (
                prediction["predicted_answer_ids"] != baseline["predicted_answer_ids"]
            ),
            "target_answer_retained": answer_id in prediction["predicted_answer_ids"],
        },
        "explanation": {
            "status": "unchanged" if before == after else "rerouted" if after else "lost",
            "fact_ids": after,
            "text": _render_path(path) if after else None,
        },
    }


def _summarize(cases: Sequence[Mapping[str, Any]], condition: str) -> dict[str, Any]:
    interventions = [case[condition] for case in cases if case[condition] is not None]
    evaluated = len(interventions)
    answer_changes = sum(row["answer"]["answer_set_changed"] for row in interventions)
    target_losses = sum(not row["answer"]["target_answer_retained"] for row in interventions)
    explanation_counts = Counter(row["explanation"]["status"] for row in interventions)
    return {
        "evaluated": evaluated,
        "skipped": len(cases) - evaluated,
        "answer_set_changes": answer_changes,
        "answer_set_change_rate": answer_changes / evaluated if evaluated else None,
        "target_answer_losses": target_losses,
        "explanation_outcomes": {
            status: explanation_counts[status] for status in ("unchanged", "rerouted", "lost")
        },
    }


def build_evidence_ablation_report(
    graph: TemporalGraph,
    qa_records: Sequence[Mapping[str, Any]],
    benchmark: Mapping[str, Any],
) -> dict[str, Any]:
    """Remove one reference fact and one size-matched non-witness control per pair."""
    reference_summary = validate_explanation_benchmark(graph, qa_records, benchmark)
    facts = graph.facts
    qa_by_id = {canonical_id(qa["qa_id"], "qa_id"): qa for qa in qa_records}
    baseline_by_id = {
        qa_id: graph_path_sanity_baseline(graph, qa) for qa_id, qa in qa_by_id.items()
    }
    cases = []
    for record in sorted(benchmark["references"], key=lambda row: (row["qa_id"], row["answer_id"])):
        qa_id, answer_id = record["qa_id"], record["answer_id"]
        qa, baseline = qa_by_id[qa_id], baseline_by_id[qa_id]
        witness_ids = _witness(baseline, answer_id)
        reference_ids = [fact["fact_id"] for fact in record["supporting_path"]]
        if witness_ids != reference_ids:
            raise ValueError(f"{qa_id!r}/{answer_id!r} does not use the unablated oracle witness")
        used_ids = {
            fact_id for path in baseline["witness_paths"] for fact_id in path["fact_ids"]
        }
        control_id = next(
            (fact["fact_id"] for fact in facts if fact["fact_id"] not in used_ids), None
        )
        cases.append({
            "qa_id": qa_id,
            "answer_id": answer_id,
            "baseline": {
                "predicted_answer_ids": baseline["predicted_answer_ids"],
                "explanation_fact_ids": witness_ids,
                "explanation_text": record["target_text"],
            },
            "remove_first_supporting_fact": _intervention(
                facts, qa, baseline, answer_id=answer_id, removed_fact_id=witness_ids[0],
            ),
            "remove_non_witness_control": _intervention(
                facts, qa, baseline, answer_id=answer_id, removed_fact_id=control_id,
            ) if control_id is not None else None,
        })
    return {
        "schema_version": 1,
        "report": "task101_evidence_ablation",
        "predictor": "deterministic_graph_path",
        "input_sha256": {
            "benchmark": _content_hash(benchmark),
            "graph_facts": benchmark["graph_facts_sha256"],
            "qa_records": benchmark["qa_records_sha256"],
        },
        "reference_summary": reference_summary,
        "conditions": {
            name: _summarize(cases, name)
            for name in ("remove_first_supporting_fact", "remove_non_witness_control")
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Task 101 evidence-ablation control.")
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_evidence_ablation_report(
        load_explanation_graph(args.facts),
        json.loads(args.questions.read_text(encoding="utf-8")),
        json.loads(args.benchmark.read_text(encoding="utf-8")),
    )
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
