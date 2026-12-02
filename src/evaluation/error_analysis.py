"""Representative success/failure and error-taxonomy analysis for held-out QA."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id
from src.retrieval.temporal_filter import filter_facts_by_temporal_constraint


_CATEGORIES = (
    "correct",
    "retrieval_failure",
    "reasoning_failure",
    "answer_generation_failure",
)


def candidate_density(candidate_count: int) -> str:
    """Classify candidate density using the same sparse/dense convention as the benchmark."""
    if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 0:
        raise ValueError("candidate_count must be a non-negative integer")
    return "sparse_candidates" if candidate_count <= 2 else "dense_candidates"


def classify_error(
    qa_record: Mapping[str, Any],
    prediction: Mapping[str, Any],
    *,
    supporting_path_complete: bool | None = None,
) -> dict[str, Any]:
    """Classify one outcome without assuming an unavailable reasoning trace."""
    accepted = {
        canonical_id(value, "accepted_answer_id")
        for value in qa_record["accepted_answer_ids"]
    }
    predicted = {
        canonical_id(value, "predicted_answer_id")
        for value in prediction.get("predicted_answer_ids", [])
    }
    candidate_values = prediction.get("candidate_answer_ids")
    if candidate_values is None:
        candidate_values = [
            row["answer_id"] for row in prediction.get("answer_scores", [])
        ] if isinstance(prediction.get("answer_scores"), (list, tuple)) else []
    candidates = {
        canonical_id(value, "candidate_answer_id")
        for value in candidate_values
    }

    candidate_miss = bool(accepted.isdisjoint(candidates))
    evidence_complete = (
        bool(supporting_path_complete)
        if supporting_path_complete is not None
        else True
    )
    status = prediction.get("status")
    correct = predicted == accepted

    if correct:
        category = "correct"
    elif status == "model_error":
        category = "answer_generation_failure"
    elif candidate_miss or not evidence_complete:
        category = "retrieval_failure"
    else:
        category = "reasoning_failure"

    return {
        "category": category,
        "prediction_correct": correct,
        "candidate_miss": candidate_miss,
        "evidence_complete": evidence_complete,
        "candidate_count": len(candidates),
        "candidate_density": candidate_density(len(candidates)),
    }


def enumerate_alternative_valid_paths(
    facts: Sequence[Mapping[str, Any]],
    qa_record: Mapping[str, Any],
) -> list[list[str]]:
    """Enumerate every temporally valid, relation-constrained fact path."""
    graph = build_temporal_graph(facts)
    relation_sequence = qa_record["relation_sequence"]
    temporal_constraint = qa_record["temporal_constraint"]
    paths: set[tuple[str, ...]] = set()

    def walk(entity_id: str, hop: int, path: tuple[str, ...]) -> None:
        if hop == len(relation_sequence):
            if path:
                paths.add(path)
            return
        outgoing = graph.outgoing_facts(entity_id, relation_sequence[hop])
        outgoing = filter_facts_by_temporal_constraint(
            outgoing, temporal_constraint
        )
        for fact in outgoing:
            walk(
                fact["object_id"],
                hop + 1,
                (*path, fact["fact_id"]),
            )

    for seed_id in qa_record["seed_entity_ids"]:
        walk(canonical_id(seed_id, "seed_entity_id"), 0, ())
    return [list(path) for path in sorted(paths)]


def build_error_analysis_report(
    freeze_manifest: Mapping[str, Any],
    qa_records: Sequence[Mapping[str, Any]],
    facts: Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build dimension slices, taxonomy counts, and representative examples."""
    if not isinstance(freeze_manifest, Mapping) or freeze_manifest.get("status") != "frozen":
        raise ValueError("freeze_manifest must describe a frozen benchmark")
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty test sequence")
    if not isinstance(facts, (list, tuple)) or not facts:
        raise ValueError("facts must be a non-empty sequence")
    if not isinstance(run_predictions, Mapping) or not run_predictions:
        raise ValueError("run_predictions must be a non-empty mapping")

    qa_by_id = {
        canonical_id(record["qa_id"], "qa_id"): record
        for record in qa_records
    }
    if len(qa_by_id) != len(qa_records):
        raise ValueError("qa_records contain duplicate qa_id values")

    cutoffs = freeze_manifest["difficulty_slices"]["temporal_cutoff"]
    early = cutoffs["early_max_inclusive"]
    middle = cutoffs["middle_max_inclusive"]
    graph = build_temporal_graph(facts)
    graph_facts = tuple(graph.facts)

    valid_paths_by_id: dict[str, list[list[str]]] = {}
    for qa_id, record in qa_by_id.items():
        valid_paths_by_id[qa_id] = enumerate_alternative_valid_paths(
            graph_facts, record
        )

    total_category = Counter({category: 0 for category in _CATEGORIES})
    run_analyses: list[dict[str, Any]] = []
    dimension_counts: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    representative_successes: list[dict[str, Any]] = []
    representative_failures: list[dict[str, Any]] = []

    for run_id, predictions in run_predictions.items():
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        if not isinstance(predictions, (list, tuple)):
            raise ValueError(f"predictions for run {run_id!r} must be a sequence")
        predictions_by_id: dict[str, Mapping[str, Any]] = {}
        for prediction in predictions:
            if not isinstance(prediction, Mapping):
                raise ValueError(f"prediction for run {run_id!r} must be a mapping")
            qa_id = canonical_id(prediction["qa_id"], "qa_id")
            if qa_id in predictions_by_id:
                raise ValueError(f"duplicate prediction qa_id {qa_id!r}")
            predictions_by_id[qa_id] = prediction
        if set(predictions_by_id) != set(qa_by_id):
            raise ValueError("QA and prediction IDs must match exactly")

        examples: list[dict[str, Any]] = []
        category_counts = Counter({category: 0 for category in _CATEGORIES})
        for qa_id in sorted(qa_by_id):
            record = qa_by_id[qa_id]
            prediction = predictions_by_id[qa_id]
            retrieved = prediction.get("retrieved_fact_ids", [])
            if not isinstance(retrieved, (list, tuple)):
                raise ValueError(f"prediction for QA {qa_id!r} has invalid retrieved_fact_ids")
            retrieved_ids = {
                canonical_id(value, "retrieved_fact_id") for value in retrieved
            }
            supporting_path = tuple(
                canonical_id(value, "supporting_path_fact_id")
                for value in record["supporting_path_fact_ids"]
            )
            complete = all(fact_id in retrieved_ids for fact_id in supporting_path)
            partial_count = sum(fact_id in retrieved_ids for fact_id in supporting_path)
            evidence_availability = (
                "complete" if complete
                else "partial" if partial_count
                else "none"
            )

            classification = classify_error(
                record,
                prediction,
                supporting_path_complete=complete,
            )
            category = classification["category"]
            category_counts[category] += 1
            total_category[category] += 1

            relation_sequence = record["relation_sequence"]
            hop_count = len(relation_sequence)
            hop_slice = "one_hop" if hop_count == 1 else "two_hop" if hop_count == 2 else "three_or_more_hops"
            cutoff = record["temporal_constraint"]["cutoff_date"]
            cutoff_slice = "early_cutoff" if cutoff <= early else "middle_cutoff" if cutoff <= middle else "late_cutoff"

            valid_paths = valid_paths_by_id[qa_id]
            declared_ids = set(supporting_path)
            alternative_paths = sum(
                tuple(path) != tuple(supporting_path)
                for path in valid_paths
                if tuple(path) != tuple(declared_ids)
            )
            # Count each distinct valid path that differs from the declared witness.
            alternative_paths = sum(
                tuple(path) != tuple(supporting_path) for path in valid_paths
            )
            alternative_coverage = (
                "no_valid_path" if not valid_paths
                else "one_valid_path" if len(valid_paths) == 1
                else "multiple_valid_paths"
            )
            candidate_miss_slice = "candidate_miss" if classification["candidate_miss"] else "candidate_hit"

            example = {
                "qa_id": qa_id,
                "question": record["question"],
                "hop_count": hop_count,
                "candidate_density": classification["candidate_density"],
                "candidate_count": classification["candidate_count"],
                "candidate_miss": classification["candidate_miss"],
                "temporal_cutoff": cutoff,
                "temporal_slice": cutoff_slice,
                "retrieval_limitation": _run_condition(run_id),
                "evidence_availability": evidence_availability,
                "supporting_path_coverage": (
                    partial_count / len(supporting_path) if supporting_path else 0.0
                ),
                "alternative_valid_path_count": len(valid_paths),
                "alternative_valid_paths_excluding_declared": alternative_paths,
                "alternative_valid_path_coverage": alternative_coverage,
                "status": prediction.get("status"),
                "category": category,
                "accepted_answer_ids": sorted(
                    canonical_id(value, "accepted_answer_id")
                    for value in record["accepted_answer_ids"]
                ),
                "predicted_answer_ids": sorted(
                    canonical_id(value, "predicted_answer_id")
                    for value in prediction.get("predicted_answer_ids", [])
                ),
                "candidate_answer_ids": sorted(
                    canonical_id(value, "candidate_answer_id")
                    for value in prediction.get("candidate_answer_ids", [])
                ),
            }
            examples.append(example)

            dimensions = {
                "hop_count": hop_slice,
                "candidate_density": classification["candidate_density"],
                "temporal_cutoff": cutoff_slice,
                "retrieval_limitation": _run_condition(run_id),
                "candidate_miss": candidate_miss_slice,
                "evidence_availability": evidence_availability,
                "alternative_valid_paths": alternative_coverage,
            }
            for dimension, slice_id in dimensions.items():
                dimension_counts[dimension][slice_id].append(example)

        run_analyses.append({
            "run_id": run_id,
            "configuration": _run_variant(run_id),
            "seed": _run_seed(run_id),
            "retrieval_condition": _run_condition(run_id),
            "category_counts": dict(category_counts),
            "failure_count": sum(
                category_counts[name]
                for name in _CATEGORIES
                if name != "correct"
            ),
            "examples": examples,
        })

        for example in examples:
            if example["category"] == "correct" and len(representative_successes) < 10:
                representative_successes.append({
                    **example,
                    "run_id": run_id,
                })
            if example["category"] != "correct" and len(representative_failures) < 20:
                representative_failures.append({
                    **example,
                    "run_id": run_id,
                })

    dimension_breakdown = {
        dimension: {
            slice_id: _summarize_examples(examples)
            for slice_id, examples in sorted(slices.items())
        }
        for dimension, slices in dimension_counts.items()
    }
    example_count = len(qa_records) * len(run_predictions)

    return {
        "schema_version": 1,
        "status": "complete",
        "benchmark": freeze_manifest["benchmark"]["name"],
        "freeze_manifest_status": freeze_manifest["status"],
        "qa_count": len(qa_records),
        "run_count": len(run_predictions),
        "example_count": example_count,
        "category_summary": {
            "counts": dict(total_category),
            "rates": {
                category: total_category[category] / example_count
                for category in _CATEGORIES
            },
        },
        "dimension_breakdown": dimension_breakdown,
        "representative_examples": {
            "successes": representative_successes,
            "failures": representative_failures,
        },
        "run_analyses": run_analyses,
    }


def _summarize_examples(examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(example["category"] for example in examples)
    count = len(examples)
    return {
        "example_count": count,
        "correct_count": counts["correct"],
        "failure_count": count - counts["correct"],
        "category_counts": dict(counts),
        "candidate_miss_rate": (
            sum(bool(example["candidate_miss"]) for example in examples) / count
            if count else 0.0
        ),
        "evidence_complete_rate": (
            sum(example["evidence_availability"] == "complete" for example in examples)
            / count
            if count else 0.0
        ),
    }


def _run_condition(run_id: str) -> str:
    prefix = run_id.split("__", 1)[0]
    return prefix if prefix else "unknown"


def _run_variant(run_id: str) -> str:
    lowered = run_id.lower()
    if "baseline" in lowered or "non_selr" in lowered:
        return "baseline"
    return "selr"


def _run_seed(run_id: str) -> int | None:
    match = re.search(r"(?:^|[^0-9])seed[_-]?([0-9]+)(?:[^0-9]|$)", run_id.lower())
    return int(match.group(1)) if match else None


def run_error_analysis(
    freeze_manifest: str | Path | Mapping[str, Any],
    qa_records: str | Path | Sequence[Mapping[str, Any]],
    facts: str | Path | Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Write an immutable Task 70 error-analysis artifact."""
    freeze = (
        freeze_manifest
        if isinstance(freeze_manifest, Mapping)
        else json.loads(Path(freeze_manifest).read_text(encoding="utf-8"))
    )
    qa = (
        qa_records
        if isinstance(qa_records, (list, tuple))
        else json.loads(Path(qa_records).read_text(encoding="utf-8"))
    )
    fact_values = (
        facts
        if isinstance(facts, (list, tuple))
        else json.loads(Path(facts).read_text(encoding="utf-8"))
    )
    report = build_error_analysis_report(freeze, qa, fact_values, run_predictions)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "error_analysis.json"
    if report_path.exists():
        raise FileExistsError(f"error analysis already exists: {report_path}")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


analyze_errors = build_error_analysis_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze held-out success/failure patterns for frozen Task 68 predictions."
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path("outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
    )
    parser.add_argument(
        "--test-split",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits/test.json"),
    )
    parser.add_argument(
        "--facts",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits/facts.json"),
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("outputs/experiments/task68_held_out_evaluation/predictions"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task70_error_analysis"),
    )
    args = parser.parse_args()

    freeze = json.loads(args.freeze_manifest.read_text(encoding="utf-8"))
    qa = json.loads(args.test_split.read_text(encoding="utf-8"))
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    predictions: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(args.predictions_dir.glob("*.json")):
        predictions[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    report = run_error_analysis(
        freeze,
        qa,
        facts,
        predictions,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "category_summary": report["category_summary"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
