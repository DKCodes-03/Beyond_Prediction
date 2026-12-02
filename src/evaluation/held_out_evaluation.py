"""Held-out evaluation and paired-seed reporting for the frozen benchmark."""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.graph.graph_utils import canonical_id


_SLICE_IDS = (
    "one_hop",
    "two_hop",
    "three_or_more_hops",
    "sparse_candidates",
    "dense_candidates",
    "early_cutoff",
    "middle_cutoff",
    "late_cutoff",
)


def paired_seed_bootstrap_ci(
    baseline_values: Sequence[float],
    comparison_values: Sequence[float],
    *,
    resamples: int = 10000,
    seed: int = 67,
    level: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap paired seed differences in matched array positions."""
    if (
        not isinstance(baseline_values, (list, tuple))
        or not isinstance(comparison_values, (list, tuple))
        or len(baseline_values) != len(comparison_values)
        or len(baseline_values) < 1
    ):
        raise ValueError("baseline and comparison values must have equal paired-seed length >= 2")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ValueError("level must be between zero and one")

    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (*baseline_values, *comparison_values)):
        raise ValueError("paired-seed values must be numeric")
    baseline = [float(value) for value in baseline_values]
    comparison = [float(value) for value in comparison_values]
    differences = [other - first for first, other in zip(baseline, comparison, strict=True)]
    rng = random.Random(seed)
    bootstraps = []
    count = len(differences)
    for _ in range(resamples):
        bootstraps.append(
            statistics.mean(differences[rng.randrange(count)] for _ in range(count))
        )
    bootstraps.sort()
    alpha = (1.0 - float(level)) / 2.0
    low_index = max(0, int(alpha * resamples) - 1)
    high_index = min(resamples - 1, int((1.0 - alpha) * resamples))
    return {
        "method": "paired-seed percentile bootstrap",
        "level": float(level),
        "resamples": resamples,
        "seed": seed,
        "mean_difference": statistics.mean(differences),
        "sample_std_difference": statistics.stdev(differences) if len(differences) > 1 else 0.0,
        "lower": bootstraps[low_index],
        "upper": bootstraps[high_index],
        "per_seed_difference": differences,
    }


def _slice_membership(record: Mapping[str, Any], cutoff_bounds: Mapping[str, str]) -> set[str]:
    slices: set[str] = set()
    relation_sequence = record.get("relation_sequence")
    if isinstance(relation_sequence, (list, tuple)):
        hop_count = len(relation_sequence)
        if hop_count == 1:
            slices.add("one_hop")
        elif hop_count == 2:
            slices.add("two_hop")
        elif hop_count >= 3:
            slices.add("three_or_more_hops")

    answers = record.get("accepted_answer_ids")
    if isinstance(answers, (list, tuple)):
        slices.add("sparse_candidates" if len(set(answers)) <= 2 else "dense_candidates")

    constraint = record.get("temporal_constraint")
    if isinstance(constraint, Mapping) and isinstance(constraint.get("cutoff_date"), str):
        cutoff = constraint["cutoff_date"]
        low = cutoff_bounds["early_max_inclusive"]
        high = cutoff_bounds["middle_max_inclusive"]
        if cutoff <= low:
            slices.add("early_cutoff")
        elif cutoff <= high:
            slices.add("middle_cutoff")
        else:
            slices.add("late_cutoff")
    return slices


def candidate_recall(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure retrieved gold endpoints from answer_scores/candidate_answer_ids."""
    labels = _qa_by_id(qa_records)
    preds = _prediction_by_id(predictions)
    if set(labels) != set(preds):
        raise ValueError("QA and prediction IDs must match exactly")
    total_gold = covered = 0
    examples_any = examples_all = 0
    for qa_id, record in labels.items():
        prediction = preds[qa_id]
        candidate_ids = prediction.get("candidate_answer_ids")
        if candidate_ids is None:
            scores = prediction.get("answer_scores")
            candidate_ids = [
                row["answer_id"] for row in scores
            ] if isinstance(scores, (list, tuple)) else []
        if not isinstance(candidate_ids, (list, tuple)):
            raise ValueError(f"prediction for QA {qa_id!r} has invalid candidates")
        candidates = set(normalize_answer_ids(candidate_ids, field=f"{qa_id} candidates", allow_empty=True))
        gold = set(normalize_answer_ids(record["accepted_answer_ids"], field=f"{qa_id} accepted_answer_ids"))
        covered_now = len(gold & candidates)
        total_gold += len(gold)
        covered += covered_now
        examples_any += covered_now > 0
        examples_all += covered_now == len(gold)
    count = len(labels)
    return {
        "example_count": count,
        "examples_with_any_gold_answer": examples_any,
        "examples_with_all_gold_answers": examples_all,
        "any_gold_answer_rate": examples_any / count,
        "all_gold_answers_rate": examples_all / count,
        "total_gold_answers": total_gold,
        "covered_gold_answers": covered,
        "candidate_recall": covered / total_gold if total_gold else 0.0,
    }


def oracle_retrieval_diagnostics(
    qa_records: Sequence[Mapping[str, Any]],
    retrieved_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify oracle retrieval completeness for gold facts and accepted answers."""
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    if not isinstance(retrieved_records, (list, tuple)):
        raise ValueError("retrieved_records must be a sequence")

    qa_by_id = _qa_by_id(qa_records)
    retrieved_by_id: dict[str, Mapping[str, Any]] = {}
    for record in retrieved_records:
        if not isinstance(record, Mapping):
            raise ValueError("retrieved records must be mappings")
        qa_id = canonical_id(record["qa_id"], "qa_id")
        if qa_id in retrieved_by_id:
            raise ValueError(f"duplicate retrieved record for QA {qa_id!r}")
        retrieved_by_id[qa_id] = record
    if set(qa_by_id) != set(retrieved_by_id):
        raise ValueError("QA and retrieved IDs must match exactly")

    complete = 0
    total_answers = total_answer_coverage = 0
    missing_facts: dict[str, list[str]] = {}
    missing_answers: dict[str, list[str]] = {}
    for qa_id, qa in qa_by_id.items():
        retrieved = retrieved_by_id[qa_id]
        fact_ids = {
            canonical_id(fact["fact_id"], "retrieved fact_id")
            for fact in retrieved.get("facts", ())
            if isinstance(fact, Mapping) and "fact_id" in fact
        }
        gold_fact_values = qa.get("supporting_path_fact_ids")
        gold_fact_ids = (
            {canonical_id(value, "supporting_path_fact_id") for value in gold_fact_values}
            if isinstance(gold_fact_values, (list, tuple))
            else set()
        )
        provenance = qa.get("provenance")
        if isinstance(provenance, Mapping):
            provenance_ids = provenance.get("supporting_fact_ids")
            if isinstance(provenance_ids, (list, tuple)):
                gold_fact_ids.update(
                    canonical_id(value, "supporting_fact_id")
                    for value in provenance_ids
                )

        candidate_values = retrieved.get("candidate_answer_ids")
        if candidate_values is None:
            candidate_values = [
                row["answer_id"]
                for row in retrieved.get("answer_scores", ())
                if isinstance(row, Mapping) and "answer_id" in row
            ]
        candidates = {
            canonical_id(value, "candidate_answer_id")
            for value in candidate_values
        } if isinstance(candidate_values, (list, tuple)) else set()
        accepted_values = qa.get("accepted_answer_ids")
        accepted = (
            {canonical_id(value, "accepted_answer_id") for value in accepted_values}
            if isinstance(accepted_values, (list, tuple))
            else set()
        )

        missing_fact_ids = sorted(gold_fact_ids - fact_ids)
        missing_answer_ids = sorted(accepted - candidates)
        if missing_fact_ids:
            missing_facts[qa_id] = missing_fact_ids
        if missing_answer_ids:
            missing_answers[qa_id] = missing_answer_ids
        total_answers += len(accepted)
        total_answer_coverage += len(accepted - set(missing_answer_ids))
        complete += not missing_fact_ids and not missing_answer_ids

    count = len(qa_by_id)
    return {
        "example_count": count,
        "complete_examples": complete,
        "completeness_rate": complete / count if count else 0.0,
        "candidate_recall": total_answer_coverage / total_answers if total_answers else 0.0,
        "total_gold_answers": total_answers,
        "covered_gold_answers": total_answer_coverage,
        "missing_supporting_fact_ids": missing_facts,
        "missing_accepted_answer_ids": missing_answers,
    }


def supporting_evidence_coverage(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure complete declared witness paths in retrieved_facts."""
    labels = _qa_by_id(qa_records)
    preds = _prediction_by_id(predictions)
    if set(labels) != set(preds):
        raise ValueError("QA and prediction IDs must match exactly")
    complete = 0
    covered_edges = 0
    total_edges = 0
    for qa_id, record in labels.items():
        path = record.get("supporting_path_fact_ids")
        if not isinstance(path, (list, tuple)) or not path:
            raise ValueError(f"QA {qa_id!r} is missing supporting_path_fact_ids")
        retrieved = preds[qa_id].get("retrieved_fact_ids", [])
        if not isinstance(retrieved, (list, tuple)):
            raise ValueError(f"prediction for QA {qa_id!r} has invalid retrieved_fact_ids")
        retrieved_ids = {canonical_id(value, "retrieved_fact_id") for value in retrieved}
        normalized_path = tuple(
            canonical_id(value, "supporting_path_fact_id") for value in path
        )
        covered = sum(fact_id in retrieved_ids for fact_id in normalized_path)
        covered_edges += covered
        total_edges += len(normalized_path)
        complete += covered == len(normalized_path)
    count = len(labels)
    return {
        "example_count": count,
        "complete_examples": complete,
        "coverage_rate": complete / count,
        "covered_supporting_edges": covered_edges,
        "total_supporting_edges": total_edges,
        "supporting_edge_coverage": covered_edges / total_edges if total_edges else 0.0,
    }


def build_held_out_report(
    freeze_manifest: Mapping[str, Any],
    qa_records: Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Aggregate answer, candidate, evidence, slice and paired-seed metrics."""
    if not isinstance(freeze_manifest, Mapping) or freeze_manifest.get("status") != "frozen":
        raise ValueError("freeze_manifest must describe a frozen benchmark")
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty test sequence")
    if not isinstance(run_predictions, Mapping) or not run_predictions:
        raise ValueError("run_predictions must be a non-empty mapping")

    cutoffs = freeze_manifest["difficulty_slices"]["temporal_cutoff"]
    bounds = {
        "early_max_inclusive": cutoffs["early_max_inclusive"],
        "middle_max_inclusive": cutoffs["middle_max_inclusive"],
    }
    run_reports: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    per_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for run_id, predictions in run_predictions.items():
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        if not isinstance(predictions, (list, tuple)):
            raise ValueError(f"predictions for run {run_id!r} must be a sequence")
        metrics = compute_answer_metrics(qa_records, predictions)
        candidates = candidate_recall(qa_records, predictions)
        evidence = supporting_evidence_coverage(qa_records, predictions)
        run_report = {
            "run_id": run_id,
            "answer_metrics": metrics,
            "candidate_recall": candidates,
            "supporting_evidence_coverage": evidence,
        }
        run_reports.append(run_report)
        seed = _run_seed(run_id)
        variant = _run_variant(run_id)
        per_seed_variant = run_report | {"seed": seed}
        if variant is not None:
            per_seed[variant].append(per_seed_variant)

        preds_by_id = _prediction_by_id(predictions)
        for slice_id in _SLICE_IDS:
            ids = [
                str(record["qa_id"])
                for record in qa_records
                if slice_id in _slice_membership(record, bounds)
            ]
            if not ids:
                continue
            slice_records = [_qa_by_id(qa_records)[qa_id] for qa_id in ids]
            slice_predictions = [preds_by_id[qa_id] for qa_id in ids]
            grouped[run_id][slice_id].append({
                "example_count": len(ids),
                "answer_metrics": compute_answer_metrics(slice_records, slice_predictions),
                "candidate_recall": candidate_recall(slice_records, slice_predictions),
                "supporting_evidence_coverage": supporting_evidence_coverage(
                    slice_records, slice_predictions
                ),
            })

    aggregate_statistics: dict[str, Any] = {}
    for variant, runs in per_seed.items():
        if not runs:
            continue
        aggregate_statistics[variant] = {
            "per_seed": [
                {
                    "seed": run["seed"],
                    "answer_metrics": run["answer_metrics"],
                    "candidate_recall": run["candidate_recall"],
                    "supporting_evidence_coverage": run["supporting_evidence_coverage"],
                }
                for run in sorted(runs, key=lambda run: (run["seed"] is None, run["seed"]))
            ],
            "answer_metrics": _metric_aggregate(
                [run["answer_metrics"] for run in runs]
            ),
            "candidate_recall": _metric_aggregate(
                [run["candidate_recall"] for run in runs]
            ),
            "supporting_evidence_coverage": _metric_aggregate(
                [run["supporting_evidence_coverage"] for run in runs]
            ),
        }

    paired_comparisons: dict[str, Any] = {}
    baseline_runs = per_seed.get("baseline", [])
    for variant in sorted(set(per_seed) - {"baseline"}):
        paired = _pair_runs_by_seed(baseline_runs, per_seed[variant])
        if paired:
            baseline_values = [
                pair["baseline"]["answer_metrics"]["exact_match_accuracy"]
                for pair in paired
            ]
            comparison_values = [
                pair["comparison"]["answer_metrics"]["exact_match_accuracy"]
                for pair in paired
            ]
            paired_comparisons[variant] = paired_seed_bootstrap_ci(
                baseline_values,
                comparison_values,
                resamples=bootstrap_resamples,
            )

    return {
        "schema_version": 1,
        "status": "complete",
        "benchmark": freeze_manifest["benchmark"]["name"],
        "freeze_manifest_status": freeze_manifest["status"],
        "test_evaluation_performed": True,
        "run_reports": run_reports,
        "aggregate_statistics": aggregate_statistics,
        "paired_seed_statistics": paired_comparisons,
        "difficulty_slice_reports": _difficulty_slice_report_mapping(
            grouped
        ),
        "bootstrap": paired_seed_bootstrap_ci(
            [0.0],
            [0.0],
            resamples=1,
        ) if False else {
            "method": "paired-seed percentile bootstrap",
            "resamples": bootstrap_resamples,
        },
    }


def run_held_out_evaluation(
    *,
    freeze_manifest: str | Path | Mapping[str, Any],
    qa_records: Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: str | Path,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Write an immutable held-out report and return it."""
    manifest = (
        freeze_manifest
        if isinstance(freeze_manifest, Mapping)
        else json.loads(Path(freeze_manifest).read_text(encoding="utf-8"))
    )
    report = build_held_out_report(
        manifest,
        qa_records,
        run_predictions,
        bootstrap_resamples=bootstrap_resamples,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "held_out_evaluation.json"
    if path.exists():
        raise FileExistsError(f"held-out report already exists: {path}")
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def evaluate_held_out_models(
    freeze_manifest: Mapping[str, Any],
    qa_records: Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    output_dir: str | Path,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Alias for the Task 68 held-out evaluation entry point."""
    return run_held_out_evaluation(
        freeze_manifest=freeze_manifest,
        qa_records=qa_records,
        run_predictions=run_predictions,
        output_dir=output_dir,
        bootstrap_resamples=bootstrap_resamples,
    )


def _qa_by_id(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result = {}
    for record in records:
        qa_id = canonical_id(record["qa_id"], "qa_id")
        if qa_id in result:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        result[qa_id] = record
    return result


def _prediction_by_id(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result = {}
    for record in records:
        qa_id = canonical_id(record["qa_id"], "qa_id")
        if qa_id in result:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        result[qa_id] = record
    return result


def _run_variant(run_id: str) -> str | None:
    lowered = run_id.lower()
    if "baseline" in lowered or "non_selr" in lowered:
        return "baseline"
    if "selr" in lowered or "bottleneck" in lowered or "latent" in lowered:
        return "selr"
    return None


def _run_seed(run_id: str) -> int | None:
    import re

    matches = re.findall(r"(?:^|[^0-9])(17|23|42)(?:[^0-9]|$)", run_id)
    if matches:
        return int(matches[-1])
    matches = re.findall(r"seed[_-]?(\d+)", run_id.lower())
    return int(matches[-1]) if matches else None


def _numeric_values(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    numeric: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        for metric, value in record.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric[metric]["values"].append(float(value))
    return {
        name: {
            "per_seed": values["values"],
            "mean": statistics.mean(values["values"]) if values["values"] else 0.0,
            "sample_std": statistics.stdev(values["values"]) if len(values["values"]) > 1 else 0.0,
        }
        for name, values in numeric.items()
    }


def _metric_aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in records[0] if records else {}:
        values = [record[key] for record in records]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            result[key] = {
                "per_seed": list(values),
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
        elif all(isinstance(value, dict) for value in values):
            result[key] = _numeric_values(values)
    return result


def _pair_runs_by_seed(
    baseline_runs: Sequence[Mapping[str, Any]],
    comparison_runs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    baseline_by_seed = {
        run["seed"]: run for run in baseline_runs if run["seed"] is not None
    }
    comparison_by_seed = {
        run["seed"]: run for run in comparison_runs if run["seed"] is not None
    }
    seeds = sorted(set(baseline_by_seed) & set(comparison_by_seed))
    return [
        {"seed": seed, "baseline": baseline_by_seed[seed], "comparison": comparison_by_seed[seed]}
        for seed in seeds
    ]


def _difficulty_slice_report_mapping(
    grouped: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for run_id, slices in grouped.items():
        compact = {
            slice_id: reports[0]
            for slice_id, reports in slices.items()
        }
        result[run_id] = compact
        variant = _run_variant(run_id)
        if variant is not None:
            seed = _run_seed(run_id)
            seed_key = f"{variant}_seed_{seed}" if seed is not None else variant
            result.setdefault(seed_key, compact)
            result.setdefault(variant, compact)
    return result


def run_frozen_held_out_evaluation(
    *,
    freeze_manifest: str | Path = "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json",
    split_dir: str | Path = "outputs/experiments/task64_hard_synthetic_splits",
    output_dir: str | Path = "outputs/experiments/task68_held_out_evaluation",
    root: str | Path = ".",
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Evaluate every frozen checkpoint on the held-out test split."""
    import os
    import platform
    import time
    import tracemalloc
    from pathlib import PureWindowsPath

    import torch
    import yaml

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.evaluation.freeze_benchmark import verify_freeze
    from src.graph.graph_builder import build_temporal_graph
    from src.retrieval.subgraph_retriever import retrieve_subgraph
    from src.training.train_selr import collate_encoded_examples
    from src.training.trainer import BaselineAnswerModel, SELRAnswerModel
    from src.utils.checkpoint import load_checkpoint
    from src.utils.seed import set_seed

    root_path = Path(root).resolve()
    manifest_path = (root_path / freeze_manifest).resolve() if not Path(freeze_manifest).is_absolute() else Path(freeze_manifest).resolve()
    split_path = (root_path / split_dir).resolve() if not Path(split_dir).is_absolute() else Path(split_dir).resolve()
    destination = (root_path / output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir).resolve()

    verification = verify_freeze(manifest_path, root=root_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("held_out_guardrails", {}).get("test_evaluation_performed") is not False:
        raise ValueError("freeze manifest does not preserve the held-out guardrail")

    facts = json.loads((split_path / "facts.json").read_text(encoding="utf-8"))
    train = json.loads((split_path / "train.json").read_text(encoding="utf-8"))
    test = json.loads((split_path / "test.json").read_text(encoding="utf-8"))
    if not isinstance(facts, list) or not facts or not isinstance(test, list) or not test:
        raise ValueError("held-out facts and test split must be non-empty")
    if any(record.get("split") != "test" for record in test):
        raise ValueError("test split contains a record from another split")

    graph = build_temporal_graph(facts)
    vocabulary = build_encoder_vocabulary(graph, train)
    model_config = manifest["model_config"]
    training_config = manifest["training_config"]
    encoder_config = model_config["encoder"]
    answer_config = model_config["answer_head"]
    embedding_dim = int(encoder_config["embedding_dim"])
    latent_dim = int(model_config["selr"]["latent_dim"])
    max_candidates = int(answer_config["max_candidates"])

    conditions = manifest["retrieval"]["conditions"]
    condition_ids = [condition["condition_id"] for condition in conditions]
    if len(condition_ids) != len(set(condition_ids)):
        raise ValueError("retrieval condition identifiers must be unique")

    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / "held_out_evaluation.json"
    predictions_dir = destination / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        raise FileExistsError(f"held-out report already exists: {result_path}")

    all_condition_reports: dict[str, Any] = {}
    all_predictions: dict[str, list[dict[str, Any]]] = {}
    seed_aggregate: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    started = time.perf_counter()

    for condition in conditions:
        condition_id = condition["condition_id"]
        settings = {
            "strategy": "relation_constrained_bfs",
            "max_hops": int(condition["max_hops"]),
            "max_nodes": int(condition["max_nodes"]),
            "max_edges": int(condition["max_edges"]),
            "retrieval_mode": str(condition.get("retrieval_mode", "constrained")),
        }
        condition_runs: list[dict[str, Any]] = []

        for checkpoint_entry in manifest["checkpoints"]:
            config_id = checkpoint_entry["configuration_id"]
            seed = checkpoint_entry["seed"]
            checkpoint_value = root_path / checkpoint_entry["path"]
            checkpoint = torch.load(checkpoint_value, map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, dict):
                raise ValueError(f"invalid checkpoint: {checkpoint_value}")

            set_seed(seed, deterministic=True, num_threads=training_config["num_threads"])
            encoder = GraphQuestionEncoder(
                vocabulary,
                embedding_dim=embedding_dim,
                dropout=float(encoder_config["dropout"]),
            )
            encoder.eval()
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)

            model_variant = next(
                item["model_variant"] for item in manifest["configurations"]
                if item["configuration_id"] == config_id
            )
            selected_config = next(
                item for item in manifest["configurations"]
                if item["configuration_id"] == config_id
            )
            if model_variant == "baseline":
                model = BaselineAnswerModel(embedding_dim)
            else:
                model = SELRAnswerModel(
                    embedding_dim,
                    latent_dim,
                    int(selected_config["max_steps"]),
                    bottleneck_enabled=bool(selected_config["bottleneck_enabled"]),
                )

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(training_config["optimizer"]["learning_rate"]),
                weight_decay=float(training_config["optimizer"]["weight_decay"]),
            )
            load_checkpoint(
                checkpoint_value,
                model=model,
                optimizer=optimizer,
                expected_config=checkpoint["config"],
                expected_seed=seed,
                map_location="cpu",
            )
            model.eval()

            graph_digest = __import__("hashlib").sha256(
                json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            predictions: list[dict[str, Any]] = []
            oracle_retrieval_records: list[dict[str, Any]] = []

            with torch.no_grad():
                for record in test:
                    qa_id = str(record["qa_id"]).strip()
                    retrieved = retrieve_subgraph(
                        graph,
                        record,
                        graph_id=graph_digest,
                        settings=settings,
                        example_id=qa_id,
                    )
                    if settings["retrieval_mode"] == "oracle":
                        oracle_retrieval_records.append({
                            "qa_id": qa_id,
                            "facts": retrieved["facts"],
                            "candidate_answer_ids": retrieved["candidate_answer_ids"],
                        })
                    candidates = tuple(retrieved["candidate_answer_ids"])
                    candidates = candidates[:max_candidates]
                    gold = normalize_answer_ids(
                        record["accepted_answer_ids"],
                        field=f"test QA {qa_id} accepted_answer_ids",
                    )
                    if not candidates:
                        predictions.append({
                            "qa_id": qa_id,
                            "status": "no_candidates",
                            "predicted_answer_ids": [],
                            "answer_scores": [],
                            "candidate_answer_ids": [],
                            "retrieved_fact_ids": [
                                fact["fact_id"] for fact in retrieved["facts"]
                            ],
                        })
                        continue
                    if set(gold).isdisjoint(set(candidates)):
                        predictions.append({
                            "qa_id": qa_id,
                            "status": "retrieval_miss",
                            "predicted_answer_ids": [],
                            "answer_scores": [
                                {"answer_id": candidate_id, "score": 0.0}
                                for candidate_id in candidates
                            ],
                            "candidate_answer_ids": list(candidates),
                            "retrieved_fact_ids": [
                                fact["fact_id"] for fact in retrieved["facts"]
                            ],
                        })
                        continue

                    encoded = encoder(retrieved)
                    memory = torch.cat(
                        (
                            encoded.context_embedding.unsqueeze(0),
                            encoded.node_embeddings,
                            encoded.edge_embeddings,
                        ),
                        dim=0,
                    )
                    memory_type_ids = torch.cat(
                        (
                            torch.zeros(1, dtype=torch.int64),
                            torch.ones(encoded.node_embeddings.shape[0], dtype=torch.int64),
                            torch.full(
                                (encoded.edge_embeddings.shape[0],),
                                2,
                                dtype=torch.int64,
                            ),
                        )
                    )
                    targets = torch.tensor(
                        [
                            float(candidate_id in gold)
                            for candidate_id in encoded.candidate_ids
                        ],
                        dtype=encoded.candidate_embeddings.dtype,
                    )
                    example = {
                        "encoder_memory": memory,
                        "encoder_memory_type_ids": memory_type_ids,
                        "context_embeddings": encoded.context_embedding,
                        "candidate_embeddings": encoded.candidate_embeddings,
                        "answer_targets": targets,
                        "qa_id": qa_id,
                        "candidate_ids": encoded.candidate_ids,
                    }
                    batch = collate_encoded_examples([example])
                    try:
                        logits = model(batch)
                        probabilities = torch.sigmoid(logits)[0, :len(candidates)].tolist()
                    except (RuntimeError, ValueError, KeyError) as exc:
                        predictions.append({
                            "qa_id": qa_id,
                            "status": "model_error",
                            "predicted_answer_ids": [],
                            "answer_scores": [],
                            "candidate_answer_ids": list(candidates),
                            "retrieved_fact_ids": [
                                fact["fact_id"] for fact in retrieved["facts"]
                            ],
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        continue
                    predicted = [
                        candidate_id
                        for candidate_id, score in zip(candidates, probabilities, strict=True)
                        if score >= 0.5
                    ]
                    if not predicted:
                        predicted = [candidates[int(torch.tensor(probabilities).argmax().item())]]
                    predictions.append({
                        "qa_id": qa_id,
                        "status": "ok",
                        "predicted_answer_ids": predicted,
                        "answer_scores": [
                            {"answer_id": candidate_id, "score": float(score)}
                            for candidate_id, score in zip(candidates, probabilities, strict=True)
                        ],
                        "candidate_answer_ids": list(candidates),
                        "retrieved_fact_ids": [
                            fact["fact_id"] for fact in retrieved["facts"]
                        ],
                    })

            prediction_name = f"{condition_id}__{config_id}__seed_{seed}.json"
            prediction_path = predictions_dir / prediction_name
            prediction_path.write_text(
                json.dumps(predictions, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            answer_metrics = compute_answer_metrics(test, predictions)
            candidate_metrics = candidate_recall(test, predictions)
            evidence_metrics = supporting_evidence_coverage(test, predictions)
            cutoffs = manifest["difficulty_slices"]["temporal_cutoff"]
            cutoff_bounds = {
                "early_max_inclusive": cutoffs["early_max_inclusive"],
                "middle_max_inclusive": cutoffs["middle_max_inclusive"],
            }
            labels_by_id = _qa_by_id(test)
            predictions_by_id = _prediction_by_id(predictions)
            difficulty_reports: dict[str, Any] = {}
            for slice_id in _SLICE_IDS:
                ids = [
                    str(record["qa_id"])
                    for record in test
                    if slice_id in _slice_membership(record, cutoff_bounds)
                ]
                if not ids:
                    continue
                slice_records = [labels_by_id[qa_id] for qa_id in ids]
                slice_predictions = [predictions_by_id[qa_id] for qa_id in ids]
                difficulty_reports[slice_id] = {
                    "example_count": len(ids),
                    "answer_metrics": compute_answer_metrics(
                        slice_records, slice_predictions
                    ),
                    "candidate_recall": candidate_recall(
                        slice_records, slice_predictions
                    ),
                    "supporting_evidence_coverage": supporting_evidence_coverage(
                        slice_records, slice_predictions
                    ),
                }
            run_report = {
                "condition_id": condition_id,
                "configuration_id": config_id,
                "model_variant": model_variant,
                "ablation_type": selected_config["ablation_type"],
                "seed": seed,
                "answer_metrics": answer_metrics,
                "candidate_recall": candidate_metrics,
                "supporting_evidence_coverage": evidence_metrics,
                "difficulty_slice_reports": difficulty_reports,
                **(
                    {
                        "oracle_retrieval_diagnostics": oracle_retrieval_diagnostics(
                            test, oracle_retrieval_records
                        )
                    }
                    if settings["retrieval_mode"] == "oracle"
                    else {}
                ),
                "prediction_artifact": {
                    "path": prediction_path.relative_to(root_path).as_posix(),
                    "sha256": __import__("hashlib").sha256(
                        prediction_path.read_bytes()
                    ).hexdigest(),
                },
            }
            condition_runs.append(run_report)
            all_predictions[f"{condition_id}__{config_id}__seed_{seed}"] = predictions
            seed_aggregate.setdefault(condition_id, {}).setdefault(config_id, {})[seed] = run_report

        all_condition_reports[condition_id] = {
            "retrieval_settings": settings,
            "run_reports": condition_runs,
        }

    configurations_report: dict[str, Any] = {}
    paired_report: dict[str, Any] = {}
    for condition_id, condition_report in all_condition_reports.items():
        configurations_report[condition_id] = {}
        for config_id, seed_runs in seed_aggregate[condition_id].items():
            runs = [seed_runs[seed] for seed in sorted(seed_runs)]
            configurations_report[condition_id][config_id] = {
                "per_seed": [
                    {
                        "seed": run["seed"],
                        "answer_metrics": run["answer_metrics"],
                        "candidate_recall": run["candidate_recall"],
                        "supporting_evidence_coverage": run["supporting_evidence_coverage"],
                    }
                    for run in runs
                ],
                "answer_metrics": _metric_aggregate(
                    [run["answer_metrics"] for run in runs]
                ),
                "candidate_recall": _metric_aggregate(
                    [run["candidate_recall"] for run in runs]
                ),
                "supporting_evidence_coverage": _metric_aggregate(
                    [run["supporting_evidence_coverage"] for run in runs]
                ),
            }

        baseline_config = next(
            item["configuration_id"] for item in manifest["configurations"]
            if item["ablation_type"] == "baseline"
        )
        paired_report[condition_id] = {}
        baseline_runs = seed_aggregate[condition_id][baseline_config]
        for config_id, seed_runs in seed_aggregate[condition_id].items():
            if config_id == baseline_config:
                continue
            shared = sorted(set(baseline_runs) & set(seed_runs))
            baseline_values = [
                baseline_runs[seed]["answer_metrics"]["exact_match_accuracy"]
                for seed in shared
            ]
            comparison_values = [
                seed_runs[seed]["answer_metrics"]["exact_match_accuracy"]
                for seed in shared
            ]
            paired_report[condition_id][config_id] = paired_seed_bootstrap_ci(
                baseline_values,
                comparison_values,
                resamples=bootstrap_resamples,
            )

    report = {
        "schema_version": 1,
        "status": "complete",
        "benchmark": manifest["benchmark"]["name"],
        "freeze_verification": verification,
        "test_evaluation_performed": True,
        "test_example_count": len(test),
        "conditions": all_condition_reports,
        "aggregate_statistics": configurations_report,
        "paired_seed_statistics": paired_report,
        "confidence_interval": {
            "method": "paired-seed percentile bootstrap",
            "level": 0.95,
            "resamples": bootstrap_resamples,
            "seed": 67,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "device": "cpu",
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    report_path = destination / "held_out_evaluation.json"
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report_text)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for the frozen Task 68 held-out evaluation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Task 68 on every frozen held-out checkpoint and retrieval condition."
    )
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path("outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task68_held_out_evaluation"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    report = run_frozen_held_out_evaluation(
        freeze_manifest=args.freeze_manifest,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        root=args.root,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
