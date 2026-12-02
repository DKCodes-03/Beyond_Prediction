"""Retrieval-budget sensitivity analysis for frozen held-out evaluations."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_answer_metrics
from src.evaluation.held_out_evaluation import (
    candidate_recall,
    supporting_evidence_coverage,
)


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in values]
    return {
        "per_seed": values,
        "mean": statistics.mean(values) if values else 0.0,
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def accuracy_degradation(
    full_graph_accuracy: float,
    limited_accuracy: float,
) -> dict[str, float]:
    """Return absolute and relative exact-match degradation."""
    if isinstance(full_graph_accuracy, bool) or isinstance(limited_accuracy, bool):
        raise ValueError("accuracy values must be numeric")
    if not isinstance(full_graph_accuracy, (int, float)) or not isinstance(limited_accuracy, (int, float)):
        raise ValueError("accuracy values must be numeric")
    full = float(full_graph_accuracy)
    limited = float(limited_accuracy)
    if not 0 <= full <= 1 or not 0 <= limited <= 1:
        raise ValueError("accuracy values must be between zero and one")
    absolute = limited - full
    relative = absolute / full if full else 0.0
    return {
        "absolute_change": absolute,
        "accuracy_drop": -absolute,
        "relative_change": relative,
    }


def build_retrieval_sensitivity_report(
    freeze_manifest: Mapping[str, Any],
    held_out_report: Mapping[str, Any],
    *,
    latency_measurements: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate frozen held-out results across matched retrieval budgets."""
    if not isinstance(freeze_manifest, Mapping) or freeze_manifest.get("status") != "frozen":
        raise ValueError("freeze_manifest must describe a frozen benchmark")
    if not isinstance(held_out_report, Mapping) or held_out_report.get("status") != "complete":
        raise ValueError("held_out_report must describe a complete held-out evaluation")

    aggregate = held_out_report.get("aggregate_statistics")
    if not isinstance(aggregate, Mapping):
        raise ValueError("held_out_report must contain aggregate_statistics")

    condition_ids = [
        condition["condition_id"]
        for condition in freeze_manifest["retrieval"]["conditions"]
        if isinstance(condition, Mapping) and isinstance(condition.get("condition_id"), str)
    ]
    if not condition_ids or "full_graph" not in condition_ids:
        raise ValueError("freeze manifest must include a full_graph retrieval condition")
    if set(condition_ids) != set(aggregate):
        missing = sorted(set(condition_ids) - set(aggregate))
        extra = sorted(set(aggregate) - set(condition_ids))
        raise ValueError(
            f"held-out conditions do not match freeze: missing={missing}, extra={extra}"
        )

    baseline_name = next(
        (
            config["configuration_id"]
            for config in freeze_manifest["configurations"]
            if config.get("ablation_type") == "baseline"
        ),
        None,
    )
    if baseline_name is None:
        raise ValueError("freeze manifest must identify a baseline configuration")

    latencies = latency_measurements or {}
    condition_report: dict[str, Any] = {}
    by_configuration: dict[str, dict[str, Any]] = defaultdict(dict)

    for condition_id in condition_ids:
        settings = aggregate[condition_id]
        condition_report[condition_id] = {
            "configurations": {},
            "retrieval_settings": next(
                (
                    dict(condition)
                    for condition in freeze_manifest["retrieval"]["conditions"]
                    if condition["condition_id"] == condition_id
                ),
                {},
            ),
        }
        for config_id, metrics in settings.items():
            if not isinstance(metrics, Mapping):
                continue
            exact = metrics.get("answer_metrics", {}).get("exact_match_accuracy", {})
            candidate = metrics.get("candidate_recall", {}).get("candidate_recall", {})
            evidence = metrics.get("supporting_evidence_coverage", {}).get(
                "coverage_rate", {}
            )
            exact_values = exact.get("per_seed", []) if isinstance(exact, Mapping) else []
            candidate_values = candidate.get("per_seed", []) if isinstance(candidate, Mapping) else []
            evidence_values = evidence.get("per_seed", []) if isinstance(evidence, Mapping) else []

            base_exact = aggregate["full_graph"].get(config_id, {}).get(
                "answer_metrics", {}
            ).get("exact_match_accuracy", {})
            base_mean = (
                float(base_exact["mean"]) if isinstance(base_exact, Mapping) else 0.0
            )
            current_mean = (
                float(exact["mean"]) if isinstance(exact, Mapping) else 0.0
            )
            degradation = accuracy_degradation(base_mean, current_mean)

            latency_entry = latencies.get(condition_id, {})
            if isinstance(latency_entry, Mapping):
                latency_entry = latency_entry.get(config_id, latency_entry)
            total_seconds = (
                float(latency_entry["retrieval_wall_seconds"])
                if isinstance(latency_entry, Mapping)
                and isinstance(latency_entry.get("retrieval_wall_seconds"), (int, float))
                else None
            )
            efficiency = None
            if total_seconds is not None and total_seconds > 0:
                efficiency = {
                    "exact_match_points_per_second": (
                        current_mean / total_seconds
                    ),
                    "candidate_recall_per_second": (
                        (
                            float(candidate["mean"])
                            if isinstance(candidate, Mapping)
                            else 0.0
                        )
                        / total_seconds
                    ),
                }

            record = {
                "configuration_id": config_id,
                "answer_metrics": dict(metrics.get("answer_metrics", {})),
                "candidate_recall": dict(metrics.get("candidate_recall", {})),
                "supporting_evidence_coverage": dict(
                    metrics.get("supporting_evidence_coverage", {})
                ),
                "accuracy_degradation_from_full_graph": degradation,
                "retrieval_latency": latency_entry if latency_entry else None,
                "efficiency": efficiency,
                "_seed_values": {
                    "exact_match": list(exact_values),
                    "candidate_recall": list(candidate_values),
                    "supporting_path_coverage": list(evidence_values),
                },
            }
            condition_report[condition_id]["configurations"][config_id] = record
            by_configuration[config_id][condition_id] = record

    return {
        "schema_version": 1,
        "status": "complete",
        "benchmark": freeze_manifest["benchmark"]["name"],
        "freeze_manifest_status": freeze_manifest["status"],
        "held_out_evaluation_status": held_out_report["status"],
        "baseline_configuration": baseline_name,
        "conditions": condition_report,
        "by_configuration": dict(by_configuration),
        "accuracy_degradation": {
            condition_id: {
                config_id: report["accuracy_degradation_from_full_graph"]
                for config_id, report in condition_report[condition_id]["configurations"].items()
            }
            for condition_id in condition_ids
        },
        "candidate_recall": {
            condition_id: {
                config_id: report["candidate_recall"]
                for config_id, report in condition_report[condition_id]["configurations"].items()
            }
            for condition_id in condition_ids
        },
        "supporting_path_coverage": {
            condition_id: {
                config_id: report["supporting_evidence_coverage"]
                for config_id, report in condition_report[condition_id]["configurations"].items()
            }
            for condition_id in condition_ids
        },
        "retrieval_latency": {
            condition_id: {
                config_id: report["retrieval_latency"]
                for config_id, report in condition_report[condition_id]["configurations"].items()
            }
            for condition_id in condition_ids
        },
        "efficiency": {
            condition_id: {
                config_id: report["efficiency"]
                for config_id, report in condition_report[condition_id]["configurations"].items()
            }
            for condition_id in condition_ids
        },
    }


def measure_retrieval_latency(
    facts: Sequence[Mapping[str, Any]],
    qa_records: Sequence[Mapping[str, Any]],
    conditions: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 1,
) -> dict[str, Any]:
    """Measure retrieval-only wall time for every frozen retrieval condition."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(facts, (list, tuple)) or not facts:
        raise ValueError("facts must be a non-empty sequence")
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")

    from src.graph.graph_builder import build_temporal_graph
    from src.retrieval.subgraph_retriever import retrieve_subgraph

    graph = build_temporal_graph(facts)
    graph_digest = __import__("hashlib").sha256(
        json.dumps(facts, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    measurements: dict[str, Any] = {}
    for condition in conditions:
        condition_id = condition["condition_id"]
        settings = {
            "strategy": "relation_constrained_bfs",
            "max_hops": int(condition["max_hops"]),
            "max_nodes": int(condition["max_nodes"]),
            "max_edges": int(condition["max_edges"]),
        }
        elapsed_runs: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            for record in qa_records:
                retrieve_subgraph(
                    graph,
                    record,
                    graph_id=graph_digest,
                    settings=settings,
                    example_id=str(record["qa_id"]),
                )
            elapsed_runs.append(time.perf_counter() - started)
        elapsed = statistics.mean(elapsed_runs)
        measurements[condition_id] = {
            "retrieval_wall_seconds": elapsed,
            "retrieval_wall_seconds_per_repeat": elapsed_runs,
            "amortized_ms_per_example": elapsed * 1000.0 / len(qa_records),
            "examples_per_second": len(qa_records) / elapsed if elapsed else 0.0,
            "example_count": len(qa_records),
            "repeats": repeats,
            "measurement_scope": "retrieval only; graph setup excluded",
        }
    return measurements


def run_retrieval_budget_sensitivity(
    *,
    freeze_manifest: str | Path | Mapping[str, Any],
    held_out_report: str | Path | Mapping[str, Any],
    output_dir: str | Path,
    root: str | Path = ".",
    latency_measurements: str | Path | Mapping[str, Any] | None = None,
    split_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write an immutable Task 69 sensitivity report."""
    root_path = Path(root).resolve()
    freeze = (
        freeze_manifest
        if isinstance(freeze_manifest, Mapping)
        else json.loads(Path(freeze_manifest).read_text(encoding="utf-8"))
    )
    held = (
        held_out_report
        if isinstance(held_out_report, Mapping)
        else json.loads(Path(held_out_report).read_text(encoding="utf-8"))
    )
    if isinstance(latency_measurements, Mapping):
        latencies = latency_measurements
    elif latency_measurements is not None:
        latencies = json.loads(Path(latency_measurements).read_text(encoding="utf-8"))
    elif split_dir is not None:
        root_path = Path(root).resolve()
        resolved_split_dir = (
            split_dir
            if Path(split_dir).is_absolute()
            else root_path / split_dir
        )
        facts = json.loads((resolved_split_dir / "facts.json").read_text(encoding="utf-8"))
        qa_records = json.loads((resolved_split_dir / "test.json").read_text(encoding="utf-8"))
        latencies = measure_retrieval_latency(
            facts,
            qa_records,
            freeze["retrieval"]["conditions"],
        )
    else:
        latencies = {}

    report = build_retrieval_sensitivity_report(freeze, held, latency_measurements=latencies)
    destination = (root_path / output_dir).resolve() if not Path(output_dir).is_absolute() else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "retrieval_budget_sensitivity.json"
    if path.exists():
        raise FileExistsError(f"retrieval sensitivity report already exists: {path}")
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


# Concise aliases used by experiment scripts and callers.
evaluate_retrieval_budget_sensitivity = run_retrieval_budget_sensitivity
build_retrieval_sensitivity = build_retrieval_sensitivity_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate Task 69 retrieval-budget sensitivity.")
    parser.add_argument(
        "--freeze-manifest",
        type=Path,
        default=Path("outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
    )
    parser.add_argument(
        "--held-out-report",
        type=Path,
        default=Path("outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task69_retrieval_sensitivity"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--latency-measurements", type=Path)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits"),
    )
    args = parser.parse_args(argv)
    report = run_retrieval_budget_sensitivity(
        freeze_manifest=args.freeze_manifest,
        held_out_report=args.held_out_report,
        output_dir=args.output_dir,
        root=args.root,
        latency_measurements=args.latency_measurements,
        split_dir=args.split_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
