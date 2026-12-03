"""Summarize paired explanation-supervision experiments across matched seeds."""

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.checkpoint_explanation_metrics import exact_paired_p_value
from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.graph.graph_utils import canonical_id
from src.ingestion.artifact_store import _atomic_write


def _load_json(path: Path, checksums: dict[str, str]) -> Any:
    data = path.read_bytes()
    checksums[path.as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def _distribution(values: list[float | None]) -> dict[str, Any]:
    observed = [value for value in values if value is not None]
    return {
        "per_seed": values,
        "mean": statistics.mean(observed) if observed else None,
        "sample_std": statistics.stdev(observed) if len(observed) > 1 else None,
        "min": min(observed) if observed else None,
        "max": max(observed) if observed else None,
    }


def build_explanation_supervision_report(
    questions_path: str | Path, comparison_paths: list[str | Path]
) -> dict[str, Any]:
    """Join answer and path results per QA, then summarize variation across seeds."""
    if not comparison_paths:
        raise ValueError("at least one scored checkpoint comparison is required")
    checksums: dict[str, str] = {}
    questions_file = Path(questions_path)
    questions = _load_json(questions_file, checksums)
    labels = {
        canonical_id(qa["qa_id"], "qa_id"): normalize_answer_ids(qa["accepted_answer_ids"])
        for qa in questions
    }
    if not labels or len(labels) != len(questions):
        raise ValueError("questions must have unique IDs")
    hop_groups: dict[int, list[str]] = defaultdict(list)
    for qa in questions:
        hop_groups[len(qa["relation_sequence"])].append(canonical_id(qa["qa_id"], "qa_id"))
    test_checksum = checksums[questions_file.as_posix()]

    runs = {}
    shared_protocol = None
    for value in comparison_paths:
        path = Path(value)
        comparison = _load_json(path, checksums)
        if (
            comparison.get("status") != "complete"
            or comparison.get("schema_version") != 1
            or "explanation_comparison" not in comparison
        ):
            raise ValueError(f"{path}: expected a completed scored explanation comparison")
        seed = comparison["seed"]
        if type(seed) is not int or seed in runs:
            raise ValueError(f"{path}: invalid or repeated seed {seed!r}")
        if comparison["input_sha256"]["test"] != test_checksum:
            raise ValueError(f"{path}: test question checksum mismatch")
        protocol = {
            "dataset": comparison["dataset"],
            "input_sha256": comparison["input_sha256"],
            "target_policy": comparison["explanation_comparison"]["target_policy"],
            "explanation_training_config": {
                key: value for key, value in comparison["training"]["config"].items()
                if key not in {"seed", "checkpoint_dir", "log_dir"}
            },
        }
        if shared_protocol is None:
            shared_protocol = protocol
        elif shared_protocol != protocol:
            raise ValueError(f"{path}: inputs or training protocol differ across seeds")

        artifacts = comparison["artifacts"]
        before = _load_json(path.parent / artifacts["before_predictions"], checksums)
        after = _load_json(path.parent / artifacts["after_predictions"], checksums)
        explanations = _load_json(path.parent / artifacts["after_explanations"], checksums)
        before_metrics = compute_answer_metrics(questions, before)
        after_metrics = compute_answer_metrics(questions, after)
        correctness = [
            {
                canonical_id(row["qa_id"], "qa_id"): normalize_answer_ids(
                    row["predicted_answer_ids"], allow_empty=True
                ) == labels[canonical_id(row["qa_id"], "qa_id")]
                for row in predictions
            }
            for predictions in (before, after)
        ]
        before_exact, after_exact = correctness
        improved = sum(not before_exact[qa_id] and after_exact[qa_id] for qa_id in labels)
        regressed = sum(before_exact[qa_id] and not after_exact[qa_id] for qa_id in labels)

        valid_paths = {}
        for row in explanations:
            qa_id = canonical_id(row["qa_id"], "qa_id")
            if qa_id in valid_paths or qa_id not in labels or row["answer_id"] != labels[qa_id][0]:
                raise ValueError(f"{path}: mismatched explanation target for {qa_id!r}")
            valid = row["evaluation"]["supporting_path_valid"]
            if type(valid) is not bool:
                raise ValueError(f"{path}: invalid path verdict for {qa_id!r}")
            valid_paths[qa_id] = valid
        if set(valid_paths) != set(labels):
            raise ValueError(f"{path}: explanation artifacts do not cover the test questions")
        stored_metrics = comparison["explanation_comparison"]["answer_plus_explanation"]
        supported = sum(row["evaluation"]["supported_edge_count"] for row in explanations)
        temporal = sum(row["evaluation"]["temporally_consistent_edge_count"] for row in explanations)
        claimed = sum(row["evaluation"]["claimed_edge_count"] for row in explanations)
        valid_count = sum(valid_paths.values())
        if (supported, temporal, claimed, valid_count) != tuple(
            stored_metrics[key] for key in (
                "supported_edge_count", "temporally_consistent_edge_count",
                "claimed_edge_count", "valid_supporting_path_count",
            )
        ):
            raise ValueError(f"{path}: explanation artifacts disagree with stored metrics")

        def joint_counts(ids: list[str]) -> dict[str, Any]:
            return {
                "questions": len(ids),
                "answer_correct_and_path_valid": sum(after_exact[key] and valid_paths[key] for key in ids),
                "answer_correct_and_path_invalid": sum(after_exact[key] and not valid_paths[key] for key in ids),
                "answer_wrong_and_path_valid": sum(not after_exact[key] and valid_paths[key] for key in ids),
                "answer_wrong_and_path_invalid": sum(not after_exact[key] and not valid_paths[key] for key in ids),
            }

        runs[seed] = {
            "seed": seed,
            "comparison_path": path.as_posix(),
            "answer_only_exact_match": before_metrics["exact_match_accuracy"],
            "explanation_trained_exact_match": after_metrics["exact_match_accuracy"],
            "answer_exact_match_delta": (
                after_metrics["exact_match_accuracy"] - before_metrics["exact_match_accuracy"]
            ),
            "improved": improved,
            "regressed": regressed,
            "paired_exact_p_value": exact_paired_p_value(improved, regressed),
            "factual_edge_support": supported / claimed if claimed else None,
            "temporal_consistency": temporal / claimed if claimed else None,
            "complete_path_validity": valid_count / len(labels),
            "joint_outcomes": joint_counts(list(labels)),
            "joint_outcomes_by_hop_count": {
                str(hop): joint_counts(ids) for hop, ids in sorted(hop_groups.items())
            },
        }

    ordered = [runs[seed] for seed in sorted(runs)]
    summaries = {
        field: _distribution([row[field] for row in ordered])
        for field in (
            "answer_only_exact_match", "explanation_trained_exact_match",
            "answer_exact_match_delta", "factual_edge_support",
            "temporal_consistency", "complete_path_validity",
        )
    }
    effect = summaries["answer_exact_match_delta"]["mean"]
    if effect > 0:
        observed = "improved_mean_exact_match"
    elif effect < 0:
        observed = "degraded_mean_exact_match"
    elif any(row["improved"] or row["regressed"] for row in ordered):
        observed = "unchanged_mean_with_paired_changes"
    else:
        observed = "unchanged_paired_exact_match"
    return {
        "schema_version": 1,
        "report": "task104_explanation_supervision_analysis",
        "seeds": sorted(runs),
        "questions_per_seed": len(labels),
        "input_sha256": checksums,
        "protocol": shared_protocol,
        "observed_answer_effect": observed,
        "answer_only_at_ceiling_in_every_seed": all(
            row["answer_only_exact_match"] == 1.0 for row in ordered
        ),
        "seed_summaries": summaries,
        "runs": ordered,
        "interpretation_limits": [
            "All seeds reuse the same test questions. Paired tests are per seed.",
            "Extra training and explanation supervision vary together; there is no matched answer-only continuation control.",
            "The answer-only checkpoint has no explanation decoder. Joint path outcomes describe the explanation-trained checkpoint.",
            "Exact match describes answers on the pilot; it does not establish reasoning quality on harder questions.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Task 104 joint answer and explanation analysis.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_explanation_supervision_report(args.questions, args.comparisons)
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
