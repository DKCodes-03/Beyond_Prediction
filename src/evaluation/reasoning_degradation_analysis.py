"""Task 82: benchmark difficulty degradation analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.graph.graph_utils import canonical_id


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in values]
    return {
        "per_seed": values,
        "mean": statistics.mean(values) if values else 0.0,
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _seed(run_id: str) -> str:
    match = re.search(r"(?:^|[^0-9])seed[_-]?([0-9]+)(?:[^0-9]|$)", run_id.lower())
    return match.group(1) if match else "aggregate"


def _configuration(run_id: str) -> str:
    lowered = run_id.lower()
    for token in (
        "matched_non_selr_baseline",
        "matched_selr",
        "selr_latent_steps_1",
        "selr_latent_steps_2",
        "selr_latent_steps_4",
        "selr_bottleneck_disabled",
    ):
        if token in lowered:
            return token
    if "baseline" in lowered or "non_selr" in lowered:
        return "baseline"
    if "selr" in lowered:
        return "selr"
    return run_id.split("__", 1)[0]


def _qa_slice(record: Mapping[str, Any], dimension: str) -> str:
    complexity = record.get("reasoning_complexity")
    complexity = complexity if isinstance(complexity, Mapping) else {}
    if dimension == "hop_count":
        hop = len(record.get("relation_sequence", []))
        if hop == 1:
            return "1_hop"
        if hop == 2:
            return "2_hops"
        if hop >= 3:
            return "3_or_more_hops"
        return "unknown"
    if dimension == "ambiguity":
        value = complexity.get("ambiguity")
        if value not in ("low", "medium", "high"):
            count = complexity.get("supporting_path_count")
            if isinstance(count, int) and not isinstance(count, bool):
                value = "low" if count <= 1 else "medium" if count <= 3 else "high"
            else:
                value = "unknown"
        return str(value)
    if dimension == "candidate_density":
        value = complexity.get("candidate_density_target")
        if isinstance(value, int) and not isinstance(value, bool):
            return f"candidate_density_{value}"
        candidate = record.get("candidate_density")
        if isinstance(candidate, Mapping) and isinstance(candidate.get("target"), int):
            return f"candidate_density_{candidate['target']}"
        return "unknown"
    if dimension == "temporal_conflict":
        value = complexity.get("temporal_conflict_level")
        if value not in ("none", "single", "multiple"):
            conflict = record.get("temporal_conflict")
            value = conflict.get("level") if isinstance(conflict, Mapping) else "none"
        if value not in ("none", "single", "multiple"):
            value = "none"
        return f"temporal_conflict_{value}"
    raise ValueError(f"unsupported degradation dimension: {dimension}")


def _is_correct(qa_record: Mapping[str, Any], prediction: Mapping[str, Any]) -> bool:
    accepted = {
        canonical_id(value, "accepted_answer_id")
        for value in qa_record["accepted_answer_ids"]
    }
    predicted = {
        canonical_id(value, "predicted_answer_id")
        for value in prediction.get("predicted_answer_ids", [])
    }
    return bool(accepted) and predicted == accepted


def build_task82_degradation_report(
    qa_records: Sequence[Mapping[str, Any]],
    run_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    benchmark_name: str = "hard-synthetic",
) -> dict[str, Any]:
    """Compute four degradation curves and seed-level statistical summaries."""
    if not isinstance(qa_records, (list, tuple)) or not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    if not isinstance(run_predictions, Mapping) or not run_predictions:
        raise ValueError("run_predictions must be a non-empty mapping")

    qa_by_id: dict[str, Mapping[str, Any]] = {}
    for record in qa_records:
        if not isinstance(record, Mapping) or not isinstance(record.get("qa_id"), str):
            raise ValueError("every QA record must be a mapping with a qa_id")
        qa_id = canonical_id(record["qa_id"], "qa_id")
        if qa_id in qa_by_id:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        qa_by_id[qa_id] = record

    dimensions = ("hop_count", "ambiguity", "candidate_density", "temporal_conflict")
    by_configuration: dict[str, dict[str, dict[str, list[tuple[str, float]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for run_id, predictions in run_predictions.items():
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        if not isinstance(predictions, (list, tuple)):
            raise ValueError(f"predictions for run {run_id!r} must be a sequence")
        predictions_by_id: dict[str, Mapping[str, Any]] = {}
        for prediction in predictions:
            if not isinstance(prediction, Mapping):
                raise ValueError("prediction records must be mappings")
            qa_id = canonical_id(prediction["qa_id"], "qa_id")
            if qa_id in predictions_by_id:
                raise ValueError(f"duplicate prediction qa_id {qa_id!r}")
            predictions_by_id[qa_id] = prediction
        if set(predictions_by_id) != set(qa_by_id):
            raise ValueError("QA and prediction IDs must match exactly")

        configuration = _configuration(run_id)
        seed = _seed(run_id)
        for qa_id, record in qa_by_id.items():
            correct = _is_correct(record, predictions_by_id[qa_id])
            for dimension in dimensions:
                slice_id = _qa_slice(record, dimension)
                by_configuration[configuration][dimension][slice_id].append(
                    (seed, 1.0 if correct else 0.0)
                )

    dimension_results: dict[str, Any] = {}
    for dimension in dimensions:
        slice_ids = sorted({
            slice_id
            for config_data in by_configuration.values()
            for slice_id in config_data[dimension]
        })
        dimension_slices: dict[str, Any] = {}
        curve: list[dict[str, Any]] = []
        configuration_curves: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for slice_id in slice_ids:
            seed_values: dict[str, list[float]] = defaultdict(list)
            example_count = 0
            correct_count = 0
            for configuration, config_data in by_configuration.items():
                for seed, value in config_data[dimension][slice_id]:
                    seed_values[f"{configuration}__seed_{seed}" if seed != "aggregate" else configuration].append(value)
                    example_count += 1
                    correct_count += int(value)
                configuration_seed_values = [
                    statistics.mean([
                        value
                        for run_seed, value in config_data[dimension][slice_id]
                        if run_seed == seed
                    ])
                    for seed in sorted({
                        run_seed
                        for run_seed, _ in config_data[dimension][slice_id]
                    })
                ]
                configuration_summary = _mean_std(configuration_seed_values)
                configuration_curves[configuration].append({
                    "slice": slice_id,
                    "exact_match_accuracy": configuration_summary["mean"],
                    "sample_std": configuration_summary["sample_std"],
                    "example_count": sum(
                        1
                        for _, _ in config_data[dimension][slice_id]
                    ),
                    "per_seed": configuration_summary["per_seed"],
                })
            per_seed = []
            for values in seed_values.values():
                per_seed.append(statistics.mean(values))
            summary = _mean_std(per_seed)
            summary.update({
                "slice": slice_id,
                "example_count": example_count,
                "correct_count": correct_count,
                "exact_match_accuracy": summary["mean"],
            })
            dimension_slices[slice_id] = summary
            curve.append({
                "slice": slice_id,
                "exact_match_accuracy": summary["mean"],
                "sample_std": summary["sample_std"],
                "example_count": example_count,
            })

        baseline = max(
            (item["exact_match_accuracy"] for item in curve),
            default=0.0,
        )
        statistical = {
            slice_id: {
                **summary,
                "absolute_degradation": baseline - summary["exact_match_accuracy"],
                "relative_degradation": (
                    (baseline - summary["exact_match_accuracy"]) / baseline
                    if baseline else 0.0
                ),
            }
            for slice_id, summary in dimension_slices.items()
        }
        dimension_results[dimension] = {
            "slices": dimension_slices,
            "curve": curve,
            "statistical_summary": statistical,
            "by_configuration": dict(configuration_curves),
        }

    return {
        "schema_version": 1,
        "task_id": 82,
        "status": "complete",
        "benchmark": benchmark_name,
        "example_count": len(qa_records),
        "run_count": len(run_predictions),
        "dimensions": dimension_results,
        "degradation_curves": {
            dimension: value["curve"]
            for dimension, value in dimension_results.items()
        },
        "statistical_summaries": {
            dimension: value["statistical_summary"]
            for dimension, value in dimension_results.items()
        },
        "configuration_curves": {
            dimension: value["by_configuration"]
            for dimension, value in dimension_results.items()
        },
    }


def plot_task82_degradation(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> list[dict[str, str]]:
    """Save one PNG degradation curve per difficulty dimension."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []
    labels = {
        "hop_count": "Exact match by hop count",
        "ambiguity": "Exact match by ambiguity",
        "candidate_density": "Exact match by candidate density",
        "temporal_conflict": "Exact match by temporal-conflict level",
    }
    for dimension, title in labels.items():
        curve = report["degradation_curves"][dimension]
        if not curve:
            continue
        path = destination / f"task82_{dimension}_degradation.png"
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            figure, axis = plt.subplots(figsize=(7, 4))
            x = [item["slice"] for item in curve]
            y = [item["exact_match_accuracy"] for item in curve]
            errors = [item["sample_std"] for item in curve]
            axis.errorbar(x, y, yerr=errors, marker="o", capsize=4)
            axis.set_title(title)
            axis.set_xlabel(dimension.replace("_", " "))
            axis.set_ylabel("Exact-match accuracy")
            axis.set_ylim(0.0, 1.0)
            axis.grid(True, alpha=0.25)
            figure.tight_layout()
            figure.savefig(path, dpi=150)
            plt.close(figure)
        except Exception:
            from PIL import Image, ImageDraw
            image = Image.new("RGB", (900, 500), "white")
            draw = ImageDraw.Draw(image)
            left, right, top, bottom = 80, 870, 40, 450
            draw.text((left, 10), title, fill="black")
            for tick in range(6):
                y = bottom - tick * (bottom - top) // 5
                draw.line((left, y, right, y), fill=(220, 220, 220), width=1)
                draw.text((35, y - 8), f"{tick / 5:.1f}", fill="black")
            points = []
            for index, item in enumerate(curve):
                x = left + (index * (right - left) // max(1, len(curve) - 1))
                y = bottom - int(item["exact_match_accuracy"] * (bottom - top))
                points.append((x, y))
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(31, 119, 180))
                draw.text((x - 20, bottom + 8), str(item["slice"]), fill="black")
            if len(points) > 1:
                draw.line(points, fill=(31, 119, 180), width=3)
            image.save(path)
        artifacts.append({
            "dimension": dimension,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return artifacts


def run_task82_degradation_analysis(
    *,
    qa_records: str | Path | Sequence[Mapping[str, Any]],
    run_predictions: str | Path | Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Write an immutable Task 82 JSON report and four visualizations."""
    root_path = Path(root).resolve()
    qa = qa_records if isinstance(qa_records, (list, tuple)) else json.loads(
        (Path(qa_records) if Path(qa_records).is_absolute() else root_path / qa_records).read_text(encoding="utf-8")
    )
    qa = [dict(record) for record in qa]
    missing_metadata = any(
        not isinstance(record.get("reasoning_complexity"), Mapping)
        for record in qa
    )
    if missing_metadata:
        from src.evaluation.synthetic_benchmark import generate_harder_synthetic_benchmark

        regenerated = generate_harder_synthetic_benchmark(
            seed=61,
            seed_count=4,
            branches=3,
            max_hops=4,
        )
        metadata_by_id = {
            str(record["qa_id"]): record
            for record in regenerated["qa_records"]
        }
        recovered = 0
        for record in qa:
            source = metadata_by_id.get(str(record["qa_id"]))
            if source is None:
                continue
            complexity = dict(source.get("reasoning_complexity", {}))
            if complexity:
                record["reasoning_complexity"] = complexity
                record["supporting_path_count"] = source.get("supporting_path_count")
                if isinstance(source.get("candidate_density"), Mapping):
                    record["candidate_density"] = dict(source["candidate_density"])
                if isinstance(source.get("temporal_conflict"), Mapping):
                    record["temporal_conflict"] = dict(source["temporal_conflict"])
                recovered += 1
        if recovered != len(qa):
            raise ValueError(
                f"Task 82 difficulty metadata could not be recovered for "
                f"{len(qa) - recovered} QA records"
            )
    if isinstance(run_predictions, Mapping):
        predictions = run_predictions
    else:
        prediction_path = (
            Path(run_predictions)
            if Path(run_predictions).is_absolute()
            else root_path / run_predictions
        )
        if prediction_path.is_dir():
            predictions = {
                path.stem: json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(prediction_path.glob("*.json"))
            }
        else:
            predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    report = build_task82_degradation_report(qa, predictions)
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root_path / destination
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "task82_degradation_analysis.json"
    checksum_path = destination / "task82_degradation_analysis.json.sha256"
    if json_path.exists() or checksum_path.exists():
        raise FileExistsError(f"Task 82 degradation report already exists: {json_path}")
    visualizations = plot_task82_degradation(report, destination)
    report["visualizations"] = visualizations
    encoded = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with json_path.open("xb") as stream:
        stream.write(encoded)
    checksum = hashlib.sha256(encoded).hexdigest()
    with checksum_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(checksum + "\n")
    return report


analyze_task82_degradation = build_task82_degradation_report
build_degradation_report = build_task82_degradation_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 82 difficulty degradation analysis")
    parser.add_argument("--qa-records", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/task82_degradation"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    report = run_task82_degradation_analysis(
        qa_records=args.qa_records,
        run_predictions=args.predictions,
        output_dir=args.output_dir,
        root=args.root,
    )
    print(json.dumps({"status": report["status"], "task_id": 82, "visualizations": report["visualizations"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
