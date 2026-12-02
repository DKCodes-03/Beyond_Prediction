"""Freeze and run the Task 81 oracle-retrieval model comparison."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.freeze_benchmark import _sha256, verify_freeze
from src.evaluation.held_out_evaluation import run_frozen_held_out_evaluation


_REQUIRED_ABLATIONS = {"baseline", "selr", "latent_steps", "bottleneck"}


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _artifact_path(root: Path, entry: Mapping[str, Any]) -> Path:
    value = entry.get("path")
    if not isinstance(value, str) or not value:
        raise ValueError("frozen artifact path must be a non-empty string")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return path


def _verify_source_artifacts(manifest: Mapping[str, Any], root: Path) -> None:
    entries = [
        *manifest.get("data_and_manifests", ()),
        *manifest.get("checkpoints", ()),
    ]
    if not entries:
        raise ValueError("source freeze has no data or checkpoint artifacts")
    for entry in entries:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("sha256"), str):
            raise ValueError("source freeze contains an invalid artifact entry")
        path = _artifact_path(root, entry)
        if not path.is_file() or _sha256(path) != entry["sha256"]:
            raise ValueError(f"source frozen artifact missing or changed: {path}")


def _source_hashes(root: Path) -> list[dict[str, str]]:
    source_files = sorted((root / "src").rglob("*.py"))
    if not source_files:
        raise ValueError("source tree is missing")
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path),
        }
        for path in source_files
    ]


def _validate_comparison_scope(manifest: Mapping[str, Any]) -> tuple[list[int], list[str]]:
    configurations = manifest.get("configurations")
    checkpoints = manifest.get("checkpoints")
    if not isinstance(configurations, list) or not isinstance(checkpoints, list):
        raise ValueError("source freeze must contain configurations and checkpoints")
    configuration_ids: dict[str, Mapping[str, Any]] = {}
    for configuration in configurations:
        if not isinstance(configuration, Mapping):
            raise ValueError("frozen configurations must be objects")
        configuration_id = configuration.get("configuration_id")
        if not isinstance(configuration_id, str) or not configuration_id.strip():
            raise ValueError("every configuration requires a non-empty identifier")
        if configuration_id in configuration_ids:
            raise ValueError(f"duplicate frozen configuration {configuration_id!r}")
        configuration_ids[configuration_id] = configuration
    if {config.get("ablation_type") for config in configuration_ids.values()} != _REQUIRED_ABLATIONS:
        raise ValueError("freeze must include baseline, SELR, latent-step, and bottleneck configurations")

    seed_sets: dict[str, set[int]] = {
        configuration_id: set() for configuration_id in configuration_ids
    }
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, Mapping):
            raise ValueError("frozen checkpoints must be objects")
        configuration_id = checkpoint.get("configuration_id")
        seed = checkpoint.get("seed")
        if configuration_id not in configuration_ids:
            raise ValueError(f"checkpoint references unknown configuration {configuration_id!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("checkpoint seeds must be non-negative integers")
        if seed in seed_sets[configuration_id]:
            raise ValueError(
                f"duplicate checkpoint for {configuration_id!r}, seed {seed}"
            )
        seed_sets[configuration_id].add(seed)
    common_seeds = set.intersection(*seed_sets.values()) if seed_sets else set()
    if len(common_seeds) < 2:
        raise ValueError("all configurations must have at least two paired seed checkpoints")
    expected_pairs = {
        (configuration_id, seed)
        for configuration_id in configuration_ids
        for seed in common_seeds
    }
    actual_pairs = {
        (checkpoint["configuration_id"], checkpoint["seed"])
        for checkpoint in checkpoints
    }
    if actual_pairs != expected_pairs:
        raise ValueError("checkpoint set must contain exactly the paired comparison runs")
    return sorted(common_seeds), list(configuration_ids)


def freeze_task81_oracle_comparison(
    *,
    source_freeze: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Write an immutable Task 81 freeze without reading test labels."""
    root_path = Path(root).resolve()
    source_path = Path(source_freeze)
    if not source_path.is_absolute():
        source_path = root_path / source_path
    source_path = source_path.resolve()
    source_manifest = _read_object(source_path)
    if source_manifest.get("schema_version") != 2 or source_manifest.get("status") != "frozen":
        raise ValueError("source freeze must be a frozen version-2 benchmark manifest")
    source_checksum_path = source_path.with_name("benchmark_freeze.sha256")
    expected_source_checksum = source_checksum_path.read_text(encoding="ascii").strip()
    if _sha256(source_path) != expected_source_checksum:
        raise ValueError("source benchmark freeze checksum mismatch")

    _verify_source_artifacts(source_manifest, root_path)
    seeds, configuration_ids = _validate_comparison_scope(source_manifest)
    benchmark = source_manifest.get("benchmark")
    if not isinstance(benchmark, Mapping):
        raise ValueError("source freeze is missing benchmark metadata")
    generator = benchmark.get("generator")
    if not isinstance(generator, Mapping):
        raise ValueError("source freeze is missing benchmark generator settings")
    max_hops = generator.get("max_hops")
    if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 1:
        raise ValueError("benchmark max_hops must be a positive integer")

    manifest = copy.deepcopy(dict(source_manifest))
    max_nodes = benchmark.get("entities")
    max_edges = benchmark.get("facts")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (max_nodes, max_edges)):
        raise ValueError("benchmark entity and fact counts must be positive integers")
    condition = {
        "condition_id": "oracle",
        "max_hops": max_hops,
        "max_nodes": max_nodes,
        "max_edges": max_edges,
        "retrieval_mode": "oracle",
    }
    manifest["retrieval"] = {
        **dict(source_manifest["retrieval"]),
        "conditions": [condition],
        "oracle_protocol": (
            "Include every declared gold supporting fact and accepted answer; "
            "oracle mode bypasses node and edge limits."
        ),
    }
    manifest["evaluation_protocol"] = {
        "split": "test",
        "retrieval_condition": "oracle",
        "models": "all frozen baseline, SELR, latent-step, and bottleneck configurations",
        "seeds": seeds,
        "retrieval_settings": condition,
        "candidate_policy": (
            "oracle retrieval candidate endpoints, capped only by the identical "
            "frozen model_config.answer_head.max_candidates"
        ),
        "prediction": "sigmoid >= 0.5; if none pass, select highest-scoring candidate",
        "answer_metrics": (
            "exact match and micro/macro precision, recall, and F1 per seed, "
            "with mean and sample standard deviation"
        ),
        "prediction_export": "one prediction JSON artifact per configuration and seed",
        "paired_comparison": "paired-seed statistics against the frozen baseline",
        "no_retuning": (
            "Do not alter checkpoints, seeds, candidates, model settings, or "
            "threshold after test evaluation begins."
        ),
    }
    manifest["task81_protocol"] = {
        "task_id": 81,
        "source_freeze": {
            "path": source_path.relative_to(root_path).as_posix(),
            "sha256": expected_source_checksum,
            "data_and_checkpoints_reverified": True,
            "source_code_hashes_refrozen": True,
        },
        "configuration_ids": configuration_ids,
        "seeds": seeds,
        "test_labels_read_before_freeze": False,
    }
    manifest["code"] = {
        **dict(source_manifest["code"]),
        "source_files": _source_hashes(root_path),
    }

    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = root_path / destination
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "benchmark_freeze.json"
    checksum_path = destination / "benchmark_freeze.sha256"
    if manifest_path.exists() or checksum_path.exists():
        raise FileExistsError(f"Task 81 freeze already exists in {destination}")
    encoded = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    with manifest_path.open("xb") as stream:
        stream.write(encoded)
    try:
        with checksum_path.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(hashlib.sha256(encoded).hexdigest() + "\n")
    except OSError:
        manifest_path.unlink()
        raise
    return manifest


def run_task81_oracle_comparison(
    *,
    freeze_manifest: str | Path,
    split_dir: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Evaluate every frozen configuration/seed with oracle retrieval."""
    root_path = Path(root).resolve()
    freeze_path = Path(freeze_manifest)
    if not freeze_path.is_absolute():
        freeze_path = root_path / freeze_path
    freeze_path = freeze_path.resolve()
    manifest = _read_object(freeze_path)
    protocol = manifest.get("task81_protocol")
    conditions = manifest.get("retrieval", {}).get("conditions")
    if (
        not isinstance(protocol, Mapping)
        or protocol.get("task_id") != 81
        or not isinstance(conditions, list)
        or len(conditions) != 1
        or conditions[0].get("retrieval_mode") != "oracle"
        or conditions[0].get("condition_id") != "oracle"
    ):
        raise ValueError("execution requires an immutable Task 81 oracle-only freeze")

    result = run_frozen_held_out_evaluation(
        freeze_manifest=freeze_path,
        split_dir=split_dir,
        output_dir=output_dir,
        root=root_path,
        bootstrap_resamples=bootstrap_resamples,
    )
    oracle_runs = result["conditions"]["oracle"]["run_reports"]
    for run in oracle_runs:
        diagnostics = run.get("oracle_retrieval_diagnostics", {})
        if (
            diagnostics.get("completeness_rate") != 1.0
            or diagnostics.get("candidate_recall") != 1.0
            or run["candidate_recall"]["candidate_recall"] != 1.0
        ):
            raise ValueError(
                f"oracle retrieval was incomplete for {run['configuration_id']} "
                f"seed {run['seed']}"
            )

    result_path = Path(output_dir)
    if not result_path.is_absolute():
        result_path = root_path / result_path
    evaluation_path = result_path / "held_out_evaluation.json"
    summary_path = result_path / "oracle_comparison.json"
    summary = {
        "schema_version": 1,
        "task_id": 81,
        "status": "complete",
        "retrieval_mode": "oracle",
        "benchmark": result["benchmark"],
        "test_example_count": result["test_example_count"],
        "configuration_ids": protocol["configuration_ids"],
        "seeds": protocol["seeds"],
        "freeze_manifest": {
            "path": freeze_path.relative_to(root_path).as_posix(),
            "sha256": _sha256(freeze_path),
        },
        "evaluation_report": {
            "path": evaluation_path.relative_to(root_path).as_posix(),
            "sha256": _sha256(evaluation_path),
        },
        "per_seed_metrics": {
            condition_id: {
                config_id: values["per_seed"]
                for config_id, values in configs.items()
            }
            for condition_id, configs in result["aggregate_statistics"].items()
        },
        "aggregate_statistics": result["aggregate_statistics"],
        "paired_seed_statistics": result["paired_seed_statistics"],
        "oracle_retrieval_diagnostics": {
            run["configuration_id"] + f"_seed_{run['seed']}": {
                "completeness_rate": run["oracle_retrieval_diagnostics"]["completeness_rate"],
                "candidate_recall": run["oracle_retrieval_diagnostics"]["candidate_recall"],
            }
            for run in oracle_runs
        },
        "prediction_artifacts": [
            run["prediction_artifact"] for run in oracle_runs
        ],
    }
    with summary_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--source-freeze",
        type=Path,
        default=Path("outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
    )
    parser.add_argument(
        "--freeze-dir",
        type=Path,
        default=Path("outputs/experiments/oracle_retrieval_comparison/v1"),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/oracle_retrieval_comparison"),
    )
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.freeze_only:
        result = freeze_task81_oracle_comparison(
            source_freeze=args.source_freeze,
            output_dir=args.freeze_dir,
            root=args.root,
        )
    else:
        result = run_task81_oracle_comparison(
            freeze_manifest=args.freeze_dir / "benchmark_freeze.json",
            split_dir=args.split_dir,
            output_dir=args.output_dir,
            root=args.root,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
