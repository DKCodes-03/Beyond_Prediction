"""Train paired latent-step variants and complete the Task 81 comparison."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

import torch

from src.evaluation.ablation_training import (
    _input_hashes,
    build_training_configurations,
    run_repeated_training,
)
from src.evaluation.freeze_benchmark import _sha256, verify_freeze
from src.evaluation.oracle_retrieval_comparison import (
    freeze_task81_oracle_comparison,
    run_task81_oracle_comparison,
)


_LATENT_STEPS = (1, 2, 4)
_EXPECTED_CONFIGURATIONS = {
    "matched_non_selr_baseline",
    "matched_selr",
    "selr_latent_steps_1",
    "selr_latent_steps_2",
    "selr_latent_steps_4",
    "selr_bottleneck_disabled",
}


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _read_array(path: Path, name: str) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value or any(
        not isinstance(record, dict) for record in value
    ):
        raise ValueError(f"{name} at {path} must be a non-empty array of objects")
    return value


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    windows_parts = PureWindowsPath(str(value)).parts
    return root.joinpath(*windows_parts).resolve()


def _artifact(path: Path, root: Path) -> dict[str, str]:
    resolved = path.resolve()
    return {
        "path": resolved.relative_to(root).as_posix(),
        "sha256": _sha256(resolved),
    }


def _write_immutable_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(encoded)
    checksum = hashlib.sha256(encoded).hexdigest()
    with path.with_suffix(path.suffix + ".sha256").open(
        "x", encoding="ascii", newline="\n"
    ) as stream:
        stream.write(checksum + "\n")
    return checksum


def build_task81_expanded_configurations(
    model_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Freeze the full paired comparison, including the 1/2/4-step variants."""
    configurations = build_training_configurations(
        model_config,
        latent_steps=_LATENT_STEPS,
    )
    identifiers = {item["configuration_id"] for item in configurations}
    if identifiers != _EXPECTED_CONFIGURATIONS:
        raise ValueError(
            "Task 81 configurations must include baseline, SELR, latent steps "
            "1/2/4, and the bottleneck ablation"
        )
    return configurations


def _validate_source_freeze(source_path: Path, root: Path) -> dict[str, Any]:
    manifest = _read_object(source_path)
    if manifest.get("schema_version") != 2 or manifest.get("status") != "frozen":
        raise ValueError("source benchmark must be a frozen version-2 manifest")
    checksum_path = source_path.with_name("benchmark_freeze.sha256")
    if _sha256(source_path) != checksum_path.read_text(encoding="ascii").strip():
        raise ValueError("source benchmark freeze checksum mismatch")
    artifacts = [
        *manifest.get("data_and_manifests", ()),
        *manifest.get("checkpoints", ()),
    ]
    for entry in artifacts:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("sha256"), str):
            raise ValueError("source benchmark contains an invalid artifact entry")
        artifact_path = _resolve_path(root, entry.get("path", ""))
        if not artifact_path.is_file() or _sha256(artifact_path) != entry["sha256"]:
            raise ValueError(f"source frozen artifact missing or changed: {artifact_path}")
    return manifest


def _validate_training_plan(
    plan_path: Path,
    plan: Mapping[str, Any],
    training: Mapping[str, Any],
    root: Path,
) -> None:
    checksum_path = plan_path.with_suffix(plan_path.suffix + ".sha256")
    if _sha256(plan_path) != checksum_path.read_text(encoding="ascii").strip():
        raise ValueError("Task 81 training plan checksum mismatch")
    if training.get("status") != "complete" or training.get("test_evaluation_performed") is not False:
        raise ValueError("Task 81 paired training must complete without test evaluation")
    if training.get("selected_configurations") != plan["configurations"]:
        raise ValueError("Task 81 training configurations differ from the frozen plan")
    if training.get("seeds") != plan["seeds"]:
        raise ValueError("Task 81 training seeds differ from the frozen plan")
    if training.get("input_sha256") != plan["input_sha256_canonical_json"]:
        raise ValueError("Task 81 training inputs differ from the frozen plan")
    runs = training.get("runs")
    expected = {
        (configuration["configuration_id"], seed)
        for configuration in plan["configurations"]
        for seed in plan["seeds"]
    }
    actual = {
        (run.get("configuration_id"), run.get("seed"))
        for run in runs or ()
        if isinstance(run, Mapping)
    }
    if actual != expected or len(runs or ()) != len(expected):
        raise ValueError("Task 81 training is missing or duplicates paired runs")
    for run in runs:
        if run.get("stop_reason") == "max_runtime":
            raise ValueError(
                f"Task 81 training exceeded its runtime budget for "
                f"{run['configuration_id']} seed {run['seed']}"
            )
        checkpoint_value = run.get("best_checkpoint")
        if not isinstance(checkpoint_value, str) or not checkpoint_value:
            raise ValueError("Task 81 run is missing its selected checkpoint")
        checkpoint_path = _resolve_path(root, checkpoint_value)
        if not checkpoint_path.is_file():
            raise ValueError(f"Task 81 checkpoint is missing: {checkpoint_path}")


def _build_checkpoint_source_manifest(
    *,
    source_manifest: Mapping[str, Any],
    training: Mapping[str, Any],
    training_plan_path: Path,
    training_manifest_path: Path,
    root: Path,
) -> dict[str, Any]:
    result = copy.deepcopy(dict(source_manifest))
    result["configurations"] = copy.deepcopy(training["selected_configurations"])
    result["training_config"] = copy.deepcopy(training["training_config"])
    result["model_config"] = copy.deepcopy(training["model_config"])
    result["checkpoints"] = []
    for run in training["runs"]:
        checkpoint_path = _resolve_path(root, run["best_checkpoint"])
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"invalid locally generated checkpoint: {checkpoint_path}")
        model_metadata = checkpoint.get("model_metadata")
        if not isinstance(model_metadata, Mapping):
            raise ValueError(f"checkpoint lacks model metadata: {checkpoint_path}")
        result["checkpoints"].append(
            {
                "configuration_id": run["configuration_id"],
                "seed": run["seed"],
                **_artifact(checkpoint_path, root),
                "epoch": checkpoint.get("epoch"),
                "global_step": checkpoint.get("global_step"),
                "validation_exact_match": run["best_validation_exact_match"],
                "model_metadata": dict(model_metadata),
            }
        )

    data_and_manifests = list(result["data_and_manifests"])
    data_and_manifests.extend(
        [
            _artifact(training_plan_path, root),
            _artifact(
                training_plan_path.with_suffix(
                    training_plan_path.suffix + ".sha256"
                ),
                root,
            ),
            _artifact(training_manifest_path, root),
        ]
    )
    result["data_and_manifests"] = data_and_manifests
    result["task81_expanded_training"] = {
        "training_plan": _artifact(training_plan_path, root),
        "training_manifest": _artifact(training_manifest_path, root),
        "paired_seed_policy": "identical seeds for all six configurations",
        "training_data": "train and validation only; test labels were not read",
    }
    return result


def run_task81_expanded_comparison(
    *,
    source_freeze: str | Path,
    split_dir: str | Path,
    experiment_dir: str | Path,
    root: str | Path = ".",
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Train and evaluate the fully paired six-configuration Task 81 protocol."""
    root_path = Path(root).resolve()
    source_path = _resolve_path(root_path, source_freeze)
    source_manifest = _validate_source_freeze(source_path, root_path)
    split_path = _resolve_path(root_path, split_dir)
    facts_path = split_path / "facts.json"
    train_path = split_path / "train.json"
    validation_path = split_path / "val.json"
    facts = _read_array(facts_path, "facts")
    train = _read_array(train_path, "training split")
    validation = _read_array(validation_path, "validation split")
    source_artifacts = {
        entry["path"].replace("\\", "/").rsplit("/", 1)[-1]: entry
        for entry in source_manifest["data_and_manifests"]
        if isinstance(entry, Mapping) and isinstance(entry.get("path"), str)
    }
    for path in (facts_path, train_path, validation_path):
        entry = source_artifacts.get(path.name)
        if entry is None or _sha256(path) != entry["sha256"]:
            raise ValueError(f"Task 81 training input is not in the source freeze: {path}")

    actual_input_hashes = _input_hashes(facts, train, validation)
    if actual_input_hashes != source_manifest.get("input_sha256_canonical_json"):
        raise ValueError("Task 81 facts/train/validation do not match frozen input hashes")
    configurations = build_task81_expanded_configurations(
        source_manifest["model_config"]
    )
    seeds = source_manifest["seeds"].get("training")
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise ValueError("source freeze must provide at least two paired training seeds")
    training_config = copy.deepcopy(source_manifest["training_config"])
    retrieval_config = copy.deepcopy(source_manifest["retrieval"]["base_settings"])

    experiment_path = _resolve_path(root_path, experiment_dir)
    plan_path = experiment_path / "training_plan.json"
    training_dir = experiment_path / "training"
    freeze_source_dir = experiment_path / "checkpoint_manifest"
    task81_freeze_dir = experiment_path / "freeze"
    evaluation_dir = experiment_path / "evaluation"
    if plan_path.exists():
        raise FileExistsError(
            f"Task 81 expanded experiment already exists: {experiment_path}"
        )
    plan = {
        "schema_version": 1,
        "task_id": 81,
        "status": "frozen_before_training",
        "source_freeze": {
            "path": source_path.relative_to(root_path).as_posix(),
            "sha256": _sha256(source_path),
        },
        "benchmark": source_manifest["benchmark"]["name"],
        "configurations": configurations,
        "seeds": seeds,
        "seed_policy": "paired",
        "training_config": training_config,
        "model_config": source_manifest["model_config"],
        "retrieval_config": retrieval_config,
        "input_sha256_canonical_json": actual_input_hashes,
        "training_inputs": [
            _artifact(path, root_path)
            for path in (facts_path, train_path, validation_path)
        ],
        "checkpoint_selection": {
            "split": "validation",
            "metric": "exact_match_accuracy",
        },
        "test_labels_read": False,
    }
    _write_immutable_json(plan_path, plan)

    training = run_repeated_training(
        facts=facts,
        train_records=train,
        validation_records=validation,
        selected_configurations=configurations,
        training_config=training_config,
        model_config=source_manifest["model_config"],
        retrieval_config=retrieval_config,
        output_dir=training_dir,
        seeds=seeds,
    )
    _validate_training_plan(
        plan_path,
        plan,
        training,
        root_path,
    )
    training_manifest_path = training_dir / "repeated_training.json"
    expanded_source = _build_checkpoint_source_manifest(
        source_manifest=source_manifest,
        training=training,
        training_plan_path=plan_path,
        training_manifest_path=training_manifest_path,
        root=root_path,
    )
    freeze_source_dir.mkdir(parents=True, exist_ok=True)
    expanded_source_path = freeze_source_dir / "benchmark_freeze.json"
    _write_immutable_json(expanded_source_path, expanded_source)
    # The source freeze format uses this fixed sibling checksum filename.
    generated_checksum = expanded_source_path.with_suffix(
        expanded_source_path.suffix + ".sha256"
    )
    expected_checksum = freeze_source_dir / "benchmark_freeze.sha256"
    generated_checksum.replace(expected_checksum)

    freeze_task81_oracle_comparison(
        source_freeze=expanded_source_path,
        output_dir=task81_freeze_dir,
        root=root_path,
    )
    verification = verify_freeze(
        task81_freeze_dir / "benchmark_freeze.json",
        root=root_path,
    )
    evaluation = run_task81_oracle_comparison(
        freeze_manifest=task81_freeze_dir / "benchmark_freeze.json",
        split_dir=split_path,
        output_dir=evaluation_dir,
        root=root_path,
        bootstrap_resamples=bootstrap_resamples,
    )
    return {
        "status": "complete",
        "task_id": 81,
        "training_plan": _artifact(plan_path, root_path),
        "training_manifest": _artifact(training_manifest_path, root_path),
        "freeze_manifest": _artifact(
            task81_freeze_dir / "benchmark_freeze.json",
            root_path,
        ),
        "freeze_verification": verification,
        "configuration_ids": [
            configuration["configuration_id"] for configuration in configurations
        ],
        "seeds": seeds,
        "training_run_count": len(training["runs"]),
        "evaluation": evaluation,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--source-freeze",
        type=Path,
        default=Path("outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("outputs/experiments/task64_hard_synthetic_splits"),
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("outputs/experiments/task81_oracle_expanded"),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args(argv)
    result = run_task81_expanded_comparison(
        source_freeze=args.source_freeze,
        split_dir=args.split_dir,
        experiment_dir=args.experiment_dir,
        root=args.root,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "evaluation"
            }
            | {
                "evaluation_report": result["evaluation"]["evaluation_report"],
                "aggregate_statistics": result["evaluation"]["aggregate_statistics"],
                "paired_seed_statistics": result["evaluation"]["paired_seed_statistics"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
