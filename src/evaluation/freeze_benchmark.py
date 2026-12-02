"""Freeze and verify the pre-test hard-synthetic evaluation protocol."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any

import torch

from src.evaluation.ablation_training import _input_hashes
from src.utils.logging_utils import detect_code_revision


_SLICE_IDS = (
    "one_hop", "two_hop", "three_or_more_hops", "sparse_candidates",
    "dense_candidates", "early_cutoff", "middle_cutoff", "late_cutoff",
)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _read_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value or any(
        not isinstance(record, dict) for record in value
    ):
        raise ValueError(f"{path} must contain a non-empty array of objects")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_text(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def _artifact(path: Path, root: Path) -> dict[str, str]:
    return {"path": _path_text(path, root), "sha256": _sha256(path)}


def _training_path(value: str, root: Path) -> Path:
    # Task 66 paths were written by Windows and may be inspected on Linux.
    parts = PureWindowsPath(value).parts
    if PureWindowsPath(value).is_absolute():
        return Path(value)
    return root.joinpath(*parts)


def _slice_definitions(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    dates: set[str] = set()
    for record in records:
        constraint = record.get("temporal_constraint")
        if not isinstance(constraint, Mapping):
            raise ValueError("train/validation record lacks a temporal constraint")
        cutoff = constraint.get("cutoff_date")
        if not isinstance(cutoff, str):
            raise ValueError("train/validation record lacks a cutoff date")
        dates.add(cutoff)
    ordered = sorted(dates)
    if not ordered:
        raise ValueError("cannot freeze cutoff slices without training/validation dates")
    low = ordered[(len(ordered) + 2) // 3 - 1]
    high = ordered[(2 * len(ordered) + 2) // 3 - 1]
    return {
        "ids": list(_SLICE_IDS),
        "hop_count": {
            "field": "relation_sequence",
            "one_hop": "length == 1",
            "two_hop": "length == 2",
            "three_or_more_hops": "length >= 3",
        },
        "candidate_density": {
            "field": "accepted_answer_ids",
            "sparse_candidates": "length <= 2",
            "dense_candidates": "length > 2",
            "interpretation": "gold answer count proxy, not retrieved candidate count",
        },
        "temporal_cutoff": {
            "field": "temporal_constraint.cutoff_date",
            "early_cutoff": f"date <= {low}",
            "middle_cutoff": f"{low} < date <= {high}",
            "late_cutoff": f"date > {high}",
            "early_max_inclusive": low,
            "middle_max_inclusive": high,
            "boundary_source": (
                "distinct sorted train and validation cutoff dates; "
                "ceil(n/3) and ceil(2n/3), one-based"
            ),
        },
        "note": (
            "Task 65 definitions are used; Task 61's descriptive density "
            "threshold differs. Slices overlap across the three dimensions."
        ),
    }


def _source_artifacts(root: Path) -> list[dict[str, str]]:
    paths = sorted((root / "src").rglob("*.py"))
    paths += [root / "requirements.txt", root / "environment.yml"]
    if not paths or not all(path.is_file() for path in paths):
        raise ValueError("source tree or environment specification is missing")
    return [_artifact(path, root) for path in paths]


def _environment_spec() -> dict[str, Any]:
    packages = {}
    for name in ("torch", "numpy", "networkx", "pytest", "PyYAML"):
        packages[name] = importlib.metadata.version(name)
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
        "purpose": "freeze generation; Task 66 runtime was not recorded",
    }


def _validate_checkpoint(
    path: Path, run: Mapping[str, Any], config: Mapping[str, Any],
    training_config: Mapping[str, Any],
) -> dict[str, Any]:
    # Checkpoints are locally generated trusted artifacts, as in load_checkpoint.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or checkpoint.get("format_version") != 1:
        raise ValueError(f"invalid checkpoint format: {path}")
    model = checkpoint.get("model_metadata")
    saved_config = checkpoint.get("config")
    if not isinstance(model, Mapping) or not isinstance(saved_config, Mapping):
        raise ValueError(f"missing checkpoint metadata: {path}")
    if any(
        saved_config.get(key) != value
        for key, value in training_config.items()
        if key not in {"seed", "model_variant", "checkpoint_dir", "log_dir"}
    ):
        raise ValueError(f"checkpoint training config does not match manifest: {path}")
    expected_class = (
        "BaselineAnswerModel" if config["model_variant"] == "baseline"
        else "SELRAnswerModel"
    )
    if (
        checkpoint.get("seed") != run["seed"]
        or saved_config.get("seed") != run["seed"]
        or saved_config.get("model_variant") != config["model_variant"]
        or model.get("class") != expected_class
        or checkpoint.get("best_validation_exact_match")
        != run.get("best_validation_exact_match")
        or (
            config["model_variant"] == "selr"
            and model.get("max_steps") != config["max_steps"]
        )
        or (
            config["model_variant"] == "selr"
            and model.get("bottleneck_enabled", True) != config["bottleneck_enabled"]
        )
    ):
        raise ValueError(f"checkpoint metadata does not match run: {path}")
    score = checkpoint["best_validation_exact_match"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"invalid checkpoint validation score: {path}")
    if not isinstance(checkpoint.get("model_state_dict"), Mapping):
        raise ValueError(f"checkpoint has no model state: {path}")
    history = run.get("history")
    if not isinstance(history, list):
        raise ValueError(f"checkpoint run has no validation history: {path}")
    validated = [
        row for row in history
        if isinstance(row, Mapping) and isinstance(row.get("validation"), Mapping)
    ]
    if not validated:
        raise ValueError(f"checkpoint run has no validation results: {path}")
    best = max(
        validated, key=lambda row: row["validation"]["exact_match_accuracy"]
    )
    if (
        best["validation"]["exact_match_accuracy"] != score
        or best["epoch"] != checkpoint.get("epoch")
        or best["global_step"] != checkpoint.get("global_step")
    ):
        raise ValueError(f"checkpoint does not match the first best validation epoch: {path}")
    return {
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "validation_exact_match": score,
        "model_metadata": dict(model),
    }


def freeze_benchmark(
    *,
    repeated_training_manifest: str | Path,
    split_manifest: str | Path,
    pilot_manifest: str | Path,
    output_dir: str | Path,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Validate training provenance and write one non-overwritable freeze."""
    root_path = Path(root).resolve()
    training_path, splits_path, pilot_path = (
        Path(repeated_training_manifest), Path(split_manifest), Path(pilot_manifest)
    )
    training, splits, pilot = (
        _read_object(training_path), _read_object(splits_path), _read_object(pilot_path)
    )
    if training.get("status") != "complete" or pilot.get("status") != "complete":
        raise ValueError("pilot and repeated training must be complete")
    if training.get("test_evaluation_performed") is not False or pilot.get("test_evaluation_performed") is not False:
        raise ValueError("pilot and training must not perform test evaluation")
    if training.get("checkpoint_selection") != {
        "split": "validation", "metric": "exact_match_accuracy"
    } or pilot.get("selection", {}).get("split") != "validation" or pilot.get("selection", {}).get("metric") != "exact_match_accuracy":
        raise ValueError("checkpoint and pilot selection must use validation exact match")
    if (
        splits.get("status") != "prepared"
        or splits.get("disjoint") is not True
        or splits.get("test_reserved_for_final_evaluation") is not True
        or splits.get("pilot_test_overlap_excluded") is not True
    ):
        raise ValueError("benchmark must be disjoint, overlap-excluded, and test-reserved")

    split_dir = splits_path.parent
    artifacts_path = split_dir / "task64_artifacts.json"
    artifact_manifest = _read_object(artifacts_path)
    recorded = artifact_manifest.get("artifacts")
    if not isinstance(recorded, Mapping):
        raise ValueError("Task 64 artifact hashes are missing")
    data_names = ("facts.json", "qa_records.json", "train.json", "val.json", "test.json")
    for path in [splits_path, *(split_dir / name for name in data_names)]:
        entry = recorded.get(path.name)
        if not isinstance(entry, Mapping) or _sha256(path) != entry.get("sha256"):
            raise ValueError(f"Task 64 artifact checksum mismatch: {path}")

    facts = _read_array(split_dir / "facts.json")
    train = _read_array(split_dir / "train.json")
    validation = _read_array(split_dir / "val.json")
    counts = splits.get("split_counts")
    if (
        not isinstance(counts, Mapping)
        or counts.get("train") != len(train)
        or counts.get("validation") != len(validation)
        or not isinstance(counts.get("test"), int)
        or counts["test"] <= 0
        or artifact_manifest.get("fact_count") != len(facts)
        or artifact_manifest.get("qa_count") != sum(counts.values())
        or artifact_manifest.get("benchmark") != splits.get("benchmark")
    ):
        raise ValueError("Task 64 artifact counts or benchmark do not match")
    for name, records in (("train", train), ("validation", validation)):
        if any(record.get("split") != name for record in records):
            raise ValueError(f"unexpected record split in {name}")
    input_hashes = _input_hashes(facts, train, validation)
    if training.get("input_sha256") != input_hashes or pilot.get("input_sha256") != input_hashes:
        raise ValueError("Task 65/66 inputs do not match the benchmark artifacts")

    configurations = training.get("selected_configurations")
    runs = training.get("runs")
    seeds = training.get("seeds")
    if (
        not isinstance(configurations, list) or not configurations
        or configurations != pilot.get("selected_configurations")
        or not isinstance(seeds, list) or len(seeds) < 2
        or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or not isinstance(runs, list)
        or training.get("seed_policy") != "paired"
    ):
        raise ValueError("invalid or unmatched selected configurations and paired seeds")
    by_id: dict[str, dict[str, Any]] = {}
    for config in configurations:
        if not isinstance(config, dict):
            raise ValueError("selected configurations must be objects")
        identifier = config.get("configuration_id")
        if not isinstance(identifier, str) or not identifier or identifier in by_id:
            raise ValueError("configuration identifiers must be unique non-empty strings")
        if config.get("model_variant") not in ("baseline", "selr"):
            raise ValueError(f"invalid model variant: {identifier}")
        by_id[identifier] = config
    if {config.get("ablation_type") for config in configurations} != {
        "baseline", "selr", "latent_steps", "bottleneck"
    }:
        raise ValueError("baseline, SELR, latent-step and bottleneck variants are required")
    pairs = {(identifier, seed) for identifier in by_id for seed in seeds}
    checkpoints = []
    seen: set[tuple[str, int]] = set()
    for run in runs:
        if not isinstance(run, Mapping):
            raise ValueError("training runs must be objects")
        pair = (run.get("configuration_id"), run.get("seed"))
        if pair not in pairs or pair in seen:
            raise ValueError(f"unexpected or duplicate training run: {pair}")
        config = by_id[pair[0]]
        for key in ("model_variant", "ablation_type", "max_steps", "bottleneck_enabled"):
            if run.get(key) != config.get(key):
                raise ValueError(f"training run configuration mismatch: {pair}")
        checkpoint_value = run.get("best_checkpoint")
        if not isinstance(checkpoint_value, str) or not checkpoint_value:
            raise ValueError(f"missing checkpoint for {pair}")
        path = _training_path(checkpoint_value, root_path)
        metadata = _validate_checkpoint(path, run, config, training["training_config"])
        checkpoints.append({
            "configuration_id": pair[0], "seed": pair[1],
            **_artifact(path, root_path), **metadata,
        })
        seen.add(pair)
    if seen != pairs:
        raise ValueError("one or more paired checkpoints are missing")

    difficulty = pilot.get("difficulty")
    if not isinstance(difficulty, Mapping) or difficulty.get("difficulty_slice_ids") != list(_SLICE_IDS):
        raise ValueError("Task 65 difficulty slices do not match the frozen protocol")
    budgets = difficulty.get("matched_retrieval_conditions")
    if not isinstance(budgets, list) or {
        item.get("condition_id") for item in budgets if isinstance(item, Mapping)
    } != {"unlimited", "node_limited", "edge_limited"} or len(budgets) != 3:
        raise ValueError("Task 65 retrieval budgets are incomplete")
    for item in budgets:
        if any(isinstance(item.get(k), bool) or not isinstance(item.get(k), int) or item[k] < 1 for k in ("max_hops", "max_nodes", "max_edges")):
            raise ValueError("invalid retrieval budget")
    nodes = {fact[key] for fact in facts for key in ("subject_id", "object_id")}
    full_retrieval = {
        "condition_id": "full_graph", "max_hops": artifact_manifest["generator"]["max_hops"],
        "max_nodes": len(nodes), "max_edges": len(facts),
    }
    if full_retrieval["max_hops"] > 8:
        raise ValueError("benchmark exceeds retriever hop limit")

    source_files = _source_artifacts(root_path)
    revision = detect_code_revision(root_path)
    if revision == "unknown":
        raise ValueError("cannot identify workspace Git revision")
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root_path, check=True,
        capture_output=True, text=True,
    ).stdout
    training_revision = training.get("code_revision")
    if not isinstance(training_revision, str) or not training_revision:
        raise ValueError("Task 66 code revision is missing")
    subprocess.run(
        ["git", "cat-file", "-e", f"{training_revision}^{{commit}}"],
        cwd=root_path, check=True, capture_output=True,
    )
    revision_check = subprocess.run(
        ["git", "cat-file", "-e", f"{training_revision}:src/evaluation/ablation_training.py"],
        cwd=root_path, capture_output=True,
    )

    all_artifact_paths = [
        splits_path, artifacts_path, pilot_path, training_path,
        *(split_dir / name for name in data_names),
    ]
    manifest = {
        "schema_version": 2,
        "status": "frozen",
        "benchmark": {
            "name": splits["benchmark"], "generator": artifact_manifest["generator"],
            "facts": len(facts), "entities": len(nodes), "qa_count": artifact_manifest["qa_count"],
            "split_counts": dict(counts), "split_seed": splits["seed"],
            "split_fractions": splits["fractions"], "evidence": "closed graph; inclusive on-or-before cutoff",
            "answer_policy": "all unique reachable endpoints",
            "other_benchmarks": "Task 62 scale samples are excluded: no Task 64 splits or Task 66 checkpoints",
        },
        "difficulty_slices": _slice_definitions([*train, *validation]),
        "retrieval": {
            "base_settings": training["retrieval_config"],
            "conditions": [full_retrieval, *budgets],
            "full_graph_bounds": "all graph entities and facts; limits cannot truncate this graph",
            "unlimited_note": "Task 65 condition name 'unlimited' is bounded and is not full-graph retrieval",
        },
        "configurations": configurations,
        "checkpoints": checkpoints,
        "training_config": training["training_config"],
        "model_config": training["model_config"],
        "selection": {
            "checkpoint": training["checkpoint_selection"], "pilot": pilot["selection"],
            "test_evaluation_performed": False,
        },
        "evaluation_protocol": {
            "split": "test", "models": "all paired configuration/seed checkpoints",
            "conditions": [full_retrieval["condition_id"], *(item["condition_id"] for item in budgets)],
            "candidate_policy": "retrieved final-hop entities; maximum from frozen model_config",
            "prediction": "sigmoid >= 0.5; if none pass, select highest-scoring candidate",
            "missing_candidates": "record an empty failed prediction; include in metric denominators",
            "candidate_misses": (
                "score available retrieved candidates even when gold answers are missing; "
                "EncodedQADataset currently rejects these cases and is not the final evaluator"
            ),
            "answer_metrics": "exact set match and micro/macro precision, recall and F1 using compute_answer_metrics",
            "candidate_recall": "sum of retrieved gold endpoints divided by total gold endpoints",
            "supporting_evidence_coverage": "fraction of gold endpoints with at least one complete valid path in retrieved facts",
            "report": "per-seed metrics, mean and sample standard deviation; paired model differences",
            "confidence_interval": {
                "method": "paired-seed percentile bootstrap", "level": 0.95,
                "resamples": 10000, "seed": 67,
                "unit": "paired training seed; resample the same indices for all configurations",
                "limitation": "three seeds yield coarse, exploratory intervals; not a population guarantee",
            },
            "slices": "report each frozen slice and its denominator; empty slices are undefined",
            "no_retuning": "do not change checkpoints, thresholds, budgets or slices after test inspection",
        },
        "seeds": {"training": seeds, "pilot": pilot["pilot_seed"], "split": splits["seed"], "generator": artifact_manifest["generator"]["seed"]},
        "data_and_manifests": [_artifact(path, root_path) for path in all_artifact_paths],
        "input_sha256_canonical_json": input_hashes,
        "code": {
            "workspace_head": revision,
            "worktree_dirty": bool(status.strip()),
            "source_files": source_files,
            "task66_recorded_revision": training_revision,
            "task66_script_in_recorded_revision": revision_check.returncode == 0,
            "provenance_limitation": (
                "Task 66 recorded HEAD only; when the training script is absent at that "
                "revision, its exact historical source tree cannot be established. Current "
                "source hashes identify the freeze workspace, not necessarily training code."
            ),
        },
        "environment": _environment_spec(),
        "held_out_guardrails": {
            "test_labels_parsed": False,
            "test_file_read_only_for_sha256": True,
            "test_evaluation_performed": False,
        },
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "benchmark_freeze.json"
    checksum_path = destination / "benchmark_freeze.sha256"
    if manifest_path.exists() or checksum_path.exists():
        raise FileExistsError(f"freeze already exists in {destination}; choose a new directory")
    contents = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with manifest_path.open("xb") as stream:
        stream.write(contents)
    try:
        with checksum_path.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(hashlib.sha256(contents).hexdigest() + "\n")
    except OSError:
        manifest_path.unlink()
        raise
    return manifest


def verify_freeze(manifest_path: str | Path, *, root: str | Path = ".") -> dict[str, Any]:
    """Verify the manifest checksum and every frozen artifact without parsing test labels."""
    path = Path(manifest_path)
    checksum_path = path.with_name("benchmark_freeze.sha256")
    expected = checksum_path.read_text(encoding="ascii").strip()
    if _sha256(path) != expected:
        raise ValueError("freeze manifest checksum mismatch")
    manifest = _read_object(path)
    if manifest.get("schema_version") != 2 or manifest.get("status") != "frozen":
        raise ValueError("unsupported or incomplete freeze manifest")
    root_path = Path(root).resolve()
    entries = [
        *manifest["data_and_manifests"],
        *manifest["checkpoints"],
        *manifest["code"]["source_files"],
    ]
    for entry in entries:
        artifact = root_path / entry["path"]
        if not artifact.is_file() or _sha256(artifact) != entry["sha256"]:
            raise ValueError(f"frozen artifact missing or changed: {artifact}")
    return {"status": "verified", "artifact_count": len(entries), "manifest_sha256": expected}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeated-training", type=Path, default=Path("outputs/experiments/task66_repeated_training/repeated_training.json"))
    parser.add_argument("--split-manifest", type=Path, default=Path("outputs/experiments/task64_hard_synthetic_splits/benchmark_splits_manifest.json"))
    parser.add_argument("--pilot-results", type=Path, default=Path("outputs/experiments/task65_hard_synthetic_pilot/pilot_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/task67_benchmark_freeze/v1"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--verify", type=Path, help="Verify an existing freeze instead of creating one")
    args = parser.parse_args(argv)
    result = (
        verify_freeze(args.verify, root=args.root)
        if args.verify else
        freeze_benchmark(
            repeated_training_manifest=args.repeated_training,
            split_manifest=args.split_manifest,
            pilot_manifest=args.pilot_results,
            output_dir=args.output_dir,
            root=args.root,
        )
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
