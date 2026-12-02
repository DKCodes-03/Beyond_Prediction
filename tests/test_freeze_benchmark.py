import hashlib
import json
from pathlib import Path

import pytest
import torch

from src.evaluation.ablation_training import _input_hashes
from src.evaluation.freeze_benchmark import freeze_benchmark, verify_freeze


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def inputs(tmp_path):
    split_dir = tmp_path / "splits"
    facts = [{"subject_id": "a", "object_id": "b"}]
    train = [{"split": "train", "temporal_constraint": {"cutoff_date": "2014-01-01"}}]
    validation = [{"split": "validation", "temporal_constraint": {"cutoff_date": "2014-01-03"}}]
    for name, value in (
        ("facts.json", facts), ("qa_records.json", [{}]),
        ("train.json", train), ("val.json", validation),
    ):
        _write(split_dir / name, value)
    (split_dir / "test.json").write_text("held-out bytes", encoding="utf-8")
    split_path = split_dir / "benchmark_splits_manifest.json"
    _write(split_path, {
        "benchmark": "fixture", "status": "prepared", "disjoint": True,
        "test_reserved_for_final_evaluation": True, "pilot_test_overlap_excluded": True,
        "split_counts": {"train": 1, "validation": 1, "test": 1},
        "seed": 64, "fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
    })
    _write(split_dir / "task64_artifacts.json", {
        "benchmark": "fixture", "fact_count": 1, "qa_count": 3,
        "generator": {"seed": 61, "max_hops": 4},
        "artifacts": {
            name: {"sha256": _hash(split_dir / name)}
            for name in (
                "facts.json", "qa_records.json", "train.json", "val.json", "test.json",
                "benchmark_splits_manifest.json",
            )
        },
    })
    configurations = [
        {"configuration_id": "baseline", "model_variant": "baseline", "ablation_type": "baseline", "max_steps": None, "bottleneck_enabled": False},
        {"configuration_id": "selr", "model_variant": "selr", "ablation_type": "selr", "max_steps": 3, "bottleneck_enabled": True},
        {"configuration_id": "step1", "model_variant": "selr", "ablation_type": "latent_steps", "max_steps": 1, "bottleneck_enabled": True},
        {"configuration_id": "no_bottleneck", "model_variant": "selr", "ablation_type": "bottleneck", "max_steps": 3, "bottleneck_enabled": False},
    ]
    runs = []
    for config in configurations:
        for seed in (17, 23):
            checkpoint = tmp_path / "checkpoints" / f"{config['configuration_id']}_{seed}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            metadata = {
                "class": "BaselineAnswerModel" if config["model_variant"] == "baseline" else "SELRAnswerModel",
            }
            if config["model_variant"] == "selr":
                metadata["max_steps"] = config["max_steps"]
                metadata["bottleneck_enabled"] = config["bottleneck_enabled"]
            torch.save({
                "format_version": 1, "seed": seed, "epoch": 1, "global_step": 1,
                "model_metadata": metadata, "model_state_dict": {},
                "config": {"seed": seed, "model_variant": config["model_variant"]},
                "best_validation_exact_match": 1.0,
            }, checkpoint)
            runs.append({**config, "seed": seed, "best_checkpoint": str(checkpoint),
                         "best_validation_exact_match": 1.0,
                         "history": [{"epoch": 1, "global_step": 1,
                                      "validation": {"exact_match_accuracy": 1.0}}]})
    hashes = _input_hashes(facts, train, validation)
    training_path = tmp_path / "repeated_training.json"
    _write(training_path, {
        "status": "complete", "test_evaluation_performed": False,
        "checkpoint_selection": {"split": "validation", "metric": "exact_match_accuracy"},
        "selected_configurations": configurations, "runs": runs, "seeds": [17, 23],
        "seed_policy": "paired", "input_sha256": hashes,
        "code_revision": "55556058c35251895bcf5cd769576f7e394d4733",
        "training_config": {}, "model_config": {}, "retrieval_config": {},
    })
    pilot_path = tmp_path / "pilot.json"
    _write(pilot_path, {
        "status": "complete", "test_evaluation_performed": False,
        "selection": {"split": "validation", "metric": "exact_match_accuracy"}, "selected_configurations": configurations,
        "input_sha256": hashes, "pilot_seed": 61,
        "difficulty": {
            "difficulty_slice_ids": [
                "one_hop", "two_hop", "three_or_more_hops", "sparse_candidates",
                "dense_candidates", "early_cutoff", "middle_cutoff", "late_cutoff",
            ],
            "matched_retrieval_conditions": [
                {"condition_id": name, "max_hops": 4, "max_nodes": 32, "max_edges": 512}
                for name in ("unlimited", "node_limited", "edge_limited")
            ],
        },
    })
    return {
        "repeated_training_manifest": training_path,
        "split_manifest": split_path,
        "pilot_manifest": pilot_path,
        "output_dir": tmp_path / "freeze",
    }


def test_freeze_is_verifiable_and_refuses_overwrite(inputs):
    result = freeze_benchmark(**inputs)
    path = inputs["output_dir"] / "benchmark_freeze.json"
    assert verify_freeze(path)["status"] == "verified"
    assert len(result["checkpoints"]) == 8
    assert result["difficulty_slices"]["temporal_cutoff"]["early_max_inclusive"] == "2014-01-01"
    assert result["difficulty_slices"]["candidate_density"]["sparse_candidates"] == "length <= 2"
    assert result["retrieval"]["conditions"][0] == {
        "condition_id": "full_graph", "max_hops": 4, "max_nodes": 2, "max_edges": 1,
    }
    assert result["held_out_guardrails"]["test_labels_parsed"] is False
    original = path.read_bytes()
    with pytest.raises(FileExistsError, match="freeze already exists"):
        freeze_benchmark(**inputs)
    assert path.read_bytes() == original


@pytest.mark.parametrize("filename", ["train.json", "test.json"])
def test_freeze_rejects_changed_benchmark_input(inputs, filename):
    (inputs["split_manifest"].parent / filename).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        freeze_benchmark(**inputs)


def test_freeze_rejects_checkpoint_metadata_mismatch(inputs):
    training_path = inputs["repeated_training_manifest"]
    training = json.loads(training_path.read_text(encoding="utf-8"))
    checkpoint_path = Path(training["runs"][0]["best_checkpoint"])
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    checkpoint["seed"] = 99
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="checkpoint metadata does not match"):
        freeze_benchmark(**inputs)


def test_verify_rejects_tampered_checkpoint_and_manifest(inputs):
    freeze_benchmark(**inputs)
    path = inputs["output_dir"] / "benchmark_freeze.json"
    training = json.loads(inputs["repeated_training_manifest"].read_text(encoding="utf-8"))
    Path(training["runs"][0]["best_checkpoint"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen artifact missing or changed"):
        verify_freeze(path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest checksum mismatch"):
        verify_freeze(path)
