import hashlib
import json

import pytest

from src.evaluation.oracle_retrieval_comparison import (
    freeze_task81_oracle_comparison,
    run_task81_oracle_comparison,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source_freeze(tmp_path):
    root = tmp_path
    data = root / "splits" / "test.json"
    data_hash = _write_json(data, [{"qa_id": "held-out"}])
    checkpoint = root / "checkpoints" / "model.pt"
    checkpoint_hash = _write_json(checkpoint, {"checkpoint": "fixture"})
    (root / "src").mkdir()
    _write_json(root / "src" / "fixture.py", {"source": "frozen"})

    configurations = [
        {
            "configuration_id": "baseline",
            "ablation_type": "baseline",
            "model_variant": "baseline",
        },
        {
            "configuration_id": "selr",
            "ablation_type": "selr",
            "model_variant": "selr",
        },
        {
            "configuration_id": "latent",
            "ablation_type": "latent_steps",
            "model_variant": "selr",
        },
        {
            "configuration_id": "bottleneck",
            "ablation_type": "bottleneck",
            "model_variant": "selr",
        },
    ]
    manifest = {
        "schema_version": 2,
        "status": "frozen",
        "benchmark": {
            "name": "fixture",
            "generator": {"max_hops": 4},
            "entities": 10,
            "facts": 20,
        },
        "configurations": configurations,
        "checkpoints": [
            {
                "configuration_id": configuration["configuration_id"],
                "seed": seed,
                "path": "checkpoints/model.pt",
                "sha256": checkpoint_hash,
            }
            for configuration in configurations
            for seed in (17, 23)
        ],
        "data_and_manifests": [
            {"path": "splits/test.json", "sha256": data_hash}
        ],
        "retrieval": {"conditions": [{"condition_id": "constrained"}]},
        "code": {"workspace_head": "fixture", "source_files": []},
    }
    source = root / "source" / "benchmark_freeze.json"
    source_hash = _write_json(source, manifest)
    (source.parent / "benchmark_freeze.sha256").write_text(
        source_hash, encoding="ascii"
    )
    return root, source


def test_task81_freeze_pins_oracle_and_paired_variants(source_freeze):
    root, source = source_freeze

    manifest = freeze_task81_oracle_comparison(
        source_freeze=source,
        output_dir="task81/freeze",
        root=root,
    )

    assert manifest["retrieval"]["conditions"] == [
        {
            "condition_id": "oracle",
            "max_hops": 4,
            "max_nodes": 10,
            "max_edges": 20,
            "retrieval_mode": "oracle",
        }
    ]
    assert manifest["task81_protocol"]["seeds"] == [17, 23]
    assert manifest["task81_protocol"]["test_labels_read_before_freeze"] is False
    assert (
        root / "task81" / "freeze" / "benchmark_freeze.sha256"
    ).is_file()


def test_task81_freeze_rejects_changed_source_artifact(source_freeze):
    root, source = source_freeze
    (root / "checkpoints" / "model.pt").write_text("changed", encoding="utf-8")

    with pytest.raises(ValueError, match="source frozen artifact"):
        freeze_task81_oracle_comparison(
            source_freeze=source,
            output_dir="task81/freeze",
            root=root,
        )


def test_task81_execution_rejects_non_oracle_freeze(tmp_path):
    manifest_path = tmp_path / "freeze.json"
    _write_json(
        manifest_path,
        {
            "task81_protocol": {"task_id": 81},
            "retrieval": {
                "conditions": [
                    {"condition_id": "constrained", "retrieval_mode": "constrained"}
                ]
            },
        },
    )

    with pytest.raises(ValueError, match="oracle-only freeze"):
        run_task81_oracle_comparison(
            freeze_manifest=manifest_path,
            split_dir="unused",
            output_dir="unused",
            root=tmp_path,
        )
