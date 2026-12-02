import json
import hashlib

import pytest
from src.evaluation.graph_vs_natural_language import (
    _load_task87_freeze_manifest,
    build_task87_comparison_report,
    build_task87_natural_qa,
    run_task87_comparison,
)
from src.ingestion.natural_language_qa import PARAPHRASE_FAMILIES


def _qa():
    return [
        {
            "qa_id": "q1",
            "question": "Which entity follows r1 from s1?",
            "seed_entity_ids": ["s1"],
            "relation_sequence": ["r1"],
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2020-01-31",
            },
            "accepted_answer_ids": ["gold"],
        }
    ]


def _facts():
    return [
        {
            "fact_id": "f1",
            "subject_id": "s1",
            "relation_id": "r1",
            "object_id": "gold",
            "timestamp": "2020-01-01",
            "source_id": "source",
            "subject_label": "Alice",
            "relation_label": "consulted with",
            "object_label": "Bob",
        }
    ]


def _prediction(answer="gold"):
    return [
        {
            "qa_id": "q1",
            "model_variant": "baseline",
            "status": "ok",
            "predicted_answer_ids": [answer],
            "answer_scores": [{"answer_id": answer, "score": 0.9}],
        }
    ]


def _predictions():
    return {
        "baseline__seed_17": {
            "direct": _prediction(),
            "evidence_focused": _prediction("wrong"),
            "clue_style": _prediction(),
        }
    }


def test_task87_generates_labeled_natural_questions_without_changing_answers():
    generated = build_task87_natural_qa(_qa(), _facts())

    assert set(generated) == set(PARAPHRASE_FAMILIES)
    for family in PARAPHRASE_FAMILIES:
        record = generated[family][0]
        assert record["accepted_answer_ids"] == ["gold"]
        assert record["temporal_constraint"] == _qa()[0]["temporal_constraint"]
        assert "Alice" in record["question"]
        assert "consulted with" in record["question"]
        assert "r1" not in record["question"]


def test_task87_reports_paired_metrics_and_per_family_deltas():
    natural_qa = build_task87_natural_qa(_qa(), _facts())
    report = build_task87_comparison_report(
        _qa(),
        natural_qa,
        {"baseline__seed_17": _prediction()},
        _predictions(),
    )

    assert report["task_id"] == 87
    assert report["graph_derived_metrics"]["baseline__seed_17"][
        "exact_match_accuracy"
    ] == 1.0
    assert report["natural_language_metrics"]["baseline__seed_17"]["overall"][
        "example_count"
    ] == 3
    assert report["natural_language_metrics"]["baseline__seed_17"]["direct"][
        "micro_f1"
    ] == 1.0
    assert report["paired_delta"]["baseline__seed_17"]["evidence_focused"][
        "exact_match_accuracy"
    ] == -1.0


def test_task87_exports_predictions_and_report(tmp_path):
    natural_qa = build_task87_natural_qa(_qa(), _facts())
    report = run_task87_comparison(
        graph_qa_records=_qa(),
        natural_qa_by_family=natural_qa,
        graph_predictions_by_run={"baseline__seed_17": _prediction()},
        natural_predictions_by_run=_predictions(),
        output_dir=tmp_path,
    )

    json_path = tmp_path / "task87_graph_vs_natural_language.json"
    assert json_path.is_file()
    assert (tmp_path / "task87_graph_vs_natural_language.json.sha256").is_file()
    assert (tmp_path / "graph_derived_predictions" / "baseline__seed_17.json").is_file()
    assert (
        tmp_path
        / "natural_language_predictions"
        / "direct"
        / "baseline__seed_17.json"
    ).is_file()
    saved_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_report["task_id"] == 87
    assert report["markdown_path"].endswith("task87_graph_vs_natural_language.md")


def test_stale_manifest_sidecar_requires_opt_in_and_verified_checkpoints(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    manifest_path = tmp_path / "benchmark_freeze.json"
    manifest = {
        "schema_version": 2,
        "status": "frozen",
        "held_out_guardrails": {"test_evaluation_performed": False},
        "checkpoints": [
            {
                "configuration_id": "baseline",
                "seed": 17,
                "path": str(checkpoint),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_path.with_name("benchmark_freeze.sha256").write_text(
        "stale\n", encoding="ascii"
    )

    with pytest.raises(ValueError, match="checksum is missing or invalid"):
        _load_task87_freeze_manifest(
            manifest_path,
            root=tmp_path,
            output_dir=tmp_path / "task87",
            allow_stale_sidecar=False,
        )

    _, snapshot_path, hashes, provenance = _load_task87_freeze_manifest(
        manifest_path,
        root=tmp_path,
        output_dir=tmp_path / "task87",
        allow_stale_sidecar=True,
    )
    assert snapshot_path.is_file()
    assert (
        snapshot_path.with_name("benchmark_freeze.sha256").read_text(
            encoding="ascii"
        ).strip()
        == hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    )
    assert hashes == {
        "baseline__seed_17": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    }
    assert provenance["source_manifest_sidecar_verified"] is False
