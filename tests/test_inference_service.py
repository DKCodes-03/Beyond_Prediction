import json

import pytest

from src.inference.service import InferenceService, InferenceServiceError, create_app


@pytest.fixture
def inference_root(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "splits").mkdir(parents=True)
    fixture = json.loads(
        open(
            "tests/fixtures/temporal_fixture.json",
            "r",
            encoding="utf-8",
        ).read()
    )
    (tmp_path / "data" / "processed" / "facts.json").write_text(
        json.dumps(fixture["facts"]),
        encoding="utf-8",
    )
    (tmp_path / "data" / "splits" / "test.json").write_text(
        json.dumps(
            [
                {
                    "qa_id": "fixture_query",
                    "split": "test",
                    "question": "Which entity follows relation_1 then relation_2?",
                    "seed_entity_ids": ["entity_a"],
                    "relation_sequence": ["relation_1", "relation_2"],
                    "temporal_constraint": {"cutoff_date": "2014-01-02"},
                    "accepted_answer_ids": ["entity_c"],
                }
            ]
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "trusted.pt"
    try:
        import torch
    except ImportError:
        checkpoint.write_bytes(b"trusted-test-checkpoint")
    else:
        torch.save(
            {
                "format_version": 1,
                "model_metadata": {
                    "class": "BaselineAnswerModel",
                    "encoder_dim": 8,
                    "hidden_dim": 8,
                },
            },
            checkpoint,
        )
    return tmp_path, fixture


def test_inference_service_resolves_cutoff_and_retrieves_evidence(
    inference_root,
    monkeypatch,
):
    root, fixture = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "baseline_v1": {
                "path": "trusted.pt",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
                "model_variant": "baseline",
                "seed": 17,
            }
        },
    )
    def fake_run_checkpoint(*args, **kwargs):
        del args, kwargs
        return {
            "answer": ["entity_c"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "entity_c", "score": 0.75}],
            "explanation": None,
            "explanation_status": "unavailable",
        }

    monkeypatch.setattr(service, "_run_checkpoint", fake_run_checkpoint)

    result = service.query(
        {
            "question": "Which entity follows relation_1 then relation_2?",
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "baseline_v1",
            "seed_entity_ids": ["entity_a"],
            "relation_sequence": ["relation_1", "relation_2"],
            "temporal_cutoff": "2014-01-02",
            "qa_record_id": "fixture_query",
        }
    )

    assert result["status"] == "success"
    assert result["answer"] == ["entity_c"]
    assert result["answer_status"] == "available"
    assert result["query"]["model_variant"] == "baseline"
    assert result["explanation_status"] == "unavailable"
    assert result["cutoff_resolution"]["cutoff"] == "2014-01-02"
    assert result["diagnostics"]["retrieval_status"] == "ok"
    assert result["diagnostics"]["candidate_count"] >= 1
    assert result["diagnostics"]["candidate_recall"] == 1.0
    assert result["diagnostics"]["ground_truth_available"] is True
    assert result["diagnostics"]["answer_correct"] is True
    assert result["diagnostics"]["failure_status"] == "success"
    assert any(
        relation["object_id"] == "entity_c"
        for relation in result["timestamped_relations"]
    )
    assert all(
        relation["timestamp"] <= "2014-01-02"
        for relation in result["timestamped_relations"]
    )


def test_inference_service_classifies_retrieval_and_reasoning_failures(
    inference_root,
    monkeypatch,
):
    root, _ = inference_root
    checkpoint = {
        "baseline_v1": {
            "path": "trusted.pt",
            "dataset_ids": ["ICEWS14"],
            "graph_versions": ["icews14-processed-v1"],
            "model_variant": "baseline",
            "seed": 17,
        }
    }

    service = InferenceService(root, trusted_checkpoints=checkpoint)
    missing_result = service.query(
        {
            "question": "Missing seed query",
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "baseline_v1",
            "seed_entity_ids": ["missing_entity"],
            "relation_sequence": ["relation_1"],
            "temporal_cutoff": "2014-01-02",
        }
    )
    assert missing_result["diagnostics"]["retrieval_status"] == "missing_entity"
    assert missing_result["diagnostics"]["failure_status"] == "retrieval_failure"

    def wrong_answer(*args, **kwargs):
        del args, kwargs
        return {
            "answer": ["wrong_entity"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "wrong_entity", "score": 0.75}],
            "explanation": None,
            "explanation_status": "unavailable",
        }

    monkeypatch.setattr(service, "_run_checkpoint", wrong_answer)
    wrong_result = service.query(
        {
            "question": "Which entity follows relation_1 then relation_2?",
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "baseline_v1",
            "qa_record_id": "fixture_query",
            "temporal_cutoff": "2014-01-02",
        }
    )
    assert wrong_result["diagnostics"]["candidate_recall"] == 1.0
    assert wrong_result["diagnostics"]["answer_correct"] is False
    assert wrong_result["diagnostics"]["failure_status"] == "reasoning_failure"


def test_temporal_paths_distinguish_verified_distractor_and_graph_derived():
    relations = [
        {
            "fact_id": "f1",
            "subject_id": "a",
            "relation_id": "r1",
            "object_id": "b",
            "timestamp": "2014-01-01",
            "source_id": "source",
        },
        {
            "fact_id": "f2",
            "subject_id": "b",
            "relation_id": "r2",
            "object_id": "wrong",
            "timestamp": "2014-01-02",
            "source_id": "source",
        },
    ]
    paths = InferenceService._paths(
        relations,
        record={
            "supporting_path_fact_ids": ["f1"],
            "distractor_paths": [{"path_fact_ids": ["f2"]}],
        },
    )

    assert [path["support_status"] for path in paths] == [
        "verified_answer_supporting",
        "distractor",
    ]
    assert all(path["observed_latent_reasoning"] is False for path in paths)
    assert paths[0]["edges"][0]["timestamp"] == "2014-01-01"


def test_inference_service_uses_qa_record_cutoff_and_rejects_missing_cutoff(
    inference_root,
    monkeypatch,
):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "baseline_v1": {
                "path": "trusted.pt",
                "model_variant": "baseline",
                "seed": 17,
            }
        },
    )
    def fake_run_checkpoint(*args, **kwargs):
        del args, kwargs
        return {
            "answer": ["entity_c"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "entity_c", "score": 0.75}],
            "explanation": None,
            "explanation_status": "unavailable",
        }

    monkeypatch.setattr(service, "_run_checkpoint", fake_run_checkpoint)

    result = service.query(
        {
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "baseline_v1",
            "qa_record_id": "fixture_query",
        }
    )
    assert result["cutoff_resolution"]["source"] == "qa_record"
    assert result["cutoff_resolution"]["cutoff"] == "2014-01-02"

    with pytest.raises(InferenceServiceError) as exc:
        service.query(
            {
                "dataset_id": "ICEWS14",
                "graph_version": "icews14-processed-v1",
                "checkpoint_id": "baseline_v1",
                "seed_entity_ids": ["entity_a"],
                "relation_sequence": ["relation_1"],
            }
        )
    assert exc.value.code == "CUTOFF_REQUIRED"
    assert exc.value.status_code == 422


def test_inference_service_rejects_incompatible_checkpoint(inference_root):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "other": {
                "path": "trusted.pt",
                "dataset_ids": ["OTHER"],
                "graph_versions": ["other-v1"],
            }
        },
    )
    with pytest.raises(InferenceServiceError) as exc:
        service.query(
            {
                "dataset_id": "ICEWS14",
                "graph_version": "icews14-processed-v1",
                "checkpoint_id": "other",
                "qa_record_id": "fixture_query",
            }
        )
    assert exc.value.code == "CHECKPOINT_INCOMPATIBLE"


def test_inference_service_does_not_accept_arbitrary_checkpoint_paths(
    inference_root,
):
    root, _ = inference_root
    service = InferenceService(root)
    with pytest.raises(InferenceServiceError) as exc:
        service.query(
            {
                "dataset_id": "ICEWS14",
                "graph_version": "icews14-processed-v1",
                "checkpoint_id": "../untrusted.pt",
                "qa_record_id": "fixture_query",
            }
        )
    assert exc.value.code == "CHECKPOINT_NOT_FOUND"


def test_inference_service_compares_two_checkpoints_under_one_query(
    inference_root,
    monkeypatch,
):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "baseline_v1": {
                "path": "trusted.pt",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
                "model_variant": "baseline",
                "seed": 17,
            },
            "selr_v1": {
                "path": "trusted.pt",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
                "model_variant": "selr",
                "seed": 17,
            },
        },
    )

    def fake_run_checkpoint(checkpoint, **kwargs):
        del kwargs
        model_variant = checkpoint.get("model_variant")
        if model_variant == "selr":
            return {
                "answer": ["entity_c"],
                "answer_status": "available",
                "answer_scores": [{"answer_id": "entity_c", "score": 0.75}],
                "explanation": {"text": "Entity A leads to entity C."},
                "explanation_status": "available",
            }
        return {
            "answer": ["entity_b"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "entity_b", "score": 0.75}],
            "explanation": None,
            "explanation_status": "answer_only",
        }

    monkeypatch.setattr(service, "_run_checkpoint", fake_run_checkpoint)
    result = service.compare(
        {
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_ids": ["baseline_v1", "selr_v1"],
            "qa_record_id": "fixture_query",
        }
    )
    assert result["comparison_status"] == "compatible"
    assert result["answer_difference"] is True
    assert result["explanation_difference"] is True
    assert result["shared_settings_match"] is True
    assert result["shared"]["cutoff"] == "2014-01-02"
    assert result["shared"]["dataset_id"] == "ICEWS14"
    assert result["baseline"]["explanation_status"] == "answer_only"
    assert result["selr"]["explanation_status"] == "available"
    assert (
        result["baseline"]["cutoff_resolution"]["cutoff"]
        == result["selr"]["cutoff_resolution"]["cutoff"]
    )


def test_inference_service_rejects_wrong_comparison_variant_roles(inference_root):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "first": {
                "path": "trusted.pt",
                "model_variant": "selr",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
            },
            "second": {
                "path": "trusted.pt",
                "model_variant": "baseline",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
            },
        },
    )
    with pytest.raises(InferenceServiceError) as exc:
        service.compare(
            {
                "dataset_id": "ICEWS14",
                "graph_version": "icews14-processed-v1",
                "checkpoint_ids": ["first", "second"],
                "qa_record_id": "fixture_query",
            }
        )
    assert exc.value.code == "COMPARISON_CHECKPOINTS_INVALID"


def test_answer_only_metadata_does_not_hide_live_prediction(inference_root, monkeypatch):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "baseline_v1": {
                "path": "trusted.pt",
                "answer_only": True,
                "model_variant": "baseline",
                "seed": 17,
            }
        },
    )

    def fake_run_checkpoint(*args, **kwargs):
        del args, kwargs
        return {
            "answer": ["entity_c"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "entity_c", "score": 0.75}],
            "explanation": None,
            "explanation_status": "unavailable",
        }

    monkeypatch.setattr(service, "_run_checkpoint", fake_run_checkpoint)
    result = service.query(
        {
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "baseline_v1",
            "qa_record_id": "fixture_query",
        }
    )
    assert result["answer"] == ["entity_c"]
    assert result["answer_status"] == "available"
    assert result["explanation_status"] == "answer_only"
    assert result["explanation"] is None
    assert result["explanation_metrics"] is None


def test_inference_service_preserves_available_explanation_metrics(
    inference_root,
    monkeypatch,
):
    root, _ = inference_root
    service = InferenceService(
        root,
        trusted_checkpoints={
            "joint_v1": {
                "path": "trusted.pt",
                "model_variant": "selr",
                "seed": 17,
            }
        },
    )

    def fake_run_checkpoint(*args, **kwargs):
        del args, kwargs
        return {
            "answer": ["entity_c"],
            "answer_status": "available",
            "answer_scores": [{"answer_id": "entity_c", "score": 0.75}],
            "explanation": {
                "text": "Entity A leads to entity C through relation_1 and relation_2.",
                "status": "available",
                "provenance": "joint_checkpoint",
            },
            "explanation_status": "available",
            "explanation_metrics": {
                "factual_edge_support": 1.0,
                "temporal_consistency": 1.0,
                "supporting_path_validity": 1.0,
            },
        }

    monkeypatch.setattr(service, "_run_checkpoint", fake_run_checkpoint)
    result = service.query(
        {
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_id": "joint_v1",
            "qa_record_id": "fixture_query",
        }
    )
    assert result["explanation_status"] == "available"
    assert result["explanation"]["text"].startswith("Entity A")
    assert result["explanation"]["metrics"]["supporting_path_validity"] == 1.0
    assert result["explanation_metrics"]["factual_edge_support"] == 1.0
