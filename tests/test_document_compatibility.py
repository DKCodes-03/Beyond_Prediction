import json

import pytest

from src.evaluation.document_compatibility import (
    attribute_failures,
    build_architecture_memorandum,
    build_compatibility_benchmark_spec,
    build_task137_report,
    evaluate_document_compatibility,
    preregister_acceptance_thresholds,
    run_document_compatibility_benchmark,
    select_model_strategy,
)
from src.inference.service import InferenceService


def _spec():
    return build_compatibility_benchmark_spec(
        training_collections=["train-docs"],
        development_collections=["dev-docs"],
        sealed_holdout_collections=["holdout-docs"],
    )


def test_task137_benchmark_spec_is_disjoint_and_preregistered():
    spec = _spec()
    assert spec["task_id"] == 137
    assert spec["thresholds_locked"] is True
    assert spec["thresholds"] == {
        "answer_f1": 0.80,
        "retrieval_recall": 0.90,
        "explanation_support": 0.80,
        "provenance_quality": 0.80,
    }
    assert spec["holdout_status"] == "sealed"
    assert set(spec["question_classes"]) == {
        "entity_centric",
        "relational_path",
        "temporal",
        "provenance",
    }

    with pytest.raises(ValueError, match="more than one partition"):
        build_compatibility_benchmark_spec(
            development_collections=["shared"],
            sealed_holdout_collections=["shared"],
        )


def test_task137_evaluation_and_holdout_sealing():
    qa = [{
        "qa_id": "q1",
        "accepted_answer_ids": ["answer"],
        "question_class": "entity_centric",
        "collection_id": "dev-docs",
        "unseen_entities": True,
    }]
    predictions = [{
        "qa_id": "q1",
        "predicted_answer_ids": ["answer"],
        "supporting_path_recall": 1.0,
        "explanation_support": 0.9,
        "provenance_quality": 0.9,
    }]
    development = evaluate_document_compatibility(
        qa,
        predictions,
        benchmark_spec=_spec(),
        partition="development",
    )
    assert development["passed"] is True
    assert development["metrics"]["answer_f1"] == 1.0
    assert development["by_document_collection"]["dev-docs"]["question_count"] == 1
    assert set(development["by_question_class"]["entity_centric"]["metrics"]) >= {
        "answer_f1",
        "retrieval_recall",
        "explanation_support",
        "provenance_quality",
    }

    with pytest.raises(ValueError, match="sealed holdout"):
        evaluate_document_compatibility(
            qa,
            predictions,
            benchmark_spec=_spec(),
            partition="sealed_holdout",
        )

    holdout = evaluate_document_compatibility(
        [{**qa[0], "collection_id": "holdout-docs"}],
        predictions,
        benchmark_spec=_spec(),
        partition="sealed_holdout",
        holdout_unlocked=True,
    )
    assert holdout["passed"] is True


def test_task137_requires_sealed_holdout_before_model_selection():
    failures = attribute_failures([])
    with pytest.raises(ValueError, match="sealed holdout confirmation"):
        select_model_strategy(
            failures,
            development_passed=True,
            holdout_passed=None,
        )


def test_task137_failure_attribution_and_architecture_decisions():
    attribution = attribute_failures([
        {
            "qa_id": "q1",
            "category": "retrieval",
            "evidence": "Supporting path absent from retrieved subgraph",
            "uncertainty": "Extraction also needs inspection",
        },
        {
            "qa_id": "q2",
            "category": "provenance",
            "evidence": "Graph fact has no source-passage mapping",
        },
    ])
    assert attribution["counts"]["retrieval"] == 1
    assert attribution["counts"]["provenance"] == 1

    memorandum = build_architecture_memorandum(
        model_strategy="fine_tune",
        runtime_architecture="hybrid_graph_document_retrieval",
        benchmark_spec=_spec(),
        development_report={"passed": False},
        failure_attribution=attribution,
        limitations=["Small held-out document set"],
        approval="pending",
    )
    assert memorandum["selected_model_strategy"] == "fine_tune"
    assert memorandum["selected_runtime_architecture"] == (
        "hybrid_graph_document_retrieval"
    )


def test_task137_report_and_runner(tmp_path):
    qa = [{
        "qa_id": "q1",
        "accepted_answer_ids": ["answer"],
        "question_class": "provenance",
    }]
    predictions = [{
        "qa_id": "q1",
        "predicted_answer_ids": ["answer"],
        "supporting_path_recall": 1.0,
        "explanation_support": 1.0,
        "provenance_quality": 1.0,
    }]
    spec = _spec()
    development = evaluate_document_compatibility(
        qa,
        predictions,
        benchmark_spec=spec,
    )
    report = build_task137_report(
        benchmark_spec=spec,
        development_report=development,
        sealed_holdout_report=None,
        failure_attribution={"total": 0, "counts": {}, "rates": {}, "attributions": []},
        model_strategy="retain_existing_checkpoint",
        runtime_architecture="existing_selr_graph_pipeline",
    )
    paths = run_document_compatibility_benchmark(
        output_dir=tmp_path,
        report=report,
    )
    assert json.loads((tmp_path / "document_compatibility.json").read_text())["task_id"] == 137
    assert paths["status"] == "blocked"
    assert json.loads((tmp_path / "document_compatibility.json").read_text())["blocking_condition"]["passed"] is False
    assert (tmp_path / "task137_manifest.json").exists()


def test_task137_service_api(tmp_path):
    service = InferenceService(tmp_path)
    spec = service.task137_benchmark_spec({
        "development_collections": ["dev"],
        "sealed_holdout_collections": ["holdout"],
    })
    assert spec["task_id"] == 137
    evaluation = service.task137_evaluate({
        "partition": "development",
        "qa_records": [{
            "qa_id": "q1",
            "accepted_answer_ids": ["answer"],
            "question_class": "temporal",
        }],
        "predictions": [{
            "qa_id": "q1",
            "predicted_answer_ids": ["answer"],
            "supporting_path_recall": 1.0,
            "explanation_support": 1.0,
            "provenance_quality": 1.0,
        }],
    })
    assert evaluation["evaluation"]["passed"] is True
    decision = service.task137_architecture_decision({
        "benchmark_spec": spec["benchmark"],
        "development_report": evaluation["evaluation"],
        "development_passed": True,
        "holdout_passed": True,
        "sealed_holdout_report": {
            "partition": "sealed_holdout",
            "passed": True,
        },
        "graph_passes": True,
        "failure_attribution": [],
        "approval": "approved",
    })
    assert decision["selected_model_strategy"] == "retain_existing_checkpoint"
    assert decision["selected_runtime_architecture"] == "existing_selr_graph_pipeline"


def test_task137_complete_runner_evaluates_both_partitions(tmp_path):
    from src.evaluation.document_compatibility import (
        run_task137_compatibility_benchmark,
    )

    spec = _spec()
    qa = [{
        "qa_id": "q1",
        "accepted_answer_ids": ["answer"],
        "question_class": "temporal",
        "collection_id": "dev-docs",
    }]
    predictions = [{
        "qa_id": "q1",
        "predicted_answer_ids": ["answer"],
        "supporting_path_recall": 1.0,
        "explanation_support": 1.0,
        "provenance_quality": 1.0,
    }]
    holdout_qa = [{**qa[0], "collection_id": "holdout-docs"}]

    with pytest.raises(ValueError, match="holdout_unlocked"):
        run_task137_compatibility_benchmark(
            output_dir=tmp_path,
            benchmark_spec=spec,
            development_qa_records=qa,
            development_predictions=predictions,
            sealed_holdout_qa_records=holdout_qa,
            sealed_holdout_predictions=predictions,
            holdout_unlocked=False,
            model_strategy="retain_existing_checkpoint",
            runtime_architecture="existing_selr_graph_pipeline",
            approval="approved",
        )

    result = run_task137_compatibility_benchmark(
        output_dir=tmp_path,
        benchmark_spec=spec,
        development_qa_records=qa,
        development_predictions=predictions,
        sealed_holdout_qa_records=holdout_qa,
        sealed_holdout_predictions=predictions,
        holdout_unlocked=True,
        model_strategy="retain_existing_checkpoint",
        runtime_architecture="existing_selr_graph_pipeline",
        approval="approved",
    )
    assert result["report"]["status"] == "complete"
    assert result["report"]["blocking_condition"]["passed"] is True
    assert (tmp_path / "document_compatibility.json").exists()


def test_candidate_diagnostic_separates_coverage_and_model_quality():
    from types import SimpleNamespace

    from src.evaluation.task137_runner import _summarize_candidate_diagnostic

    runtime = SimpleNamespace(encoder=SimpleNamespace(embeddings=SimpleNamespace(
        entity_index={"a": 1},
        relation_index={"known": 1},
        question_index={"which": 1},
    )))
    labels = [
        {"qa_id": "q1", "accepted_answer_ids": ["a"]},
        {"qa_id": "q2", "accepted_answer_ids": ["b"]},
    ]
    rows = [
        {
            "qa_id": "q1",
            "query": {"question": "Which entity?", "relation_sequence": ["known"]},
            "retrieval": {"candidate_answer_ids": ["a", "other"]},
            "prediction": {
                "qa_id": "q1", "status": "ok",
                "predicted_answer_ids": ["a"],
                "answer_scores": [
                    {"score": 0.9}, {"score": 0.1},
                ],
            },
            "execution_trace": {"selr": {"status": "complete"}},
        },
        {
            "qa_id": "q2",
            "query": {"question": "Which entity?", "relation_sequence": ["unseen"]},
            "retrieval": {"candidate_answer_ids": []},
            "prediction": {
                "qa_id": "q2", "status": "retrieval_miss",
                "predicted_answer_ids": [], "answer_scores": [],
            },
            "execution_trace": {"selr": {"status": "skipped"}},
        },
    ]

    report = _summarize_candidate_diagnostic(labels, rows, runtime)

    assert report["model_invocation_count"] == 1
    assert report["all_gold_candidates_present_count"] == 1
    assert report["questions_with_negative_candidates"] == 1
    assert report["candidate_entity_oov_count"] == 1
    assert report["query_relation_oov_count"] == 1
    assert report["model_metrics"]["macro_f1"] == 0.5
    assert report["model_metrics_when_invoked"]["macro_f1"] == 1.0
    assert report["model_metrics_with_complete_and_negative_candidates"]["macro_f1"] == 1.0
    assert report["all_candidates_baseline_metrics"]["macro_f1"] < 0.5


def test_task137_development_runner_persists_blocked_gate(
    tmp_path, monkeypatch
):
    import hashlib

    import src.evaluation.task137_runner as task137_runner

    read_json = task137_runner._read_json

    def reject_holdout_reads(path):
        assert "holdout" not in path.parts
        return read_json(path)

    monkeypatch.setattr(task137_runner, "_read_json", reject_holdout_reads)

    report = task137_runner.run_task137_development_gate(
        root=".",
        output_dir=tmp_path,
    )
    assert report["status"] == "blocked"
    assert report["development_evaluation"]["passed"] is False
    assert report["development_evaluation"]["metrics"]["question_count"] == 155
    assert report["development_evaluation"]["metrics"]["answer_f1"] > 0.0
    learned_evaluation = report["learned_checkpoint_evaluation"]
    assert learned_evaluation["checkpoint"]["checkpoint_id"] == "selr_seed_17"
    assert learned_evaluation["metrics"]["model_invocation_count"] > 0
    assert (
        learned_evaluation["metrics"]["model_invocation_count"]
        + learned_evaluation["metrics"]["model_skipped_count"]
        == 155
    )
    assert learned_evaluation["metrics"]["explanation_support"] is None
    assert (
        learned_evaluation["explanation_status"]
        == "unavailable_answer_only_checkpoint"
    )
    extracted_diagnostic = learned_evaluation["candidate_diagnostic"]
    assert extracted_diagnostic["question_count"] == 155
    assert extracted_diagnostic["model_invocation_count"] == (
        learned_evaluation["metrics"]["model_invocation_count"]
    )
    reference_diagnostic = report["learned_checkpoint_reference_graph_diagnostic"]
    assert "Diagnostic only" in reference_diagnostic["scope"]
    assert reference_diagnostic["question_count"] == 155
    assert reference_diagnostic["model_invocation_count"] > (
        extracted_diagnostic["model_invocation_count"]
    )
    control = report["learned_checkpoint_in_domain_validation_control"]
    assert control["question_count"] > 0
    assert "not an independent held-out test" in control["scope"]
    assert len(control["validation_sha256"]) == 64
    passage_fallback = learned_evaluation["passage_retrieval_fallback"]
    assert passage_fallback["retriever"] == "bm25"
    assert passage_fallback["fallback_question_count"] > 0
    assert passage_fallback["supporting_passage_hit_rate_at_5"] > 0.0
    assert passage_fallback["hybrid_supporting_evidence_hit_rate"] > (
        report["deterministic_graph_path_baseline_evaluation"]["metrics"][
            "retrieval_recall"
        ]
    )
    assert (
        passage_fallback["answer_generation"]
        == "extractive_event_and_entity_span_v1"
    )
    assert passage_fallback["answer_status_counts"].get("answered", 0) > 0
    hybrid_records = report["hybrid_answer_records"]
    assert any(
        record["evidence_source"] == "document_passages"
        and record["answers"]
        and record["citations"]
        for record in hybrid_records
    )
    graph_answer_records = [
        record
        for record in hybrid_records
        if record["evidence_source"] == "graph_facts"
        and record["status"] == "answered"
    ]
    assert graph_answer_records
    assert all(record["answers"] for record in graph_answer_records)
    assert all(
        citation["source_id"] == citation["document_id"]
        for record in graph_answer_records
        for citation in record["citations"]
    )
    assert report["hybrid_development_evaluation"]["metrics"]["question_count"] == 155
    assert report["hybrid_development_evaluation"]["metrics"]["answer_f1"] > 0.0
    assert (
        report["deterministic_graph_path_baseline_evaluation"]["metrics"][
            "question_count"
        ]
        == 155
    )
    assert report["annotated_reference_graph_oracle_evaluation"]["passed"] is True
    assert (
        report["annotated_reference_graph_oracle_evaluation"]["metrics"]["answer_f1"]
        == 1.0
    )
    assert report["development_extraction"]["document_count"] == 18
    assert report["development_extraction"]["qa_count"] == 155
    assert report["development_extraction"]["documents_with_facts"] > 0
    assert report["development_extraction"]["fact_count"] > 0
    assert report["development_extraction"]["failures_by_stage"]["event"] > 0
    assert (
        report["development_extraction"]["failure_count"]
        < 968
    )
    assert (
        report["development_extraction"]["failure_attribution"]["counts"]["extraction"]
        == report["development_extraction"]["failure_count"]
    )
    assert (
        report["development_extraction"]["failure_attribution"]["counts"][
            "entity_resolution"
        ]
        == 0
    )
    assert report["failure_attribution"]["counts"]["extraction"] == 155
    assert "annotated supporting fact(s)" in (
        report["failure_attribution"]["attributions"][0]["evidence"]
    )
    assert report["failure_attribution"]["counts"]["model_compatibility"] == 0
    assert (
        report["model_strategy_recommendation"]["recommended_model_strategy"]
        == "retain_existing_checkpoint"
    )
    assert report["model_strategy_recommendation"]["final_selection"] is False
    architecture_lock = report["runtime_architecture_lock"]
    assert architecture_lock["lock_status"] == "locked"
    assert (
        architecture_lock["selected_runtime_architecture"]
        == "hybrid_graph_document_retrieval"
    )
    assert architecture_lock["thresholds_locked"] is True
    assert len(architecture_lock["thresholds_sha256"]) == 64
    alternatives = architecture_lock["alternatives_considered"]
    assert sum(item["selected"] for item in alternatives) == 1
    assert report["architecture_memorandum"]["approval"] == "pending"
    manifest = json.loads(
        (tmp_path / "task137_manifest.json").read_text(encoding="utf-8")
    )
    for filename, metadata in manifest["artifacts"].items():
        assert metadata["sha256"] == hashlib.sha256(
            (tmp_path / filename).read_bytes()
        ).hexdigest()
    assert (tmp_path / "development_predictions.json").exists()
    assert (tmp_path / "development_learned_predictions.json").exists()
    assert (
        tmp_path / "development_learned_checkpoint_evaluation.json"
    ).exists()
    assert (
        tmp_path / "development_passage_fallback_predictions.json"
    ).exists()
    assert (tmp_path / "development_extracted_graphs.json").exists()
    assert (tmp_path / "model_strategy_recommendation.json").exists()
    assert (tmp_path / "runtime_architecture_lock.json").exists()
    assert (tmp_path / "architecture_memorandum.json").exists()


def test_task137_builds_annotated_reference_graph_oracle_predictions():
    from src.evaluation.document_compatibility import (
        build_document_derived_predictions,
        evaluate_document_compatibility,
    )

    documents = [{
        "document_id": "dev-01",
        "collection_id": "dev-docs",
        "publication_date": "2026-11-07",
    }]
    qa_records = [{
        "qa_id": "dev-01-q01",
        "document_id": "dev-01",
        "collection": "development",
        "plain_text": {
            "question": "Which agency awarded the projects?",
            "answer": "NASA",
        },
        "srq": {
            "question_class": "entity_centric",
            "seed_entity": "Moon Base projects",
            "relation_path": ["awarded_by"],
            "answer": ["NASA"],
        },
        "supporting_passages": [{
            "document_id": "dev-01",
            "paragraph_id": "p03",
        }],
        "reference_graph_facts": [{
            "subject": "Moon Base projects",
            "predicate": "awarded_by",
            "object": "NASA",
            "timestamp": "2026-11-07",
        }],
    }]

    qa, predictions = build_document_derived_predictions(qa_records, documents)
    evaluation = evaluate_document_compatibility(
        qa,
        predictions,
        benchmark_spec={
            **_spec(),
            "thresholds": preregister_acceptance_thresholds(),
        },
        partition="development",
    )
    assert evaluation["passed"] is True
    assert predictions[0]["predicted_answer_ids"] == ["NASA"]
    assert predictions[0]["supporting_path_recall"] == 1.0
    assert predictions[0]["provenance_quality"] == 1.0


def test_task137_holdout_governance_has_complete_verified_entries():
    import hashlib
    import json
    from pathlib import Path

    root = Path(".").resolve()
    holdout_dir = root / "data" / "raw" / "data_collection" / "holdout"
    documents = json.loads(
        (holdout_dir / "holdout_collection.json").read_text(encoding="utf-8")
    )
    qa = json.loads(
        (holdout_dir / "holdout_qa.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (holdout_dir / "manifest.json").read_text(encoding="utf-8")
    )

    assert len(documents) == 5
    assert len(qa) == 50
    assert all(document["source_uri_status"] == "verified" for document in documents)
    assert all(document.get("raw_text") for document in documents)
    assert all(document.get("paragraphs") for document in documents)
    assert all(
        document["sha256_raw_text"]
        == hashlib.sha256(document["raw_text"].encode("utf-8")).hexdigest()
        for document in documents
    )
    assert all(
        passage["paragraph_id"] != "pending_snapshot"
        for record in qa
        for passage in record["supporting_passages"]
    )
    holdout_02 = next(
        document for document in documents
        if document["document_id"] == "holdout_02"
    )
    assert "oceanexplorer.noaa.gov" in holdout_02["source_uri"]
    assert "nasa-announces-commercial-crew-rotation-updates" not in json.dumps(documents)
    assert manifest["collection_id"] == "selr_tkg_eval_v1_holdout"
    assert manifest["artifact_status"] == "frozen_blocked"
    assert manifest["governance_review"]["review_status"] == "blocked"
    assert manifest["governance_review"]["holdout_cleared"] is False
    assert manifest["governance_review"]["exact_source_url_overlaps"] == []
    assert manifest["governance_review"]["direct_development_answer_overlaps"] == {}
    assert manifest["governance_review"]["internal_substantive_duplicate_answer_groups"] == {}
    assert len(
        manifest["governance_review"]["duplicate_group_resolution"]["resolved_groups"]
    ) == 6
    assert len(
        manifest["governance_review"]["duplicate_group_resolution"]["rewritten_qa_ids"]
    ) == 11
    replacement_qa = [record for record in qa if record["document_id"] == "holdout_02"]
    assert len(replacement_qa) == 10
    assert all(record["hop_count"] >= 2 for record in replacement_qa)
    document_by_id = {document["document_id"]: document for document in documents}
    for record in replacement_qa:
        for passage in record["supporting_passages"]:
            document = document_by_id[passage["document_id"]]
            paragraph = next(
                item for item in document["paragraphs"]
                if item["paragraph_id"] == passage["paragraph_id"]
            )
            assert passage["char_start"] == paragraph["char_start"]
            assert passage["char_end"] == paragraph["char_end"]
            assert document["raw_text"][passage["char_start"]:passage["char_end"]] == paragraph["text"]
    assert all(
        record["annotation_status"]
        == "sealed_holdout_blocked_governance_review"
        for record in qa
    )
    assert manifest["artifacts"]["documents"]["sha256"] == hashlib.sha256(
        (holdout_dir / "holdout_collection.json").read_bytes()
    ).hexdigest()
    assert manifest["artifacts"]["qa"]["sha256"] == hashlib.sha256(
        (holdout_dir / "holdout_qa.json").read_bytes()
    ).hexdigest()
    assert (holdout_dir / "manifest.sha256").read_text(
        encoding="ascii"
    ) == (
        hashlib.sha256((holdout_dir / "manifest.json").read_bytes()).hexdigest()
        + "  manifest.json\n"
    )


def test_task137_rejects_duplicate_ids_and_invalid_holdout_metrics():
    from src.evaluation.document_compatibility import evaluate_document_compatibility

    qa = [{
        "qa_id": "duplicate",
        "accepted_answer_ids": ["answer"],
        "question_class": "temporal",
    }]

    with pytest.raises(ValueError, match="duplicate qa_id"):
        evaluate_document_compatibility(
            qa + qa,
            [
                {"qa_id": "duplicate", "predicted_answer_ids": ["answer"]},
                {"qa_id": "duplicate", "predicted_answer_ids": ["answer"]},
            ],
        )

    with pytest.raises(ValueError, match="supporting_path_recall"):
        evaluate_document_compatibility(
            qa,
            [{
                "qa_id": "duplicate",
                "predicted_answer_ids": ["answer"],
                "supporting_path_recall": "invalid",
            }],
        )
