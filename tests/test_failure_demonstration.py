import json

import pytest

from src.evaluation.failure_demonstration import (
    build_failure_case,
    build_task123_failure_demonstration,
    write_task123_failure_demonstration,
)


def test_task123_builds_only_evidence_supported_failure_cases(tmp_path):
    report = build_task123_failure_demonstration(
        task89_report={
            "representative_examples": {
                "retrieval_failure": [{
                    "source_cohort": "test",
                    "qa_id": "retrieval-q",
                    "question": "retrieval question",
                    "accepted_answer_ids": ["a"],
                    "candidate_answer_ids": ["wrong"],
                    "predicted_answer_ids": ["wrong"],
                    "status": "no_candidates",
                }],
                "graph_reasoning_failure": [{
                    "source_cohort": "test",
                    "qa_id": "reasoning-q",
                    "question": "reasoning question",
                    "accepted_answer_ids": ["a"],
                    "candidate_answer_ids": ["a", "wrong"],
                    "predicted_answer_ids": ["wrong"],
                    "candidate_coverage_complete": True,
                    "evidence_availability": "complete",
                    "supporting_path_coverage": 1.0,
                }],
            }
        },
        explanation_report={
            "representative_failures": [{
                "qa_id": "explanation-q",
                "accepted_answer_ids": ["a"],
                "explanation_status": "unsupported",
                "supporting_path_fact_ids": ["f1"],
                "provenance": "joint_checkpoint",
            }]
        },
    )

    assert report["status"] == "complete"
    assert report["category_counts"] == {
        "retrieval_failure": 1,
        "reasoning_failure": 1,
        "explanation_failure": 1,
    }
    assert report["representative_cases"]["retrieval_failure"][0]["missing_candidate_answer_ids"] == ["a"]
    assert report["representative_cases"]["reasoning_failure"][0]["candidate_coverage_complete"] is True

    paths = write_task123_failure_demonstration(report, output_dir=tmp_path)
    assert json.loads(open(paths["json"], "r", encoding="utf-8").read())["task_id"] == 123
    assert (tmp_path / "failure_demonstration.md").is_file()
    assert len((tmp_path / "failure_demonstration.json.sha256").read_text().strip()) == 64


def test_task123_supplies_grounded_controlled_reasoning_and_explanation_cases():
    report = build_task123_failure_demonstration()

    assert report["category_counts"]["reasoning_failure"] >= 1
    assert report["category_counts"]["explanation_failure"] >= 1
    reasoning = report["representative_cases"]["reasoning_failure"][0]
    explanation = report["representative_cases"]["explanation_failure"][0]
    assert reasoning["source_cohort"] == "task123_controlled_reasoning_fixture"
    assert reasoning["supporting_path_coverage"] == 1.0
    assert reasoning["candidate_coverage_complete"] is True
    assert explanation["explanation_status"] == "unsupported"
    assert explanation["explanation_metrics"]["supporting_path_validity"] == 0.0


def test_task123_rejects_unsupported_failure_labels():
    with pytest.raises(ValueError, match="retrieval_failure requires"):
        build_failure_case("retrieval_failure", {
            "qa_id": "q",
            "accepted_answer_ids": ["a"],
            "candidate_answer_ids": ["a"],
            "status": "ok",
        })

    with pytest.raises(ValueError, match="reasoning_failure requires"):
        build_failure_case("reasoning_failure", {
            "qa_id": "q",
            "accepted_answer_ids": ["a"],
            "candidate_answer_ids": ["a"],
            "predicted_answer_ids": ["a"],
            "evidence_availability": "complete",
        })

    with pytest.raises(ValueError, match="answer ground truth and explanation evidence"):
        build_failure_case("explanation_failure", {
            "qa_id": "q",
            "explanation_status": "unsupported",
        })
