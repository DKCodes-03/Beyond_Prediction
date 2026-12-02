import pytest

from src.evaluation.error_analysis import (
    build_error_analysis_report,
    candidate_density,
    classify_error,
)


def _freeze():
    return {
        "status": "frozen",
        "benchmark": {"name": "fixture"},
        "difficulty_slices": {
            "temporal_cutoff": {
                "early_max_inclusive": "2014-01-01",
                "middle_max_inclusive": "2014-02-01",
            }
        },
    }


def _qa():
    return [{
        "qa_id": "q1",
        "question": "Which endpoint?",
        "seed_entity_ids": ["a"],
        "relation_sequence": ["r1"],
        "temporal_constraint": {
            "operator": "on_or_before",
            "cutoff_date": "2014-01-15",
        },
        "accepted_answer_ids": ["c"],
        "supporting_path_fact_ids": ["f_ab"],
    }]


def _facts():
    return [{
        "fact_id": "f_ab",
        "subject_id": "a",
        "relation_id": "r1",
        "object_id": "c",
        "timestamp": "2014-01-10",
        "source_id": "src",
    }]


def _prediction(predicted, candidates, status="ok", retrieved=("f_ab",)):
    return [{
        "qa_id": "q1",
        "status": status,
        "predicted_answer_ids": list(predicted),
        "candidate_answer_ids": list(candidates),
        "retrieved_fact_ids": list(retrieved),
    }]


def test_candidate_density_and_error_categories():
    qa = _qa()[0]
    assert candidate_density(2) == "sparse_candidates"
    assert candidate_density(3) == "dense_candidates"
    assert classify_error(
        qa,
        _prediction(["c"], ["c"])[0],
        supporting_path_complete=True,
    )["category"] == "correct"
    assert classify_error(
        qa,
        _prediction([], [], status="retrieval_miss")[0],
        supporting_path_complete=False,
    )["category"] == "retrieval_failure"
    assert classify_error(
        qa,
        _prediction(["x"], ["c", "x"])[0],
        supporting_path_complete=True,
    )["category"] == "reasoning_failure"
    assert classify_error(
        qa,
        _prediction([], ["c"], status="model_error")[0],
        supporting_path_complete=True,
    )["category"] == "answer_generation_failure"


def test_error_analysis_report_has_dimensions_and_representatives():
    qa = _qa()
    report = build_error_analysis_report(
        _freeze(),
        qa,
        _facts(),
        {"node_limited__baseline__seed_17": _prediction(["c"], ["c"])},
    )

    assert report["status"] == "complete"
    assert report["example_count"] == 1
    assert report["category_summary"]["counts"]["correct"] == 1
    assert report["dimension_breakdown"]["retrieval_limitation"]["node_limited"]["correct_count"] == 1
    assert report["representative_examples"]["successes"][0]["qa_id"] == "q1"


def test_error_analysis_rejects_invalid_counts():
    with pytest.raises(ValueError, match="candidate_count"):
        candidate_density(-1)
