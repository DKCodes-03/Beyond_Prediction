import pytest

from src.evaluation.held_out_evaluation import (
    build_held_out_report,
    candidate_recall,
    oracle_retrieval_diagnostics,
    paired_seed_bootstrap_ci,
    supporting_evidence_coverage,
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
        "split": "test",
        "relation_sequence": ["r1", "r2"],
        "temporal_constraint": {"cutoff_date": "2014-01-15"},
        "accepted_answer_ids": ["c", "d"],
        "supporting_path_fact_ids": ["f1", "f2"],
    }]


def _prediction(predicted=("c", "d"), candidates=("c",), retrieved=("f1", "f2")):
    return [{
        "qa_id": "q1",
        "status": "ok",
        "predicted_answer_ids": list(predicted),
        "candidate_answer_ids": list(candidates),
        "retrieved_fact_ids": list(retrieved),
    }]


def test_held_out_report_metrics_and_slices():
    qa = _qa()
    predictions = {
        "baseline_seed_17": _prediction(),
        "selr_seed_17": _prediction(predicted=("c", "d")),
    }

    report = build_held_out_report(_freeze(), qa, predictions, bootstrap_resamples=100)

    assert report["status"] == "complete"
    assert report["test_evaluation_performed"] is True
    assert report["aggregate_statistics"]["baseline"]["answer_metrics"]["exact_match_accuracy"]["mean"] == 1.0
    assert report["difficulty_slice_reports"]["baseline"]["two_hop"]["example_count"] == 1
    assert candidate_recall(qa, predictions["baseline_seed_17"])["candidate_recall"] == 0.5
    assert supporting_evidence_coverage(
        qa, predictions["baseline_seed_17"]
    )["coverage_rate"] == 1.0


def test_oracle_retrieval_diagnostics_report_complete():
    qa = _qa()
    retrieved = [{
        "qa_id": "q1",
        "facts": [{"fact_id": "f1"}, {"fact_id": "f2"}],
        "candidate_answer_ids": ["c", "d"],
    }]

    diagnostics = oracle_retrieval_diagnostics(qa, retrieved)

    assert diagnostics["completeness_rate"] == 1.0
    assert diagnostics["candidate_recall"] == 1.0
    assert diagnostics["complete_examples"] == 1


def test_paired_bootstrap_is_deterministic_and_paired():
    first = paired_seed_bootstrap_ci([0.2, 0.4, 0.6], [0.4, 0.5, 0.8], resamples=200)
    second = paired_seed_bootstrap_ci([0.2, 0.4, 0.6], [0.4, 0.5, 0.8], resamples=200)

    assert first == second
    assert first["per_seed_difference"] == pytest.approx([0.2, 0.1, 0.2])


@pytest.mark.parametrize(
    ("baseline", "comparison"),
    [([], [1]), ([1], []), ([1, 2], [1]), ([True], [1])],
)
def test_paired_bootstrap_rejects_invalid_inputs(baseline, comparison):
    with pytest.raises(ValueError, match="paired-seed"):
        paired_seed_bootstrap_ci(baseline, comparison)
