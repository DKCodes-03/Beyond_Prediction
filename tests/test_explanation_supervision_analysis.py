import hashlib
import json

import pytest

from src.evaluation.explanation_supervision_analysis import build_explanation_supervision_report


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _experiment(tmp_path, seed, questions, *, offsetting_changes):
    folder = tmp_path / str(seed)
    folder.mkdir()
    before = [
        {"qa_id": "q1", "status": "ok", "predicted_answer_ids": ["a"]},
        {"qa_id": "q2", "status": "ok", "predicted_answer_ids": ["x"]},
    ]
    after = [
        {"qa_id": "q1", "status": "ok", "predicted_answer_ids": ["x"]},
        {"qa_id": "q2", "status": "ok", "predicted_answer_ids": ["b"]},
    ] if offsetting_changes else before
    explanations = []
    for qa_id, answer in (("q1", "a"), ("q2", "b")):
        valid = offsetting_changes and qa_id == "q1"
        explanations.append({
            "qa_id": qa_id, "answer_id": answer,
            "evaluation": {
                "supporting_path_valid": valid, "supported_edge_count": int(valid),
                "temporally_consistent_edge_count": int(valid), "claimed_edge_count": int(valid),
            },
        })
    _write(folder / "before.json", before)
    _write(folder / "after.json", after)
    _write(folder / "explanations.json", explanations)
    value = int(offsetting_changes)
    comparison = {
        "schema_version": 1, "status": "complete", "seed": seed, "dataset": "fixture",
        "input_sha256": {"test": hashlib.sha256(questions.read_bytes()).hexdigest()},
        "training": {"config": {"seed": seed, "checkpoint_dir": str(folder), "max_steps": 2}},
        "explanation_comparison": {
            "target_policy": "first",
            "answer_plus_explanation": {
                "supported_edge_count": value, "temporally_consistent_edge_count": value,
                "claimed_edge_count": value, "valid_supporting_path_count": value,
            },
        },
        "artifacts": {
            "before_predictions": "before.json",
            "after_predictions": "after.json",
            "after_explanations": "explanations.json",
        },
    }
    _write(folder / "comparison.json", comparison)
    return folder / "comparison.json"


def test_analysis_joins_answers_and_explanations_without_hiding_regressions(tmp_path):
    questions = tmp_path / "questions.json"
    _write(questions, [
        {"qa_id": "q1", "accepted_answer_ids": ["a"], "relation_sequence": ["r"]},
        {"qa_id": "q2", "accepted_answer_ids": ["b"], "relation_sequence": ["r", "s"]},
    ])
    seed_23 = _experiment(tmp_path, 23, questions, offsetting_changes=False)
    seed_17 = _experiment(tmp_path, 17, questions, offsetting_changes=True)
    report = build_explanation_supervision_report(questions, [seed_23, seed_17])

    assert report["seeds"] == [17, 23]
    assert report["observed_answer_effect"] == "unchanged_mean_with_paired_changes"
    assert report["seed_summaries"]["answer_exact_match_delta"]["mean"] == 0.0
    assert report["seed_summaries"]["factual_edge_support"]["per_seed"] == [1.0, None]
    assert report["seed_summaries"]["complete_path_validity"]["mean"] == 0.25
    run = report["runs"][0]
    assert run["improved"] == run["regressed"] == 1
    assert run["joint_outcomes_by_hop_count"]["1"]["answer_wrong_and_path_valid"] == 1
    assert run["joint_outcomes_by_hop_count"]["2"]["answer_correct_and_path_invalid"] == 1

    with pytest.raises(ValueError, match="repeated seed"):
        build_explanation_supervision_report(questions, [seed_17, seed_17])
    questions.write_text(questions.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test question checksum mismatch"):
        build_explanation_supervision_report(questions, [seed_17])
