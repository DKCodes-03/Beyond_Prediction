from src.evaluation.reasoning_degradation_analysis import (
    build_task82_degradation_report,
    plot_task82_degradation,
)


def _qa_records():
    return [
        {
            "qa_id": "q1",
            "relation_sequence": ["r1"],
            "accepted_answer_ids": ["a"],
            "reasoning_complexity": {
                "ambiguity": "low",
                "candidate_density_target": 5,
                "temporal_conflict_level": "none",
            },
        },
        {
            "qa_id": "q2",
            "relation_sequence": ["r1", "r2", "r3"],
            "accepted_answer_ids": ["b"],
            "reasoning_complexity": {
                "ambiguity": "high",
                "candidate_density_target": 100,
                "temporal_conflict_level": "multiple",
            },
        },
    ]


def test_task82_builds_all_required_degradation_dimensions():
    qa = _qa_records()
    predictions = {
        "oracle__baseline__seed_17": [
            {"qa_id": "q1", "predicted_answer_ids": ["a"]},
            {"qa_id": "q2", "predicted_answer_ids": ["wrong"]},
        ],
        "oracle__baseline__seed_23": [
            {"qa_id": "q1", "predicted_answer_ids": ["a"]},
            {"qa_id": "q2", "predicted_answer_ids": ["b"]},
        ],
    }
    report = build_task82_degradation_report(qa, predictions)

    assert report["task_id"] == 82
    assert set(report["degradation_curves"]) == {
        "hop_count",
        "ambiguity",
        "candidate_density",
        "temporal_conflict",
    }
    assert report["dimensions"]["hop_count"]["slices"]["1_hop"]["exact_match_accuracy"] == 1.0
    assert report["dimensions"]["temporal_conflict"]["curve"]
    assert "baseline" in report["configuration_curves"]["hop_count"]


def test_task82_plot_exports_four_pngs(tmp_path):
    qa = _qa_records()
    report = build_task82_degradation_report(
        qa,
        {
            "oracle__baseline__seed_17": [
                {"qa_id": "q1", "predicted_answer_ids": ["a"]},
                {"qa_id": "q2", "predicted_answer_ids": ["b"]},
            ],
        },
    )
    artifacts = plot_task82_degradation(report, tmp_path)
    assert len(artifacts) == 4
