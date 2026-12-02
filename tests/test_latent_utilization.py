import torch

from src.evaluation.latent_utilization import (
    build_task83_utilization_report,
    latent_state_metrics,
    pearson_correlation,
)


def test_latent_state_metrics_are_finite_and_validate_mask():
    states = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 1.0], [0.0, 0.0]],
    ])
    mask = torch.tensor([
        [True, True],
        [True, False],
    ])
    metrics = latent_state_metrics(states, mask)

    assert metrics["active_state_count"] == 1.5
    assert metrics["active_state_fraction"] == 0.75
    assert metrics["effective_state_rank_fraction"] <= 1.0
    assert all(isinstance(value, float) for value in metrics.values())


def test_pearson_correlation_handles_constant_series():
    assert pearson_correlation([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert pearson_correlation([1.0, 1.0], [0.0, 1.0]) == 0.0


def test_task83_report_separates_success_and_failure():
    qa = [
        {
            "qa_id": "q1",
            "relation_sequence": ["r1"],
            "reasoning_complexity": {
                "ambiguity": "low",
                "candidate_density_target": 5,
                "temporal_conflict_level": "none",
            },
        },
        {
            "qa_id": "q2",
            "relation_sequence": ["r1", "r2"],
            "reasoning_complexity": {
                "ambiguity": "high",
                "candidate_density_target": 100,
                "temporal_conflict_level": "multiple",
            },
        },
    ]
    utilization = {
        "active_state_count": 3.0,
        "active_state_fraction": 1.0,
        "mean_state_norm": 2.0,
        "state_variance": 0.5,
        "effective_state_rank": 2.0,
        "effective_state_rank_fraction": 0.67,
        "step_norm_entropy": 0.9,
        "adjacent_cosine_similarity": 0.3,
        "mean_absolute_activation": 0.8,
    }
    report = build_task83_utilization_report(
        {"benchmark": {"name": "fixture"}},
        qa,
        {
            "selr__seed_17": [
                {"qa_id": "q1", "status": "success", "utilization": utilization},
                {"qa_id": "q2", "status": "failure", "utilization": utilization},
            ],
        },
    )
    checkpoint = report["checkpoints"]["selr__seed_17"]
    assert checkpoint["example_count"] == 2
    assert checkpoint["success_count"] == 1
    assert checkpoint["failure_count"] == 1
    assert "success" in checkpoint["success_failure"]
    assert "failure" in checkpoint["success_failure"]
