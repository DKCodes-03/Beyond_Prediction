from src.evaluation.retrieval_sensitivity import (
    accuracy_degradation,
    build_retrieval_sensitivity_report,
)


def _freeze():
    return {
        "status": "frozen",
        "benchmark": {"name": "fixture"},
        "retrieval": {
            "conditions": [
                {"condition_id": "full_graph", "max_hops": 4, "max_nodes": 10, "max_edges": 10},
                {"condition_id": "node_limited", "max_hops": 4, "max_nodes": 4, "max_edges": 10},
            ]
        },
        "configurations": [
            {"configuration_id": "baseline", "ablation_type": "baseline"},
            {"configuration_id": "selr", "ablation_type": "selr"},
        ],
    }


def _condition(value):
    return {
        "answer_metrics": {
            "exact_match_accuracy": {"mean": value, "per_seed": [value, value]},
        },
        "candidate_recall": {
            "candidate_recall": {"mean": value, "per_seed": [value, value]},
        },
        "supporting_evidence_coverage": {
            "coverage_rate": {"mean": value, "per_seed": [value, value]},
        },
    }


def test_retrieval_sensitivity_reports_degradation_coverage_and_efficiency():
    held = {
        "status": "complete",
        "aggregate_statistics": {
            "full_graph": {"baseline": _condition(1.0)},
            "node_limited": {"baseline": _condition(0.5)},
        },
    }
    report = build_retrieval_sensitivity_report(
        _freeze(),
        held,
        latency_measurements={
            "node_limited": {"baseline": {"retrieval_wall_seconds": 2.0}}
        },
    )

    assert accuracy_degradation(1.0, 0.5)["accuracy_drop"] == 0.5
    degradation = report["accuracy_degradation"]["node_limited"]["baseline"]
    assert degradation["accuracy_drop"] == 0.5
    assert report["candidate_recall"]["node_limited"]["baseline"]["candidate_recall"]["mean"] == 0.5
    assert report["efficiency"]["node_limited"]["baseline"]["exact_match_points_per_second"] == 0.25
