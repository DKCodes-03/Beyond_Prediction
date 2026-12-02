import json

import pytest

from src.evaluation.final_report import (
    build_task73_report,
    render_task73_markdown,
    write_task73_report,
)


def test_task73_report_assembles_frozen_results_and_is_writeable(tmp_path):
    freeze = {
        "status": "frozen",
        "benchmark": {
            "name": "fixture",
            "answer_policy": "all endpoints",
            "facts": 480,
            "entities": 484,
            "qa_count": 54,
            "split_counts": {"train": 435, "validation": 54, "test": 54},
            "evidence": "closed graph",
        },
    }
    held = {
        "status": "complete",
        "aggregate_statistics": {
            "full_graph": {
                "matched_non_selr_baseline": {
                    "answer_metrics": {"exact_match_accuracy": {"mean": 1.0}}
                },
                "matched_selr": {
                    "answer_metrics": {"exact_match_accuracy": {"mean": 1.0}}
                },
                "selr_latent_steps_1": {
                    "answer_metrics": {"exact_match_accuracy": {"mean": 1.0}}
                },
                "selr_bottleneck_disabled": {
                    "answer_metrics": {"exact_match_accuracy": {"mean": 1.0}}
                },
            }
        },
        "paired_seed_statistics": {},
    }
    retrieval = {
        "status": "complete",
        "baseline_configuration": "matched_non_selr_baseline",
        "conditions": {"full_graph": {}},
        "candidate_recall": {},
        "supporting_path_coverage": {},
        "accuracy_degradation": {},
    }
    errors = {
        "category_summary": {
            "counts": {"correct": 8, "retrieval_failure": 1},
            "rates": {"correct": 0.8, "retrieval_failure": 0.1},
        },
        "dimension_breakdown": {},
    }

    report = build_task73_report(
        freeze,
        held,
        retrieval,
        errors,
        root=tmp_path,
    )

    assert report["status"] == "complete"
    assert report["baseline_comparisons"]["selr_minus_baseline"] == 0.0
    assert report["benchmark_construction"]["facts"] == 480
    assert "Retrieval analysis" in render_task73_markdown(report)

    paths = write_task73_report(report, output_dir=tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == report
    assert "Final Phase 6 Report" in paths["markdown"].read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "freeze_status",
    ["not_frozen", "training"],
)
def test_task73_rejects_unfrozen_source(freeze_status):
    complete = {"status": "complete", "aggregate_statistics": {}}
    with pytest.raises(ValueError, match="status 'frozen'"):
        build_task73_report(
            {"status": freeze_status},
            complete,
            {"status": "complete"},
            {},
        )
