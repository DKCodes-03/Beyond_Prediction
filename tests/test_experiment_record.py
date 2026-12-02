import json

from src.evaluation.experiment_record import (
    build_task72_report,
    render_task72_markdown,
    write_task72_record,
)


def test_task72_report_is_complete_and_writeable(tmp_path):
    freeze = {
        "status": "frozen",
        "benchmark": {"name": "hard_synthetic_task66"},
    }
    held_out = {
        "status": "complete",
        "aggregate_statistics": {"full_graph": {}},
    }
    retrieval = {
        "status": "complete",
        "conditions": {
            "full_graph": {},
            "node_limited": {},
        },
    }
    error = {
        "category_summary": {
            "counts": {
                "correct": 2544,
                "retrieval_failure": 24,
                "reasoning_failure": 24,
                "answer_generation_failure": 0,
            }
        }
    }

    report = build_task72_report(
        freeze,
        held_out,
        retrieval,
        error,
        root=tmp_path,
    )

    assert report["status"] == "complete"
    assert report["benchmark"] == "hard_synthetic_task66"
    assert report["efficiency_measurement_conditions"]["batch_size"] == "16"
    assert report["retrieval_coverage_trends"]["node_limited_candidate_recall"] == 0.5905511811023622
    assert report["error_taxonomy_summary"]["answer_generation_failures"] == 0
    assert "synthetic" in render_task72_markdown(report).lower()

    paths = write_task72_record(report, output_dir=tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == report
    assert "Task 72" in paths["markdown"].read_text(encoding="utf-8")


def test_task72_rejects_incomplete_source_reports():
    freeze = {"status": "frozen", "benchmark": {"name": "fixture"}}
    complete = {"status": "complete", "aggregate_statistics": {}}
    try:
        build_task72_report(
            {"status": "not_frozen"},
            complete,
            {"status": "complete", "conditions": {}},
            {"category_summary": {"counts": {}}},
        )
    except ValueError as exc:
        assert "status 'frozen'" in str(exc)
    else:
        raise AssertionError("expected freeze status validation")
