import json

import pytest

from src.evaluation.presentation import (
    build_task74_presentation,
    render_task74_markdown,
    write_task74_presentation,
)


def _complete_report():
    return {
        "status": "complete",
        "benchmark_construction": {
            "facts": 480,
            "entities": 484,
            "qa_count": 543,
            "split_counts": {"train": 435, "validation": 54, "test": 54},
            "answer_policy": "all unique reachable endpoints",
        },
        "baseline_comparisons": {
            "baseline_exact_match": 1.0,
            "selr_exact_match": 1.0,
            "selr_minus_baseline": 0.0,
        },
        "retrieval_analysis": {},
        "failure_taxonomy": {},
        "reproducibility": {
            "source_artifact_hashes": {},
            "missing_source_artifacts": [],
        },
    }


def test_task74_presentation_builds_and_is_writeable(tmp_path):
    presentation = build_task74_presentation(_complete_report(), root=tmp_path)

    assert presentation["status"] == "complete"
    assert presentation["branding"]["institution"] == "Purdue University Northwest"
    assert len(presentation["slides"]) == 11
    markdown = render_task74_markdown(presentation)
    assert "Implemented versus future work" in markdown
    assert "Negative and null findings" in markdown

    paths = write_task74_presentation(presentation, output_dir=tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == presentation
    assert "Purdue University Northwest" in paths["markdown"].read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("status", ["pending", "failed"])
def test_task74_rejects_incomplete_report(status):
    report = _complete_report()
    report["status"] = status
    with pytest.raises(ValueError, match="status 'complete'"):
        build_task74_presentation(report)
