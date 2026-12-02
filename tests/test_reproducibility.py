import json
from pathlib import Path

from src.evaluation.reproducibility import (
    build_task75_reproducibility_report,
    render_task75_markdown,
    write_task75_reproducibility_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_task75_tiny_reproducibility_gate(tmp_path):
    report = build_task75_reproducibility_report(
        root=PROJECT_ROOT,
        output_dir=tmp_path,
        run_tests=False,
    )

    assert report["status"] == "verified"
    assert report["tiny_end_to_end"]["answer_metrics"]["exact_match_accuracy"] == 1.0
    assert report["checkpoint_loading"]["status"] == "verified"
    assert report["saved_predictions"]["status"] == "verified"
    assert report["configuration_tracking"]["status"] == "verified"

    paths = write_task75_reproducibility_report(report, output_dir=tmp_path)
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == report
    assert "Fresh-Environment Reproduction Gate" in paths["markdown"].read_text(
        encoding="utf-8"
    )
    assert "Task 75" in render_task75_markdown(report)
