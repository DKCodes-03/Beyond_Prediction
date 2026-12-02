import json

from src.evaluation.question_normalization import (
    build_task86_normalization_report,
    evaluate_task86_checkpoints,
    normalize_question,
    normalize_qa_records,
    run_task86_question_normalization,
)


def _qa_records():
    return [
        {
            "qa_id": "q1",
            "question": "  Which entity&nbsp;met  ALICE, on or before 2020-12-31?  ",
            "accepted_answer_ids": ["gold"],
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2020-12-31",
            },
        },
        {
            "qa_id": "q2",
            "question": "Where did Bob \u2014 and Carol\u2019s team \u2013 meet?",
            "accepted_answer_ids": ["answer-b"],
        },
    ]


def _predictions(correct_second=False):
    second = ["answer-b"] if correct_second else ["wrong"]
    return [
        {"qa_id": "q1", "status": "ok", "predicted_answer_ids": ["gold"]},
        {"qa_id": "q2", "status": "ok", "predicted_answer_ids": second},
    ]


def test_normalize_question_is_deterministic_and_semantically_bounded():
    raw = "  Which entity\u00a0met  ALICE, on or before 2020-12-31?  "
    normalized = normalize_question(raw)

    assert normalized == "which entity met alice, on or before 2020-12-31?"
    assert normalize_question(raw) == normalized
    assert normalize_question("A \u2014 B \u2019s") == "a - b's"


def test_task86_report_preserves_answer_and_temporal_fields():
    qa = normalize_qa_records(_qa_records())

    assert qa[0]["raw_question"].startswith("  Which")
    assert qa[0]["normalized_question"] == (
        "which entity met alice, on or before 2020-12-31?"
    )
    assert qa[0]["accepted_answer_ids"] == ["gold"]
    assert qa[0]["temporal_constraint"]["cutoff_date"] == "2020-12-31"


def test_task86_builds_paired_raw_normalized_metrics():
    qa = _qa_records()
    raw = _predictions(correct_second=False)
    normalized = _predictions(correct_second=True)
    report = build_task86_normalization_report(qa, raw, normalized)

    assert report["task_id"] == 86
    assert report["qa_count"] == 2
    assert report["raw_metrics"]["aggregate"]["exact_match_accuracy"] == 0.5
    assert report["normalized_metrics"]["aggregate"]["exact_match_accuracy"] == 1.0
    assert report["paired_delta"]["aggregate"]["exact_match_accuracy"] == 0.5


def test_task86_export_artifacts(tmp_path):
    result = run_task86_question_normalization(
        qa_records=_qa_records(),
        raw_predictions=_predictions(),
        normalized_predictions=_predictions(correct_second=True),
        output_dir=tmp_path,
    )

    json_path = tmp_path / "task86_question_normalization.json"
    markdown_path = tmp_path / "task86_question_normalization.md"
    assert json_path.is_file()
    assert markdown_path.is_file()
    assert json.loads(json_path.read_text(encoding="utf-8"))["task_id"] == 86
    assert "Raw-versus-Normalized" in markdown_path.read_text(encoding="utf-8")
