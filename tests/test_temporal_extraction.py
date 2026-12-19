from pathlib import Path

import pytest

from src.ingestion.temporal_extraction import (
    evaluate_temporal_extraction,
    extract_temporal_expressions,
)


def test_temporal_gold_evaluation_normalizes_all_labeled_expressions():
    gold = Path(__file__).parent / "fixtures" / "temporal_expression_gold.json"
    report = evaluate_temporal_extraction(gold)

    assert report["correct_expressions"] == report["predicted_expressions"] == 12
    assert report["normalization_accuracy"] == 1.0
    assert report["exact_cases"] == 9
    assert report["mismatched_case_ids"] == []


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("two days ago", "2024-12-30"),
        ("in twenty-one days", "2025-01-22"),
        ("a day ago", "2024-12-31"),
    ],
)
def test_supports_spelled_day_offsets(expression, expected):
    report = extract_temporal_expressions(expression, anchor_date="2025-01-01")

    assert report["expressions"][0]["timestamp"]["date"] == expected


def test_preserves_source_spans_and_schema_ready_timestamp_fields():
    text = "On 29 February 2024 and TODAY."
    report = extract_temporal_expressions(text, anchor_date="2024-03-01")
    timestamps = [entry["timestamp"] for entry in report["expressions"]]

    assert timestamps == [
        {"text": "29 February 2024", "date": "2024-02-29", "kind": "explicit"},
        {
            "text": "TODAY", "date": "2024-03-01", "kind": "relative",
            "anchor_date": "2024-03-01",
        },
    ]
    for entry in report["expressions"]:
        assert text[entry["start"]:entry["end"]] == entry["timestamp"]["text"]


@pytest.mark.parametrize("anchor", ["2023-02-29", "2024-2-10", "2024-01-01T00:00:00"])
def test_rejects_invalid_anchor(anchor):
    with pytest.raises(ValueError, match="anchor_date"):
        extract_temporal_expressions("yesterday", anchor_date=anchor)


def test_reports_invalid_date_without_changing_other_results():
    report = extract_temporal_expressions("2024-2-01; 2024-01-02; yesterday")

    assert [entry["timestamp"]["date"] for entry in report["expressions"]] == ["2024-01-02"]
    assert [(entry["text"], entry["reason"]) for entry in report["failures"]] == [
        ("2024-2-01", "invalid_date"),
        ("yesterday", "missing_anchor_date"),
    ]
