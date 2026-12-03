from pathlib import Path

import pytest

from src.ingestion.relation_extraction import (
    evaluate_relation_extraction,
    extract_canonical_events,
)


_FIXTURE = Path(__file__).parent / "fixtures" / "entity_extraction"


def test_event_candidate_preserves_wording_direction_provenance_and_date_text():
    source = _FIXTURE / "relation_events.json"
    report = extract_canonical_events(source)

    assert report["events"][0] == {
        "subject": {"text": "Northport Council"},
        "relation": {"text": "MET   with", "relation_id": "met"},
        "object": {"text": "Riverdale Council"},
        "timestamp_text": "yesterday",
        "provenance": {
            "source_id": str(source), "source_type": "json", "locator": "record:1",
        },
    }
    assert report["events"][1]["relation"]["relation_id"] == "cooperated_with"
    assert report["failures"] == [
        {"locator": "record:3", "reason": "unsupported_relation", "text": "criticized"}
    ]


def test_preserves_document_relation_and_temporal_clause():
    event = extract_canonical_events(_FIXTURE / "bulletin.md")["events"][0]

    assert event["relation"] == {"text": "met", "relation_id": "met"}
    assert event["timestamp_text"] == "on June 12"


def test_gold_relation_metrics_and_categorized_failures():
    report = evaluate_relation_extraction(_FIXTURE / "relation_gold.json")

    assert report["true_positives"] == 8
    assert report["false_positives"] == 0
    assert report["false_negatives"] == 1
    assert report["precision"] == 1.0
    assert report["recall"] == pytest.approx(8 / 9)
    assert report["f1"] == pytest.approx(16 / 17)
    assert report["failure_counts"] == {
        "unsupported_event_record": 2,
        "missing_relation": 1,
        "missing_event_endpoint": 1,
        "unsupported_relation": 1,
    }
