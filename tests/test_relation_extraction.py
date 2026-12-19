from pathlib import Path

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


def test_extracts_passive_event_with_canonical_direction(tmp_path):
    source = tmp_path / "minutes.md"
    source.write_text(
        "Oak Council was met by Northport Council on June 12, 2024.\n",
        encoding="utf-8",
    )

    event, = extract_canonical_events(source)["events"]

    assert event["subject"]["text"] == "Northport Council"
    assert event["relation"] == {"text": "met", "relation_id": "met"}
    assert event["object"]["text"] == "Oak Council"


def test_extracts_general_document_relations_with_inverse_direction(tmp_path):
    source = tmp_path / "release.txt"
    source.write_text(
        "NASA announced Moon Base projects on November 7, 2026.\n",
        encoding="utf-8",
    )

    report = extract_canonical_events(
        source,
        source_type="extracted_text",
        original_source_id="example:release",
    )

    assert report["failures"] == []
    assert [
        (event["subject"]["text"], event["relation"]["relation_id"], event["object"]["text"])
        for event in report["events"]
    ] == [
        ("NASA", "announced", "Moon Base"),
        ("Moon Base", "announced_by", "NASA"),
    ]


def test_extracts_irregular_event_relations_without_changing_their_lemma(tmp_path):
    source = tmp_path / "events.txt"
    source.write_text(
        "NASA sets Artemis goals.\n\n"
        "NASA built Orion hardware.",
        encoding="utf-8",
    )

    report = extract_canonical_events(
        source,
        source_type="extracted_text",
        original_source_id="example:events",
    )

    assert [event["relation"]["relation_id"] for event in report["events"]] == [
        "set", "set_by", "built", "built_by",
    ]


def test_extracts_explicit_launch_site_without_inventing_a_site(tmp_path):
    source = tmp_path / "launch.txt"
    source.write_text(
        "Artemis II will launch from Kennedy Space Center.\n\n"
        "Artemis II launched Orion.",
        encoding="utf-8",
    )

    report = extract_canonical_events(
        source,
        source_type="extracted_text",
        original_source_id="example:launch",
    )

    launch_sites = [
        event for event in report["events"]
        if event["relation"]["relation_id"] == "launch_site"
    ]
    assert len(launch_sites) == 1
    assert launch_sites[0]["subject"]["text"] == "Artemis II"
    assert launch_sites[0]["object"]["text"] == "Kennedy Space Center"
    assert launch_sites[0]["provenance"]["excerpt"] == (
        "Artemis II will launch from Kennedy Space Center."
    )


def test_extracts_coordinated_event_objects_with_distinct_provenance(tmp_path):
    source = tmp_path / "selected.txt"
    source.write_text(
        "NASA selected Blue Origin, Firefly Aerospace, and Intuitive Machines.",
        encoding="utf-8",
    )

    report = extract_canonical_events(
        source,
        source_type="extracted_text",
        original_source_id="example:selected-companies",
    )

    direct_events = [
        event for event in report["events"]
        if event["relation"]["relation_id"] == "selected"
    ]
    assert [
        (event["subject"]["text"], event["object"]["text"])
        for event in direct_events
    ] == [
        ("NASA", "Blue Origin"),
        ("NASA", "Firefly Aerospace"),
        ("NASA", "Intuitive Machines"),
    ]
    assert [
        event["provenance"]["locator"] for event in direct_events
    ] == [
        "paragraph:1/sentence:1/event:1",
        "paragraph:1/sentence:1/event:2",
        "paragraph:1/sentence:1/event:3",
    ]
    assert report["failures"] == []


def test_gold_relation_metrics_and_categorized_failures():
    report = evaluate_relation_extraction(_FIXTURE / "relation_gold.json")

    assert report["true_positives"] == 9
    assert report["false_positives"] == 0
    assert report["false_negatives"] == 0
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["f1"] == 1.0
    assert report["failure_counts"] == {
        "unsupported_event_record": 1,
        "missing_relation": 1,
        "missing_event_endpoint": 1,
        "unsupported_relation": 1,
    }
