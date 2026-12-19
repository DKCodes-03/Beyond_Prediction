import json

import pytest

from src.graph.graph_utils import FACT_FIELDS, validate_fact
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources
from src.retrieval.subgraph_retriever import retrieve_subgraph


def test_builds_directed_point_graph_and_retains_duplicate_evidence(tmp_path):
    structured = tmp_path / "events.json"
    structured.write_text(json.dumps([
        {"subject": "NPC", "relation": "meet", "object": "RDC", "date": "2024-06-12"},
        {"subject": "RDC", "relation": "visited", "object": "Cedar County", "date": "2024-06-13"},
    ]), encoding="utf-8")
    document = tmp_path / "bulletin.md"
    document.write_text("Northport Council met Riverdale Council yesterday.\n", encoding="utf-8")
    sources = [
        ExtractionSource(structured),
        ExtractionSource(document, anchor_date="2024-06-13"),
    ]
    catalog = {
        "northport": ["NPC", "Northport Council"],
        "riverdale": ["RDC", "Riverdale Council"],
        "cedar": ["Cedar County"],
    }
    result = build_graph_from_sources(sources, catalog=catalog)

    assert result.failures == []
    assert result.graph.fact_count == 2
    for fact in result.graph.facts:
        assert set(fact) == set(FACT_FIELDS)
        assert validate_fact(fact) == fact
    meeting, = result.graph.outgoing_facts("northport", "met")
    assert meeting["timestamp"] == "2024-06-12"
    evidence = result.evidence_by_fact_id[meeting["fact_id"]]
    assert [entry["provenance"]["source_id"] for entry in evidence] == [
        str(structured), str(document),
    ]
    assert evidence[1]["timestamp"] == {
        "kind": "relative", "text": "yesterday", "date": "2024-06-12",
        "anchor_date": "2024-06-13",
    }
    assert evidence[0]["subject"] == {"text": "NPC", "entity_id": "northport"}
    source_key = json.loads(meeting["source_id"].removeprefix("extraction:"))
    assert source_key in [
        [entry["provenance"]["source_id"], entry["provenance"]["locator"]]
        for entry in evidence
    ]

    query = {
        "qa_id": "extracted-graph-boundary",
        "question": "Who was visited by a council that Northport met by the cutoff?",
        "seed_entity_ids": ["northport"],
        "relation_sequence": ["met", "visited"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2024-06-12"},
    }
    early = retrieve_subgraph(result.graph, query, graph_id="extracted-test")
    assert early["candidate_answer_ids"] == []
    query["temporal_constraint"]["cutoff_date"] = "2024-06-13"
    at_boundary = retrieve_subgraph(result.graph, query, graph_id="extracted-test")
    assert at_boundary["candidate_answer_ids"] == ["cedar"]
    assert build_graph_from_sources(list(reversed(sources)), catalog=catalog).graph.facts == (
        result.graph.facts
    )


def test_builds_graph_from_raw_document_event_using_publication_anchor(tmp_path):
    source = tmp_path / "release.txt"
    source.write_text("NASA announced Moon Base projects.\n", encoding="utf-8")

    result = build_graph_from_sources(
        [
            ExtractionSource(
                source,
                source_type="extracted_text",
                anchor_date="2026-11-07",
                original_source_id="example:release",
            )
        ],
        catalog={},
    )

    assert result.failures == []
    assert result.graph.fact_count == 2
    assert {fact["relation_id"] for fact in result.graph.facts} == {
        "announced",
        "announced_by",
    }
    assert {fact["timestamp"] for fact in result.graph.facts} == {"2026-11-07"}
    assert all(
        record["provenance"]["excerpt"] == "NASA announced Moon Base projects."
        for records in result.evidence_by_fact_id.values()
        for record in records
    )


def test_rejects_ambiguous_entities_and_unresolved_point_dates(tmp_path):
    source = tmp_path / "events.json"
    valid_event = {"subject": "District", "relation": "met", "object": "Board"}
    source.write_text(json.dumps([
        {**valid_event, "subject": "Council", "date": "2024-01-01"},
        {**valid_event, "date": "yesterday"},
        {**valid_event, "date": "2024-02-30"},
        valid_event,
        {**valid_event, "date": "until 2024-01-01"},
        {**valid_event, "date": "2024-01-01 or 2024-01-02"},
        {**valid_event, "start_time": "2024-01-01", "end_time": "2024-01-02"},
        {**valid_event, "relation": "criticized", "date": "2024-01-01"},
    ]), encoding="utf-8")
    result = build_graph_from_sources(
        [ExtractionSource(source)], catalog={"north": ["Council"], "south": ["Council"]},
    )

    assert result.graph.fact_count == 0
    assert result.evidence_by_fact_id == {}
    failures = {item["locator"]: item for item in result.failures}
    assert {key: value["reason"] for key, value in failures.items()} == {
        "record:1": "ambiguous_entity",
        "record:2": "missing_anchor_date",
        "record:3": "invalid_date",
        "record:4": "missing_timestamp",
        "record:5": "unsupported_timestamp",
        "record:6": "multiple_temporal_expressions",
        "record:7": "unsupported_interval",
        "record:8": "unsupported_relation",
    }
    assert failures["record:1"]["candidate_entity_ids"] == {"subject": ["north", "south"]}


def test_rejects_invalid_source_anchor(tmp_path):
    with pytest.raises(ValueError, match="anchor_date"):
        build_graph_from_sources(
            [ExtractionSource(tmp_path / "events.txt", anchor_date="2023-02-29")],
            catalog={},
        )
