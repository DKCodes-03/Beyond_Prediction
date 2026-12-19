import copy

import spacy

import pytest

from src.evaluation.document_semantic_experiments import augment_graphs, correctness, coverage
from src.ingestion.extracted_graph import build_graph_from_extraction_records
from src.ingestion.semantic_document_graph import construct_semantic_document_graph


def test_coverage_uses_gold_scope_and_actual_rejection_trace():
    graphs = [{
        "document_id": "doc", "event_assertions": [],
        "diagnostics": [
            {"start": 0, "end": 10, "outcome": "missing_typed_arguments", "reasons": []},
            {"start": 11, "end": 20, "outcome": "missing_event_detection", "reasons": []},
        ],
    }]
    gold = {"documents": [{"document_id": "doc", "events": [
        {"id": "one", "relation": "release", "status": "completed", "polarity": "positive",
         "trigger": {"start": 1, "end": 2}},
        {"id": "two", "relation": "nominate", "status": "completed", "polarity": "positive",
         "trigger": {"start": 12, "end": 13}},
    ]}]}
    result = coverage([{"document_id": "doc"}], gold, graphs)
    assert result["classification_counts"] == {
        "captured": 0, "missing_event_detection": 0, "missing_typed_arguments": 1,
        "unsupported_event_schemas": 1, "failed_semantic_validation": 0,
    }


def test_complete_fact_matching_and_conflict_detection():
    nlp = spacy.load("en_core_web_sm")
    text = "Bradford Wilson was confirmed as Archivist on August 7, 2026."
    graph = construct_semantic_document_graph("doc", text, nlp)
    document = {
        "document_id": "doc", "raw_text": text, "sha256_raw_text": graph["source_sha256"],
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }
    question = {
        "document_id": "doc", "qa_id": "q1", "annotation_status": "reviewed_and_verified",
        "supporting_passages": [{"document_id": "doc", "paragraph_id": "p1",
                                 "char_start": 0, "char_end": len(text)}],
        "reference_graph_facts": [{"subject": "Bradford Wilson", "predicate": "confirmed_role",
                                   "object": "Archivist", "timestamp": "2026-08-07"}],
    }
    result = correctness([document], [question], [graph])
    assert result["outcomes"]["matched_reviewed_complete_fact"] == 1
    wrong_reference = copy.deepcopy(question)
    wrong_reference["reference_graph_facts"][0]["object"] = "Secretary"
    result = correctness([document], [wrong_reference], [graph])
    assert result["outcomes"]["potential_false_positive_review_required"] == 1
    wrong_subject = copy.deepcopy(question)
    wrong_subject["reference_graph_facts"][0]["subject"] = "Another Person"
    result = correctness([document], [wrong_subject], [graph])
    assert "matched_reviewed_complete_fact" not in result["outcomes"]
    wrong_time = copy.deepcopy(question)
    wrong_time["reference_graph_facts"][0]["timestamp"] = "2026-08-08"
    result = correctness([document], [wrong_time], [graph])
    assert "matched_reviewed_complete_fact" not in result["outcomes"]
    wrong_type = copy.deepcopy(graph)
    next(f for f in wrong_type["semantic_facts"] if f["relation"] == "confirmed_role")["object"]["type"] = "person"
    result = correctness([document], [question], [wrong_type])
    assert "matched_reviewed_complete_fact" not in result["outcomes"]
    wrong_status = copy.deepcopy(graph)
    wrong_status["event_assertions"][0]["polarity"] = "negated"
    result = correctness([document], [question], [wrong_status])
    assert "matched_reviewed_complete_fact" not in result["outcomes"]


def test_augmentation_requires_explicit_event_date_and_preserves_evidence():
    nlp = spacy.load("en_core_web_sm")
    text = (
        "Bradford Wilson was confirmed as Archivist on August 7, 2026.\n\n"
        "NASA released data."
    )
    semantic = construct_semantic_document_graph("doc", text, nlp)
    document = {"document_id": "doc", "raw_text": text, "sha256_raw_text": semantic["source_sha256"]}
    baseline = {"doc": build_graph_from_extraction_records([])}
    graphs, counts = augment_graphs([document], [semantic], baseline)
    assert counts == {"projected_semantic_facts": 3, "excluded_without_explicit_completed_event_date": 2}
    assert {fact["relation_id"] for fact in graphs["doc"].graph.facts} == {
        "confirmed_person", "confirmed_role", "confirmed_on",
    }
    assert {fact["timestamp"] for fact in graphs["doc"].graph.facts} == {"2026-08-07"}
    for evidence in graphs["doc"].evidence_by_fact_id.values():
        source = evidence[0]["provenance"]
        assert text[source["char_start"]:source["char_end"]] == source["excerpt"]
    damaged = copy.deepcopy(semantic)
    damaged["semantic_facts"][0]["provenance"]["evidence"]["text"] = "wrong"
    with pytest.raises(ValueError, match="invalid semantic assertion provenance"):
        augment_graphs([document], [damaged], baseline)
