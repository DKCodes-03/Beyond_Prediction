import copy

from src.evaluation.document_compatibility_followup import (
    _generated_id,
    alignment_metrics,
    canonical_label,
    normalize_relation,
    transform_graph,
    transform_qa,
)
from src.ingestion.extracted_graph import build_graph_from_extraction_records


def _record(subject, relation, obj, *, kind="document_anchor"):
    return {
        "schema_version": 1,
        "subject": {"text": subject, "entity_id": _generated_id("dev_gov_01", subject)},
        "relation": {"text": relation, "relation_id": relation},
        "object": {"text": obj, "entity_id": _generated_id("dev_gov_01", obj)},
        "timestamp": {"date": "2020-01-01", "kind": kind},
        "provenance": {"source_id": "doc", "source_type": "extracted_text", "locator": "p1",
                       "excerpt": "Example."},
        "confidence": 0.75,
    }


def test_alias_is_document_scoped_and_does_not_merge_events_or_products():
    assert canonical_label("dev_gov_01", "The U.S. Census Bureau") == "U.S. Census Bureau"
    assert canonical_label("another_doc", "The U.S. Census Bureau") == "The U.S. Census Bureau"
    for label in ("NASA update", "resident population estimates", "population estimates product"):
        assert canonical_label("dev_gov_01", label) == label
    qa = [{"document_id": "dev_gov_01", "srq": {"seed_entity": "The U.S. Census Bureau",
           "answer": ["NASA update"]}, "reference_graph_facts": [
               {"subject": "The U.S. Census Bureau", "object": "NASA update"}]}]
    changed = transform_qa(qa, True)
    assert changed[0]["srq"]["seed_entity"] == "U.S. Census Bureau"
    assert changed[0]["reference_graph_facts"][0]["object"] == "NASA update"
    assert qa[0]["srq"]["seed_entity"] == "The U.S. Census Bureau"
    assert transform_qa(qa, False) == qa


def test_normalization_and_inverse_projection_preserve_direction_and_dates():
    assert normalize_relation("provideed_by") == "provided_by"
    assert normalize_relation("confirmed") == "confirmed"
    graph = build_graph_from_extraction_records([_record("Alice", "releaseed", "Report")])
    entity_only = transform_graph(graph, "dev_gov_01", entity=True, relation=False)
    assert {f["relation_id"] for f in entity_only.graph.facts} == {"releaseed"}
    improved = transform_graph(graph, "dev_gov_01", entity=False, relation=True)
    forward = next(f for f in improved.graph.facts if f["relation_id"] == "released")
    inverse = next(f for f in improved.graph.facts if f["relation_id"] == "released_by")
    assert (inverse["subject_id"], inverse["object_id"], inverse["timestamp"]) == (
        forward["object_id"], forward["subject_id"], forward["timestamp"])
    assert improved.evidence_by_fact_id[inverse["fact_id"]][0]["projection"] == "directed_inverse"
    again = transform_graph(improved, "dev_gov_01", entity=False, relation=True)
    assert len(again.graph.facts) == 2


def test_publication_anchor_never_counts_as_an_explicit_event_fact():
    item = {
        "qa_id": "q", "document_id": "dev_gov_01",
        "srq": {"seed_entity": "Alice", "relation_path": ["released"], "answer": ["Report"]},
        "reference_graph_facts": [{"subject": "Alice", "predicate": "released", "object": "Report",
                                   "timestamp": "2020-01-01", "timestamp_basis": "explicit event date"}],
    }
    documents = [{"document_id": "dev_gov_01", "publication_date": "2020-01-01"}]
    anchor_graph = build_graph_from_extraction_records([_record("Alice", "released", "Report")])
    anchor = alignment_metrics([item], [item], documents, {"dev_gov_01": anchor_graph})
    assert anchor["assertion_date_signature_recall"] == 1
    assert anchor["strict_event_fact_recall"] == 0
    explicit_graph = build_graph_from_extraction_records([_record("Alice", "released", "Report", kind="absolute")])
    explicit = alignment_metrics([item], [item], documents, {"dev_gov_01": explicit_graph})
    assert explicit["strict_event_fact_recall"] == 1
    assertion = copy.deepcopy(item)
    assertion["reference_graph_facts"][0]["timestamp_basis"] = "release date; date of assertion"
    assert alignment_metrics([assertion], [assertion], documents, {
        "dev_gov_01": explicit_graph})["strict_event_fact_recall"] == 0
