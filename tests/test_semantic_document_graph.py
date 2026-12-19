import pytest
import spacy

from src.evaluation.semantic_document_development import summarize
from src.ingestion.semantic_document_graph import construct_semantic_document_graph


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


def test_typed_roles_link_to_source_assertions_and_exact_offsets(nlp):
    text = (
        "Bradford Wilson was confirmed as Archivist on August 7, 2026.\n\n"
        "NASA released Orion data as a report as of June 1, 2025.\n\n"
        "A briefing on lunar missions is scheduled for June 12, 2026 "
        "with official Bradford Wilson and can be watched online at https://example.org/live."
    )
    graph = construct_semantic_document_graph("document-1", text, nlp)
    assert [a["event_type"] for a in graph["event_assertions"]] == [
        "confirmation_event", "release_event", "briefing_event",
    ]
    assert [a["status"] for a in graph["event_assertions"]] == [
        "completed", "completed", "scheduled",
    ]
    roles = {(f["relation"], f["object"]["value"]) for f in graph["semantic_facts"]}
    assert roles == {
        ("confirmed_person", "Bradford Wilson"), ("confirmed_role", "Archivist"),
        ("confirmed_on", "August 7, 2026"), ("released_product", "Orion data"),
        ("released_by", "NASA"), ("released_as", "a report"),
        ("reference_date", "June 1, 2025"), ("briefing_topic", "lunar missions"),
        ("scheduled_for", "June 12, 2026"), ("named_officials", "Bradford Wilson"),
        ("watch_online", "https://example.org/live"),
    }
    assertions = {a["assertion_id"]: a for a in graph["event_assertions"]}
    for fact in graph["semantic_facts"]:
        assertion = assertions[fact["provenance"]["assertion_id"]]
        assert fact["subject_id"] == assertion["event_id"]
        span = fact["provenance"]["evidence"]
        assert text[span["start"]:span["end"]] == span["text"] == fact["object"]["value"]
        source = assertion["evidence"]
        assert source["start"] <= span["start"] < span["end"] <= source["end"]
        assert text[source["start"]:source["end"]] == source["text"]


def test_abstains_on_negation_plans_invalid_dates_and_wrong_entity_types(nlp):
    text = (
        "Bradford Wilson was not confirmed as Archivist on August 7, 2026.\n\n"
        "NASA will release Orion data.\n\n"
        "NASA released Orion data as of February 30, 2025.\n\n"
        "NASA was confirmed as Archivist.\n\n"
        "NASA released no data.\n\n"
        "The agency denied that NASA released Orion data.\n\n"
        "A briefing on lunar missions might be scheduled for June 12, 2026."
    )
    graph = construct_semantic_document_graph("document-2", text, nlp)
    assert graph["event_assertions"] == []
    assert graph["semantic_facts"] == []


def test_missing_explicit_date_is_not_filled_from_publication_date(nlp):
    graph = construct_semantic_document_graph(
        "document-3", "NASA released Orion data.", nlp,
    )
    assert {fact["relation"] for fact in graph["semantic_facts"]} == {
        "released_product", "released_by",
    }


def test_voted_to_confirm_attaches_vote_date_not_publication_date(nlp):
    text = (
        "The United States Senate voted on August 7, 2026, "
        "to confirm Bradford P. Wilson as Archivist of the United States."
    )
    graph = construct_semantic_document_graph("document-4", text, nlp)
    assert {(f["relation"], f["object"]["value"]) for f in graph["semantic_facts"]} == {
        ("confirmed_person", "Bradford P. Wilson"),
        ("confirmed_role", "Archivist of the United States"),
        ("confirmed_on", "August 7, 2026"),
    }


def test_rejects_non_nominal_or_date_contaminated_arguments(nlp):
    text = (
        "Bradford P. Wilson Confirmed by U.S. Senate as 12th Archivist "
        "of the United States Press Release Friday, August 21, 2026"
    )
    graph = construct_semantic_document_graph("document-5", text, nlp)
    assert graph["semantic_facts"] == []


def test_release_does_not_attach_nested_clause_date_to_event(nlp):
    text = "NASA released a file containing estimates as of July 1, 2025."
    graph = construct_semantic_document_graph("document-6", text, nlp)
    assert {(f["relation"], f["object"]["value"]) for f in graph["semantic_facts"]} == {
        ("released_by", "NASA"), ("released_product", "a file"),
    }


def test_source_version_changes_event_identity(nlp):
    first = construct_semantic_document_graph("document-7", "NASA released data.", nlp)
    second = construct_semantic_document_graph("document-7", "NASA released data.\n", nlp)
    assert first["event_assertions"][0]["event_id"] != second["event_assertions"][0]["event_id"]


def test_development_overlap_is_document_scoped_and_not_claimed_as_fact_accuracy(nlp):
    graph = construct_semantic_document_graph("one", "NASA released data.", nlp)
    qa = [
        {"document_id": "one", "reference_graph_facts": [
            {"subject": "different event", "predicate": "released_by", "object": "NASA"},
        ]},
        {"document_id": "two", "reference_graph_facts": [
            {"subject": "different event", "predicate": "released_by", "object": "NASA"},
        ]},
    ]
    report = summarize([graph], qa)
    assert report["reference_value_overlap_by_relation"]["released_by"] == {
        "reference_occurrences": 2, "same_document_value_overlaps": 1,
    }
    assert any("not fact accuracy or recall" in item for item in report["limitations"])


def test_requires_ner_and_nonblank_document_id(nlp):
    with pytest.raises(ValueError, match="document_id"):
        construct_semantic_document_graph("", "NASA released data.", nlp)
    with pytest.raises(ValueError, match="named-entity"):
        construct_semantic_document_graph("id", "text", spacy.blank("en"))
