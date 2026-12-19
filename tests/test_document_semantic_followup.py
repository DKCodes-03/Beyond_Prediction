import spacy

from src.evaluation.document_semantic_followup import (
    _answer_equal,
    _citation_valid,
    _punctuation_graph,
    _supplement,
    score_events,
)


def test_event_scoring_requires_polarity_and_exact_complete_tuple():
    event = {
        "id": "e1", "relation": "release", "status": "planned", "polarity": "positive",
        "trigger": {"start": 10, "end": 17},
        "participants": [{"role": "object", "mention": {"start": 18, "end": 22},
                          "canonical_entity": {"entity_type": "artifact"}}],
        "time_attachments": [],
    }
    gold = {"documents": [{
        "document_id": "doc", "events": [event], "temporal_expressions": [],
        "annotation_regions": [{"start": 0, "end": 40, "completeness": "exhaustive"}],
    }]}
    prediction = {
        "document_id": "doc", "relation": "release", "status": "planned", "polarity": "positive",
        "trigger_start": 10, "trigger_end": 17, "evidence": {"start": 0, "end": 30},
        "roles": [{"role": "object", "type": "artifact", "start": 18, "end": 22}], "times": [],
    }
    result = score_events([prediction, prediction], gold)
    assert result["event_recall"] == 1
    assert result["complete_tuples"] == 1
    assert result["semantic_precision"] == 0.5
    assert result["false_positive_rate"] is None
    changed = {**prediction, "polarity": "negative"}
    assert score_events([changed], gold)["event_recall"] == 0
    changed = {**prediction, "roles": []}
    assert score_events([changed], gold)["complete_tuples"] == 0
    assert score_events([changed], gold)["semantic_precision"] == 0
    assert score_events([changed], gold)["semantic_true_positives"] == 0
    assert score_events([changed], gold)["mention_status_polarity_precision"] == 1
    assert score_events([changed, prediction], gold)["semantic_true_positives"] == 1
    assert score_events([prediction, changed], gold)["semantic_true_positives"] == 1


def test_event_scoring_uses_trigger_region_and_supports_interval_times():
    event = {
        "id": "e1", "relation": "serve_as", "status": "completed", "polarity": "positive",
        "trigger": {"start": 10, "end": 16}, "participants": [],
        "time_attachments": [{"role": "event_time", "expression_id": "t1"}],
    }
    gold = {"documents": [{
        "document_id": "doc", "events": [event],
        "temporal_expressions": [{"id": "t1", "value": {"start": "1984", "end": "1987"}}],
        "annotation_regions": [{"start": 8, "end": 30, "completeness": "exhaustive"}],
    }]}
    prediction = {
        "document_id": "doc", "relation": "serve_as", "status": "completed", "polarity": "positive",
        "trigger_start": 10, "trigger_end": 16, "evidence": {"start": 0, "end": 20},
        "roles": [], "times": [{"role": "event_time", "value": {"end": "1987", "start": "1984"}}],
    }
    result = score_events([prediction], gold)
    assert result["exhaustive_region_predictions"] == result["semantic_true_positives"] == 1
    assert result["semantic_false_positives"] == 0


def test_dependency_ablation_keeps_plans_and_negation_distinct():
    nlp = spacy.load("en_core_web_sm")
    text = "NASA will release a report. No news release associated with this product."
    document = {"document_id": "doc", "paragraphs": [{"text": text, "char_start": 0}]}
    planned = _supplement(document, nlp, negative=False)
    assert [(row["status"], row["polarity"]) for row in planned] == [("planned", "positive")]
    both = _supplement(document, nlp, negative=True)
    assert [(row["status"], row["polarity"]) for row in both] == [
        ("planned", "positive"), ("non_existent", "negative"),
    ]
    assert both[1]["roles"] == []


def test_punctuation_ablation_restores_evidence_and_rejects_quotation():
    import hashlib

    nlp = spacy.load("en_core_web_sm")
    text = "NASA released the agency’s report."
    document = {"document_id": "doc", "raw_text": text,
                "sha256_raw_text": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    graph = _punctuation_graph(document, nlp)
    assert len(graph["event_assertions"]) == 1
    for fact in graph["semantic_facts"]:
        evidence = fact["provenance"]["evidence"]
        assert text[evidence["start"]:evidence["end"]] == evidence["text"] == fact["object"]["value"]
    text = "NASA released “the report.”"
    document = {"document_id": "doc", "raw_text": text,
                "sha256_raw_text": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    assert not _punctuation_graph(document, nlp)["event_assertions"]


def test_citation_requires_correct_paragraph_and_exact_offsets():
    documents = {"doc": {"raw_text": "alpha beta", "paragraphs": [
        {"paragraph_id": "p1", "char_start": 0, "char_end": 5},
        {"paragraph_id": "p2", "char_start": 6, "char_end": 10},
    ]}}
    citation = {"document_id": "doc", "paragraph_id": "p1", "char_start": 0, "char_end": 5, "text": "alpha"}
    assert _citation_valid(citation, documents)
    assert not _citation_valid({**citation, "paragraph_id": "p2"}, documents)
    assert not _citation_valid({**citation, "text": "wrong"}, documents)
    assert _answer_equal("August 7, 2026", "2026-08-07")
