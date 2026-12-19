import pytest

from src.evaluation.document_alignment_followup import classify_reference, classify_seed
from src.evaluation.document_graph_alignment_experiment import compare_fact


def _fact(fact_id, subject="a", relation="r", obj="b", timestamp="2020-01-01"):
    return {
        "fact_id": fact_id, "subject_id": subject, "relation_id": relation,
        "object_id": obj, "timestamp": timestamp,
    }


def _reference(facts):
    reference = _fact("reference")
    reference["comparisons"] = [compare_fact(reference, fact) for fact in facts]
    return reference


def test_seed_classes_are_ordered_and_partial_matches_are_candidates():
    entities = [
        {"entity_id": "1", "labels": ["resident population estimates", "POPULATION ESTIMATES"]},
        {"entity_id": "2", "labels": ["population estimates"]},
    ]
    result = classify_seed("population estimates", entities)
    assert result["classification"] == "EXACT MATCH"
    assert {item["class"] for item in result["matching_labels"]} == {
        "EXACT MATCH", "CANONICALIZATION MATCH", "PARTIAL MATCH",
    }
    assert classify_seed("population estimates", entities[:1])["classification"] == "CANONICALIZATION MATCH"
    assert classify_seed("population estimates", [{"entity_id": "1", "labels": ["resident population estimates"]}])["classification"] == "PARTIAL MATCH"
    assert classify_seed("his", [{"entity_id": "1", "labels": ["his agency"]}])["classification"] == "NO MATCH"
    assert classify_seed("dev_nasa_05", [{"entity_id": "1", "labels": ["NASA"]}])["classification"] == "NO MATCH"
    assert classify_seed("unknown", entities)["classification"] == "NO MATCH"


def test_fact_classes_use_one_fact_not_union_of_unrelated_facts():
    facts = [
        _fact("relation", subject="x", obj="y", timestamp="2019-01-01"),
        _fact("timestamp", subject="x", relation="other", obj="y"),
    ]
    result = classify_reference(_reference(facts), facts)
    assert result["classification"] == "Multiple Best Match Types"
    assert result["best_match_classes"] == ["Relation Match Only", "Timestamp Match Only"]
    assert result["dimension_match_exists"] == {"entity": False, "relation": True, "timestamp": True}
    assert "Relation and Timestamp Match" not in result["observed_match_classes"]


def test_fact_classification_accounts_for_pairs_exact_and_empty_graph():
    facts = [
        _fact("both", subject="x", obj="y"),
        _fact("one-endpoint", obj="x", relation="other", timestamp="2019-01-01"),
        _fact("reverse", subject="b", obj="a", relation="other", timestamp="2019-01-01"),
    ]
    result = classify_reference(_reference(facts), facts)
    assert result["classification"] == "Relation and Timestamp Match"
    assert result["any_endpoint_match_any_direction"]
    assert result["reversed_endpoint_pair_exists"]
    assert not result["dimension_match_exists"]["entity"]
    exact = [_fact("exact")]
    assert classify_reference(_reference(exact), exact)["classification"] == "Exact Match"
    assert classify_reference(_reference([]), [])["classification"] == "No Match"


def test_rejects_stale_or_incomplete_comparisons():
    facts = [_fact("f")]
    reference = _reference(facts)
    reference["comparisons"][0]["timestamp_match"] = False
    with pytest.raises(ValueError, match="inconsistent comparison"):
        classify_reference(reference, facts)
    reference["comparisons"] = []
    with pytest.raises(ValueError, match="cover"):
        classify_reference(reference, facts)
