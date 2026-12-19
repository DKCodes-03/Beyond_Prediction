import copy
import hashlib
import json
from pathlib import Path

import pytest

from src.evaluation.document_gold_v2_experiments import (
    _gold_keys,
    _keys,
    _metric,
    evaluate,
    extract_predictions,
    validate_v2,
)


def _doc():
    text = "Alice released Bob. Alice captured Claire. Alice released Dana."
    return {
        "document_id": "doc",
        "raw_text": text,
        "publication_date": "2024-01-01",
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }


def _event(text, verb, subject, obj, offset=0):
    trigger = text.index(verb, offset)
    start = text.index(subject, offset)
    end = text.index(".", trigger) + 1
    object_start = text.index(obj, trigger)
    return {
        "trigger": {"start": trigger, "end": trigger + len(verb)},
        "event_span": {"start": start, "end": end},
        "relation": {"released": "release", "captured": "capture"}[verb],
        "participants": [
            {"role": "subject", "mention": {"start": start, "end": start + len(subject)}},
            {"role": "object", "mention": {"start": object_start, "end": object_start + len(obj)}},
        ],
    }


def test_closed_precision_excludes_unannotated_selective_predictions():
    document = _doc()
    text = document["raw_text"]
    first_end = text.index(".") + 1
    gold = {"documents": [{
        "document_id": "doc",
        "collection_id": "development",
        "source_host": "example.org",
        "source_type": "extracted_text",
        "annotation_regions": [
            {"start": 0, "end": first_end, "completeness": "exhaustive"},
            {"start": first_end + 1, "end": len(text), "completeness": "selective_inventory_only"},
        ],
        "events": [_event(text, "released", "Alice", "Bob")],
        "temporal_expressions": [],
    }]}
    report = evaluate(gold, [document])
    assert report["closed_world_regions"]["triggers"]["precision"] == 1
    assert report["closed_world_regions"]["relation_tuples"]["recall"] == 1
    assert report["all_annotated_regions_recall_only"]["triggers"]["precision"] is None
    assert report["all_annotated_regions_recall_only"]["triggers"]["recall"] == 1


def test_reversed_endpoint_is_not_a_correct_relation_tuple():
    event = _event(_doc()["raw_text"], "released", "Alice", "Bob")
    expected = _gold_keys(event, "doc")["relation_tuples"]
    predicted = _keys({
        "trigger": (6, 14), "relation": "release",
        "subject": (15, 18), "object": (0, 5),
    }, "doc")["relation_tuples"]
    metrics = _metric(expected, predicted, True)
    assert metrics["matched"] == 0
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1


def test_ambiguous_endpoint_spans_are_not_guessed(tmp_path: Path):
    text = "Alice released Alice."
    document = {
        "document_id": "doc", "raw_text": text,
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }
    predictions, diagnostics = extract_predictions(document, tmp_path / "source.txt")
    assert predictions[0]["subject"] is None
    assert predictions[0]["object"] is None
    assert diagnostics["unlocatable_subjects"] == 1
    assert diagnostics["unlocatable_objects"] == 1


def test_v2_validation_checks_surfaces_and_evidence():
    document = _doc()
    text = document["raw_text"]
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document.update({
        "partition": "development", "collection_id": "development",
        "source_uri": "https://example.org/doc", "sha256_raw_text": digest,
    })
    event = _event(text, "released", "Alice", "Bob")
    event.update({
        "id": "e1", "status": "completed", "polarity": "positive",
        "time_attachments": [], "evidence_regions": ["region"],
    })
    event["trigger"]["surface"] = "released"
    for participant in event["participants"]:
        participant["canonical_entity"] = {
            "entity_id": participant["role"], "canonical_name": participant["role"],
            "entity_type": "person",
        }
        participant["coreference_link"] = {"antecedent": None}
    gold = {
        "schema_version": 2.1, "partition": "development",
        "annotation_status": "refined_for_experiments_d_to_g_pending_human_review",
        "relation_inventory": {"release": {}},
        "scope": {"exhaustive_precision_regions": [
            {"document_id": "doc", "region_id": "region", "paragraph_id": "p1"},
        ]},
        "documents": [{
            "document_id": "doc", "collection_id": "development",
            "source_host": "example.org", "source_type": "extracted_text",
            "raw_text_sha256": digest, "publication_date": "2024-01-01",
            "annotation_regions": [{
                "region_id": "region", "paragraph_id": "p1", "start": 0, "end": len(text),
                "completeness": "exhaustive", "negative_evidence_policy": "closed_world_for_inventory",
            }],
            "temporal_expressions": [], "events": [event],
        }],
    }
    training = [{
        "document_id": "train", "partition": "training",
        "source_uri": "https://example.org/train", "sha256_raw_text": "other",
    }]
    assert validate_v2(gold, training, [document]) == []
    reviewed = copy.deepcopy(gold)
    reviewed["annotation_status"] = "reviewed"
    assert validate_v2(reviewed, training, [document]) == []
    invalid = copy.deepcopy(gold)
    invalid["documents"][0]["events"][0]["trigger"]["surface"] = "wrong"
    with pytest.raises(ValueError, match="surface differs"):
        validate_v2(invalid, training, [document])


def test_nasa_reiterated_deadline_matches_event_span():
    root = Path(__file__).resolve().parents[1]
    gold = json.loads((root / "data" / "annotations" / "document_event_gold_v2.json").read_text(encoding="utf-8"))
    nasa = next(doc for doc in gold["documents"] if doc["document_id"] == "dev_nasa_05")
    event = next(event for event in nasa["events"] if event["id"] == "n_e5")
    deadline = next(time for time in nasa["temporal_expressions"] if time["id"] == "n_t5")
    assert {"expression_id": deadline["id"], "role": "deadline"} in event["time_attachments"]
    assert deadline["surface"] == "by 2028"
    assert deadline["end"] == event["event_span"]["end"]
    assert deadline["start"] == deadline["end"] - len(deadline["surface"])
    assert event["event_span"]["surface"].endswith(deadline["surface"])
