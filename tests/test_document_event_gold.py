import copy
import hashlib

import pytest

from src.evaluation.document_event_gold import validate_gold


def _fixture():
    text = "Alice met Bob on 2024-01-01."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    document = {
        "document_id": "dev",
        "partition": "development",
        "collection_id": "dev_collection",
        "source_uri": "https://example.org/dev",
        "sha256_raw_text": digest,
        "publication_date": "2024-01-02",
        "raw_text": text,
    }
    training = [{
        "document_id": "train", "partition": "training",
        "source_uri": "https://example.org/train", "sha256_raw_text": "other",
    }]
    gold = {
        "schema_version": 1,
        "partition": "development",
        "annotation_status": "assistant_draft_not_independently_reviewed",
        "relation_inventory": {"met": {"subject": "person", "object": "person"}},
        "documents": [{
            "document_id": "dev",
            "collection_id": "dev_collection",
            "source_type": "extracted_text",
            "source_host": "example.org",
            "raw_text_sha256": digest,
            "publication_date": "2024-01-02",
            "annotation_regions": [{"id": "p1", "start": 0, "end": len(text)}],
            "temporal_expressions": [{
                "id": "t1", "start": 17, "end": 27, "kind": "explicit",
                "value": "2024-01-01", "precision": "day", "basis": "explicit",
            }],
            "events": [{
                "id": "e1", "trigger": {"start": 6, "end": 9, "surface": "met"},
                "relation": "met", "status": "completed",
                "participants": [
                    {"role": "subject", "entity": "Alice", "mention": {"start": 0, "end": 5}},
                    {"role": "object", "entity": "Bob", "mention": {"start": 10, "end": 13}},
                ],
                "time_attachments": [{"expression_id": "t1", "role": "event_time"}],
                "evidence_regions": ["p1"],
            }],
        }],
    }
    return gold, training, [document]


def test_validate_gold_and_reject_stale_source_or_leakage():
    gold, training, development = _fixture()
    assert validate_gold(gold, training, development) == {
        "documents": 1, "events": 1, "temporal_expressions": 1,
    }
    stale = copy.deepcopy(development)
    stale[0]["raw_text"] += " "
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_gold(gold, training, stale)
    training[0]["sha256_raw_text"] = development[0]["sha256_raw_text"]
    with pytest.raises(ValueError, match="overlap"):
        validate_gold(gold, training, development)


def test_reject_invalid_spans_and_publication_event_dates():
    gold, training, development = _fixture()
    event = gold["documents"][0]["events"][0]
    event["trigger"]["surface"] = "miss"
    with pytest.raises(ValueError, match="trigger does not match"):
        validate_gold(gold, training, development)
    event["trigger"]["surface"] = "met"
    gold["documents"][0]["temporal_expressions"][0]["kind"] = "publication_date"
    with pytest.raises(ValueError, match="non-event date"):
        validate_gold(gold, training, development)


def test_reject_invalid_date_and_missing_evidence():
    gold, training, development = _fixture()
    time = gold["documents"][0]["temporal_expressions"][0]
    time["value"] = "2024-02-30"
    with pytest.raises(ValueError, match="invalid normalized time"):
        validate_gold(gold, training, development)
    time["value"] = "2024-01-01"
    gold["documents"][0]["events"][0]["evidence_regions"] = []
    with pytest.raises(ValueError, match="evidence regions"):
        validate_gold(gold, training, development)
