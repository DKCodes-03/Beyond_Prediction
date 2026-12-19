import spacy
import pytest

from src.evaluation.document_semantic_validation_repair import repair_tuple


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm")


def test_release_repair_distinguishes_event_and_data_reference_times(nlp):
    text = "NASA today released a file containing estimates as of July 1, 2025."
    prediction = {
        "relation": "release", "status": "completed", "polarity": "positive",
        "trigger_start": text.index("released"), "roles": [], "times": [],
        "evidence": {"start": 0, "end": len(text), "text": text}, "method": "test",
    }
    document = {"document_id": "doc", "raw_text": text, "publication_date": "2026-04-09"}
    repaired = repair_tuple(prediction, document, nlp)
    assert [(item["role"], item["value"]) for item in repaired["times"]] == [
        ("event_time", "2026-04-09"), ("data_reference_time", "2025-07-01"),
    ]
    assert not prediction["times"]
    assert repair_tuple({**prediction, "status": "planned"}, document, nlp)["times"] == []


def test_vote_repair_adds_only_source_grounded_organization(nlp):
    text = "The United States Senate voted on August 7, 2026, to confirm Bradford P. Wilson as Archivist."
    prediction = {
        "relation": "vote_to_confirm", "roles": [], "times": [],
        "evidence": {"start": 0, "end": len(text), "text": text}, "method": "test",
    }
    document = {"document_id": "doc", "raw_text": text, "publication_date": "2026-08-07"}
    repaired = repair_tuple(prediction, document, nlp)
    role = repaired["roles"][0]
    assert role["role"] == "subject" and role["type"] == "organization"
    assert text[role["start"]:role["end"]] == "The United States Senate"
    with pytest.raises(ValueError, match="invalid prediction evidence"):
        repair_tuple(prediction, {**document, "raw_text": "wrong"}, nlp)
