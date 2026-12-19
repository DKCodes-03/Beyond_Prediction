from pathlib import Path

from src.evaluation.document_component_ablations import (
    baseline_triggers,
    expanded_relation_predictions,
    multiple_triggers,
    temporal_attachments,
    temporal_predictions,
)


def _document(text: str) -> dict:
    return {
        "document_id": "doc",
        "raw_text": text,
        "publication_date": "2026-04-09",
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }


def test_multiple_triggers_keeps_baseline_and_adds_later_fixed_verb(tmp_path: Path):
    document = _document("Alice released Bob and captured Claire.")
    baseline = baseline_triggers(document, tmp_path / "source.txt")
    assert baseline == [(6, 14)]
    assert multiple_triggers(document, baseline) == [(6, 14), (23, 31)]


def test_lexical_expansion_preserves_source_offsets(tmp_path: Path):
    document = _document("Alice announced Bob.")
    predictions = expanded_relation_predictions(document, tmp_path / "source.txt")
    assert len(predictions) == 1
    assert predictions[0]["relation"] == "release"
    assert predictions[0]["trigger"] == (6, 15)
    assert predictions[0]["subject"] == (0, 5)
    assert predictions[0]["object"] == (16, 19)


def test_temporal_variants_normalize_without_inventing_underspecified_date():
    document = _document("Today, in the coming months, next year, by 2028, from 1984 to 1987 and 1984-1987.")
    current = temporal_predictions(document, 0)
    assert [(document["raw_text"][s:e], item["value"]) for item in current for s, e in [item["span"]]] == [
        ("Today", "2026-04-09")
    ]
    times = temporal_predictions(document, 3)
    values = {document["raw_text"][s:e]: item["value"] for item in times for s, e in [item["span"]]}
    assert values["in the coming months"] is None
    assert values["next year"] == "2027"
    assert values["by 2028"] == "2028"
    assert values["from 1984 to 1987"] == {"start": "1984", "end": "1987"}
    assert values["1984-1987"] == {"start": "1984", "end": "1987"}
    assert len(temporal_predictions(document, 1)) == 3
    assert len(temporal_predictions(document, 2)) == 4


def test_time_attachment_uses_nearest_trigger_and_roles():
    document = _document("NASA provided an update to return astronauts by 2028.")
    text = document["raw_text"]
    first = (text.index("provided"), text.index("provided") + len("provided"))
    second = (text.index("return"), text.index("return") + len("return"))
    time_start = text.index("by 2028")
    times = temporal_predictions(document, 2)
    assert temporal_attachments(document, [first, second], times) == {
        (*second, time_start, time_start + len("by 2028"), "deadline"),
    }
