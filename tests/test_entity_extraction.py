from pathlib import Path
from zipfile import ZipFile

import pytest

from src.ingestion.entity_extraction import (
    evaluate_entity_extraction,
    extract_entity_mentions,
)


_FIXTURE = Path(__file__).parent / "fixtures" / "entity_extraction"


def test_gold_entity_coverage_and_known_document_misses():
    report = evaluate_entity_extraction(_FIXTURE / "gold.json")

    assert report["true_positives"] == 15
    assert report["false_positives"] == 0
    assert report["false_negatives"] == 2
    assert report["precision"] == 1.0
    assert report["recall"] == pytest.approx(15 / 17)
    assert report["f1"] == pytest.approx(30 / 32)
    assert report["sources"][-1]["false_negatives"] == [
        ("paragraph:2/sentence:1", "object", "Cedar County"),
        ("paragraph:2/sentence:1", "subject", "Harbour Council"),
    ]


def test_keeps_partial_structured_record_and_logs_missing_mention(caplog):
    result = extract_entity_mentions(_FIXTURE / "events.csv")

    assert result["mentions"][-1]["text"] == "City Council"
    assert result["failures"] == [
        {"locator": "record:2", "reason": "missing or invalid object mention"}
    ]
    assert "record:2: missing or invalid object mention" in caplog.text


def test_extracts_mentions_from_word_paragraph(tmp_path):
    source = tmp_path / "bulletin.docx"
    with ZipFile(source, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Northport Council met </w:t></w:r>"
            "<w:r><w:t>Riverdale Council.</w:t></w:r></w:p></w:body></w:document>",
        )
    result = extract_entity_mentions(source)

    assert result["failures"] == []
    assert [mention["text"] for mention in result["mentions"]] == [
        "Northport Council",
        "Riverdale Council",
    ]
    assert result["mentions"][0]["provenance"]["locator"] == "paragraph:1/sentence:1"


def test_invalid_json_is_reported(tmp_path):
    source = tmp_path / "bad.json"
    source.write_text("{", encoding="utf-8")

    result = extract_entity_mentions(source)

    assert result["mentions"] == []
    assert result["failures"][0]["locator"] == "source"
