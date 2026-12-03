import json
from pathlib import Path

import pytest

from src.ingestion.entity_extraction import extract_entity_mentions
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.ingestion.source_adapters import iter_source_records


_FIXTURE = Path(__file__).parent / "fixtures" / "heterogeneous_ingestion"


def test_heterogeneous_ingestion_preserves_original_sources_across_duplicate_fact():
    run = run_ingestion_config(_FIXTURE / "ingestion.json")

    assert run["status"] == "complete"
    assert run["accepted_extraction_records"] == 5
    assert run["fact_count"] == 4
    assert {record["provenance"]["source_type"] for record in run["extraction_records"]} == {
        "document", "news", "extracted_text", "json", "csv",
    }
    visit, = [fact for fact in run["facts"] if fact["relation_id"] == "visited"]
    news, extracted = run["evidence_by_fact_id"][visit["fact_id"]]
    assert news["timestamp"] == {
        "text": "yesterday", "kind": "relative", "date": "2024-06-13",
        "anchor_date": "2024-06-14",
    }
    assert news["provenance"]["publication_date"] == "2024-06-14"
    assert news["provenance"]["original_source_id"] == "example:regional-news-2024-06-14"
    assert news["provenance"]["excerpt"] == "Riverdale Council visited Cedar County yesterday."
    assert extracted["provenance"]["original_source_id"] == "example:report-pdf"
    assert extracted["provenance"]["locator"] == "paragraph:1/sentence:1"
    assert extracted["timestamp"]["date"] == visit["timestamp"] == "2024-06-13"


def test_news_mentions_keep_provenance_and_invalid_publication_date_is_rejected(tmp_path):
    result = extract_entity_mentions(_FIXTURE / "article.json", source_type="news")
    assert result["failures"] == []
    assert [mention["text"] for mention in result["mentions"]] == ["Riverdale Council", "Cedar County"]
    assert result["mentions"][0]["provenance"]["original_source_id"] == (
        "example:regional-news-2024-06-14"
    )
    article = json.loads((_FIXTURE / "article.json").read_text(encoding="utf-8"))
    article["published_date"] = "2024-02-30"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(article), encoding="utf-8")
    with pytest.raises(ValueError, match="published_date"):
        list(iter_source_records(bad, source_type="news"))


def test_extracted_text_requires_an_original_document_id():
    with pytest.raises(ValueError, match="requires original_source_id"):
        list(iter_source_records(_FIXTURE / "extracted.txt", source_type="extracted_text"))
