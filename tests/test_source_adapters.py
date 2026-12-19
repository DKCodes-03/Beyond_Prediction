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


def test_extracted_text_preserves_original_document_provenance(tmp_path):
    source = tmp_path / "extracted.txt"
    source.write_text(
        "Northport Council met Riverdale Council yesterday.",
        encoding="utf-8",
    )

    records = list(iter_source_records(
        source,
        source_type="extracted_text",
        original_source_id="example:report-pdf",
    ))

    assert records[0].provenance["source_type"] == "extracted_text"
    assert records[0].provenance["original_source_id"] == "example:report-pdf"
    assert records[0].provenance["excerpt"] == (
        "Northport Council met Riverdale Council yesterday."
    )


def _write_text_pdf(source, text):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = stream
    page.compress_content_streams()
    writer.write(source)
    return source


def test_pdf_source_is_supported_with_provenance(tmp_path):
    source = _write_text_pdf(
        tmp_path / "bulletin.pdf",
        "Northport Council met Riverdale Council yesterday.",
    )

    records = list(iter_source_records(source))

    assert records
    assert records[0].provenance["source_type"] == "pdf"
    assert records[0].provenance["extraction_metadata"]["format"] == "pdf"
    assert records[0].fields["subject"] == "Northport Council"


def test_invalid_pdf_reports_source_error_instead_of_parsing_binary_strings(tmp_path):
    from src.ingestion.relation_extraction import extract_canonical_events

    source = tmp_path / "invalid.pdf"
    source.write_bytes(
        b"%PDF-1.4\nstream\nbinary data (Northport Council met Riverdale Council yesterday.)"
        b"\nendstream\n%%EOF"
    )

    report = extract_canonical_events(source)

    assert report["events"] == []
    assert report["failures"][0]["reason"] == "source_error"
    assert "PDF" in report["failures"][0]["detail"]


def test_pdf_without_text_reports_that_ocr_is_required(tmp_path):
    from pypdf import PdfWriter
    from src.ingestion.relation_extraction import extract_canonical_events

    source = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.write(source)

    report = extract_canonical_events(source)

    assert report["events"] == []
    assert report["failures"][0]["reason"] == "source_error"
    assert "OCR" in report["failures"][0]["detail"]


def test_missing_pdf_parser_reports_dependency_error(tmp_path, monkeypatch):
    import builtins
    from src.ingestion.relation_extraction import extract_canonical_events

    source = tmp_path / "bulletin.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    original_import = builtins.__import__

    def without_pdf_parser(name, *args, **kwargs):
        if name == "pypdf":
            raise ModuleNotFoundError("No module named 'pypdf'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pdf_parser)

    report = extract_canonical_events(source)

    assert report["events"] == []
    assert report["failures"][0]["reason"] == "source_error"
    assert "requires pypdf" in report["failures"][0]["detail"]


def test_pdf_ingestion_uses_explicit_document_anchor_for_undated_events(tmp_path):
    _write_text_pdf(
        tmp_path / "bulletin.pdf",
        "Northport Council selected Riverdale Council.",
    )
    config = tmp_path / "ingestion.json"
    settings = {
        "schema_version": 1,
        "sources": [{"path": "bulletin.pdf"}],
    }
    config.write_text(json.dumps(settings), encoding="utf-8")
    undated = run_ingestion_config(config)
    assert undated["status"] == "failed"
    assert {failure["reason"] for failure in undated["failures"]} == {"missing_timestamp"}

    settings["default_anchor_date"] = "2026-11-07"
    config.write_text(json.dumps(settings), encoding="utf-8")
    dated = run_ingestion_config(config)

    assert dated["status"] == "complete"
    assert dated["fact_count"] == 2
    assert {fact["timestamp"] for fact in dated["facts"]} == {"2026-11-07"}
    assert all(
        record["timestamp"]["kind"] == "document_anchor"
        for record in dated["extraction_records"]
    )
