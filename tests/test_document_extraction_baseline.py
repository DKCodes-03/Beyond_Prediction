import pytest

from src.evaluation.document_extraction_baseline import (
    score_reference_coverage,
    validate_partitions,
)
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources


def _document(doc_id, partition, host):
    return {
        "document_id": doc_id,
        "partition": partition,
        "collection_id": "collection",
        "source_uri": f"https://{host}/{doc_id}",
        "sha256_raw_text": doc_id,
    }


def test_reference_coverage_deduplicates_and_separates_date_matching(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("Alice met Bob on 2020-01-01.", encoding="utf-8")
    graph = build_graph_from_sources([
        ExtractionSource(source, source_type="extracted_text", original_source_id="doc"),
    ], catalog={})
    documents = [_document("doc", "development", "example.org")]
    fact = {"subject": "Alice", "predicate": "met", "object": "Bob", "timestamp": "2020-01-01"}
    other_date = {**fact, "timestamp": "2020-01-02"}
    reversed_fact = {**fact, "subject": "Bob", "object": "Alice"}
    questions = [
        {"qa_id": "q1", "document_id": "doc", "collection": "development",
         "reference_graph_facts": [fact, other_date, reversed_fact]},
        {"qa_id": "q2", "document_id": "doc", "collection": "development",
         "reference_graph_facts": [fact]},
    ]
    report = score_reference_coverage(documents, questions, {"doc": graph})
    assert report["overall"]["reference_facts"] == 3
    assert report["overall"]["reference_fact_recall"] == 1 / 3
    assert report["overall"]["undated_relation_recall"] == 2 / 3
    assert report["by_document"][0]["reference_fact_recall"] == 1 / 3
    assert report["by_collection"]["collection"] == report["overall"]
    assert report["by_source_host"]["example.org"] == report["overall"]


def test_partition_overlap_and_duplicate_questions_are_rejected(tmp_path):
    training = [_document("train", "training", "example.org")]
    development = [_document("dev", "development", "example.org")]
    validate_partitions(training, development)
    with pytest.raises(ValueError, match="overlap in source_uri"):
        validate_partitions(training, [{**development[0], "source_uri": training[0]["source_uri"]}])

    source = tmp_path / "source.txt"
    source.write_text("Alice met Bob on 2020-01-01.", encoding="utf-8")
    graph = build_graph_from_sources([
        ExtractionSource(source, source_type="extracted_text", original_source_id="dev"),
    ], catalog={})
    qa = {
        "qa_id": "q", "document_id": "dev", "collection": "development",
        "reference_graph_facts": [{
            "subject": "Alice", "predicate": "met", "object": "Bob", "timestamp": "2020-01-01",
        }],
    }
    with pytest.raises(ValueError, match="duplicate"):
        score_reference_coverage(development, [qa, qa], {"dev": graph})
