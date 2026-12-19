import pytest

pytest.importorskip("spacy")
pytest.importorskip("en_core_web_sm")

from src.evaluation.document_dependency_ablations import load_parser
from src.evaluation.document_integrated_trigger_experiment import (
    _fact_counts,
    _query_coverage,
    build_dependency_graphs,
    extract_dependency_events,
)
from src.ingestion.extracted_graph import ExtractionSource


@pytest.fixture(scope="module")
def nlp():
    return load_parser()


def _document(text):
    return {
        "document_id": "doc", "raw_text": text, "publication_date": "2020-01-01",
        "paragraphs": [{"paragraph_id": "p1", "char_start": 0, "char_end": len(text), "text": text}],
    }


def test_dependency_events_flow_through_entity_resolution_and_graph(nlp, tmp_path):
    text = "Wilson was nominated by President Donald J. Trump in 2019."
    document = _document(text)
    path = tmp_path / "source.txt"
    path.write_text(text, encoding="utf-8")
    source = ExtractionSource(path, source_type="extracted_text", original_source_id="doc")
    report = extract_dependency_events(source, document, nlp)
    assert len(report["events"]) == 2
    event, inverse = report["events"]
    assert event["subject"]["text"] == "President Donald J. Trump"
    assert event["object"]["text"] == "Wilson"
    assert event["relation"]["relation_id"] == "nominated"
    assert inverse["relation"]["relation_id"] == "nominated_by"
    assert text[int(event["provenance"]["trigger_start"]):int(event["provenance"]["trigger_end"])] == "nominated"

    graph = build_dependency_graphs([document], nlp)["doc"]
    assert graph.graph.fact_count == 2
    assert graph.graph.relation_ids == {"nominated", "nominated_by"}
    assert {fact["timestamp"] for fact in graph.graph.facts} == {"2020-01-01"}
    assert all(graph.evidence_by_fact_id[fact["fact_id"]] for fact in graph.graph.facts)
    queries = [{
        "qa_id": "q1", "document_id": "doc",
        "srq": {"seed_entity": "President Donald J. Trump", "relation_path": ["nominated"]},
    }, {
        "qa_id": "q2", "document_id": "doc",
        "srq": {"seed_entity": "Wilson", "relation_path": ["nominated"]},
    }]
    assert _query_coverage(queries, {"doc": graph}) == {
        "questions": 2, "seed_in_graph": 2, "first_relation_in_graph": 2,
        "seed_has_first_relation_edge": 1,
    }


def test_incomplete_trigger_is_reported_and_not_added_to_graph(nlp, tmp_path):
    text = "Wilson retired."
    document = _document(text)
    path = tmp_path / "source.txt"
    path.write_text(text, encoding="utf-8")
    source = ExtractionSource(path, source_type="extracted_text", original_source_id="doc")
    report = extract_dependency_events(source, document, nlp)
    assert report["events"] == []
    assert [item["reason"] for item in report["failures"]] == ["missing_event_endpoint"]
    graph = build_dependency_graphs([document], nlp)["doc"]
    assert graph.graph.fact_count == 0
    assert graph.failures[0]["reason"] == "missing_event_endpoint"


def test_nominal_trigger_uses_filtered_dependency_arguments(nlp, tmp_path):
    text = "His testimony before the Senate Homeland and Government Affairs Committee is available."
    document = _document(text)
    path = tmp_path / "source.txt"
    path.write_text(text, encoding="utf-8")
    report = extract_dependency_events(
        ExtractionSource(path, source_type="extracted_text", original_source_id="doc"),
        document, nlp,
    )
    forward = next(event for event in report["events"] if event["relation"]["relation_id"] == "testified")
    assert forward["subject"]["text"] == "His"
    assert forward["object"]["text"] == "the Senate Homeland and Government Affairs Committee"
    assert forward["relation"]["text"] == "testimony"


def test_fact_recall_uses_unique_reference_counts_from_evaluator():
    rows = [
        {"reference_fact_count": 2, "missing_reference_fact_count": 1},
        {"reference_fact_count": 1, "missing_reference_fact_count": 0},
    ]
    assert _fact_counts(rows) == {"matched": 2, "gold": 3, "recall": 2 / 3}
    assert _fact_counts([])["recall"] is None
