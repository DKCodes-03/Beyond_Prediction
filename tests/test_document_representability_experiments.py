from src.evaluation.document_representability_experiments import (
    evaluate_graph_qa,
    graph_questions,
    project_release,
    projection_study,
    representability,
)
from src.evaluation.document_compatibility_followup import RELATION_REVIEW
from src.ingestion.extracted_graph import build_graph_from_extraction_records


def _record(subject, relation, obj, date="2020-01-01"):
    return {
        "schema_version": 1,
        "subject": {"text": subject, "entity_id": subject},
        "relation": {"text": relation, "relation_id": relation},
        "object": {"text": obj, "entity_id": obj},
        "timestamp": {"date": date, "kind": "document_anchor"},
        "provenance": {"source_id": "doc", "source_type": "extracted_text",
                       "locator": f"{subject}-{relation}-{obj}-{date}", "excerpt": "Example."},
        "confidence": 0.75,
    }


def test_graph_questions_group_all_answers_and_respect_cutoff():
    graph = build_graph_from_extraction_records([
        _record("A", "released", "B"), _record("A", "released", "C"),
        _record("A", "released", "D", "2021-01-01"),
    ])
    questions = graph_questions("doc", graph, "2020-12-31")
    assert len(questions) == 1
    assert questions[0]["accepted_answer_ids"] == ["B", "C"]
    assert len(questions[0]["supporting_fact_ids"]) == 2
    assert questions[0]["relation_sequence"] == ["released"]


def test_release_projection_reverses_edges_and_does_not_infer_confirmation_roles():
    graph = build_graph_from_extraction_records([
        _record("agency", "released", "report"),
        _record("senate", "confirmed", "person"),
    ])
    projected = project_release(graph)
    inverse = [f for f in projected.graph.facts if f["relation_id"] == "released_by"]
    assert [(f["subject_id"], f["object_id"], f["timestamp"]) for f in inverse] == [
        ("report", "agency", "2020-01-01")]
    assert not ({"confirmed_person", "confirmed_role"} & projected.graph.relation_ids)
    assert len(project_release(projected).graph.facts) == len(projected.graph.facts)
    results = projection_study([], {"doc": graph})
    assert results["released_by"]["new_projected_fact_count"] == 1
    assert results["confirmed_person"]["new_projected_fact_count"] == 0
    assert results["confirmed_role"]["status"] == "unsupported_missing_event_and_role_arguments"


def test_relation_audit_requires_the_reviewed_inventory():
    import pytest

    with pytest.raises(ValueError, match="missing reviewed relations"):
        representability([{"reference_graph_facts": [{"predicate": "new_relation"}]}])


def test_unreviewed_relations_are_not_classified_as_incompatible():
    refs = [{"predicate": relation} for relation in RELATION_REVIEW]
    refs.append({"predicate": "new_relation"})
    result = representability([{"reference_graph_facts": refs}])
    assert result["relation_count"] == 26
    assert result["reviewed_relation_count"] == 25
    assert result["counts"]["not reviewed"] == 1
    assert result["percent_incompatible"] == 88.0


def test_graph_evaluation_does_not_pass_generated_labels_to_model(monkeypatch):
    graph = build_graph_from_extraction_records([
        _record("A", "released", "B"), _record("A", "released", "C"),
    ])

    def fake_answer(graph_arg, queries, runtime, *, include_trace):
        assert runtime is None and include_trace is True
        assert all("accepted_answer_ids" not in q and "supporting_fact_ids" not in q for q in queries)
        return [{
            "qa_id": queries[0]["qa_id"],
            "prediction": {"qa_id": queries[0]["qa_id"], "status": "ok",
                           "predicted_answer_ids": ["B"]},
            "retrieval": {"retrieved_fact_ids": [f["fact_id"] for f in graph_arg.facts],
                          "candidate_answer_ids": ["B", "C"]},
            "execution_trace": {"selr": {"status": "complete"}},
        }]

    monkeypatch.setattr("src.evaluation.document_representability_experiments.answer_temporal_queries", fake_answer)
    result = evaluate_graph_qa({"doc": graph}, [{"document_id": "doc", "publication_date": "2020-12-31"}], None)
    assert result["candidate_recall"] == 1
    assert result["selr_answer_metrics"]["micro_recall"] == 0.5
    assert result["by_answer_count"]["multiple_answers"]["exact_matches"] == 0
