import pytest

from src.evaluation.document_answer_selection_experiment import (
    answer_score, apply_reviews, graph_hints, parse_generation, relation_aware,
)


def test_generation_requires_valid_json_and_source_bound_span():
    passages = [{"document_id": "doc", "paragraph_id": "p1", "char_start": 10,
                 "text": "NASA appointed Jane Smith."}]
    result = parse_generation('{"answers":[{"text":"Jane Smith","passage":0}]}', passages)
    assert result["status"] == "answered"
    assert result["answers"][0]["citations"][0]["char_start"] == 25
    result = parse_generation('{"answers":[{"text":"John Smith","passage":0}]}', passages)
    assert result["status"] == "unsupported_output" and not result["answers"]
    assert parse_generation('{"answers":[{"text":"NASA","passage":true}]}', passages)["status"] == "invalid_generation"
    assert parse_generation("not json", passages)["status"] == "invalid_generation"
    assert parse_generation('{"answers":[]}', passages)["status"] == "insufficient_evidence"


def test_answer_set_scoring_penalizes_duplicates_and_missing_answers():
    assert answer_score(["a", "a"], ["a", "b"]) == {"exact": False, "f1": 0.5, "completeness": 0.5}
    assert answer_score(["August 7, 2026"], ["2026-08-07"])["exact"]


def test_relation_aware_selector_abstains_without_requested_relation():
    text = "NASA released a report."
    passage = {"document_id": "doc", "paragraph_id": "p1", "char_start": 0, "text": text}
    result = relation_aware("Who leads NASA?", "NASA", ["leader"], [passage])
    assert result["status"] == "insufficient_evidence" and not result["answers"]


def test_review_requires_independence_and_matching_prediction_hash():
    items = [{"item_id": "v:q:0", "item_sha256": "abc"}]
    entry = {"item_id": "v:q:0", "item_sha256": "abc", "entailed": True, "provenance_correct": False}
    review = {"independent_of_system_development": True, "reviewer_id": "reviewer", "items": [entry]}
    assert apply_reviews(items, review)["v:q:0"]["entailed"]
    with pytest.raises(ValueError, match="stale"):
        apply_reviews(items, {**review, "items": [{**entry, "item_sha256": "old"}]})
    with pytest.raises(ValueError, match="independent"):
        apply_reviews(items, {**review, "independent_of_system_development": False})


def test_graph_hints_require_retrieved_excerpt_in_retrieved_passage():
    from types import SimpleNamespace

    record = {"subject": {"text": "NASA"}, "relation": {"text": "released"},
              "object": {"text": "report"}, "provenance": {"excerpt": "NASA released a report."}}
    graph = SimpleNamespace(evidence_by_fact_id={"f1": [record]})
    question = {"document_id": "doc"}
    model = {"retrieved_fact_ids": ["f1"]}
    assert not graph_hints(question, graph, model, [{"document_id": "doc", "text": "different"}])
    assert len(graph_hints(question, graph, model, [{"document_id": "doc", "text": "NASA released a report."}])) == 1


def test_e22_runs_all_variants_with_injected_generator(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import src.evaluation.document_answer_selection_experiment as experiment

    text = "NASA appointed Jane Smith."
    paragraph = {"document_id": "doc", "paragraph_id": "p1", "char_start": 0,
                 "char_end": len(text), "text": text}
    document = {"document_id": "doc", "raw_text": text, "paragraphs": [paragraph]}
    question = {"qa_id": "q1", "document_id": "doc", "plain_text": {"question": "Who did NASA appoint?"},
                "srq": {"seed_entity": "NASA", "relation_path": ["appointed"], "answer": ["Jane Smith"]}}
    monkeypatch.setattr(experiment, "load_development", lambda: ([document], [question], {}, {}))
    monkeypatch.setattr(experiment, "_graphs_and_predictions", lambda *args: (
        {"doc": SimpleNamespace(evidence_by_fact_id={})}, {}, [{"qa_id": "q1", "retrieved_fact_ids": []}], []))
    monkeypatch.setattr(experiment, "_build_development_passage_index", lambda docs: SimpleNamespace(
        retrieve=lambda *args, **kwargs: [paragraph]))
    (tmp_path / "e16_semantic_predictions.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    written = {}
    monkeypatch.setattr(experiment, "_write", lambda name, data: written.update({name: data}))
    experiment.run_e22(lambda prompt: '{"answers":[]}')
    report = written["e22_report.json"]
    assert report["variants"]["evidence_grounded_generation"]["status"] == "completed"
    assert report["variants"]["graph_assisted_generation"]["status"] == "completed"
    assert report["variants"]["evidence_grounded_generation"]["independent_evidence_entailment"] is None
    assert report["unsupported_answer_rejection"]["variants"]["graph_assisted_generation"]["rejected"] == 4
