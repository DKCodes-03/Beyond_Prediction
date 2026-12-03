import hashlib
import json
from pathlib import Path

import pytest

from src.evaluation.checkpoint_explanation_metrics import score_checkpoint_explanations
from src.evaluation.explanation_benchmark import load_explanation_graph
from src.evaluation.explanation_case_studies import build_explanation_case_studies


_FIXTURE = Path(__file__).parent / "fixtures" / "extracted_graph_qa"


def test_case_studies_distinguish_graph_support_from_temporal_and_path_validity(tmp_path):
    facts = _FIXTURE / "gold_facts.json"
    qa = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))
    qa = [qa[0], qa[-1]]
    test = tmp_path / "test.json"
    test.write_text(json.dumps(qa), encoding="utf-8")
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({
        "status": "complete", "seed": 17,
        "input_sha256": {
            "facts": hashlib.sha256(facts.read_bytes()).hexdigest(),
            "test": hashlib.sha256(test.read_bytes()).hexdigest(),
        },
        "artifacts": {
            "after_predictions": "answers.json", "after_explanations": "explanations.json",
        },
    }), encoding="utf-8")
    graph = load_explanation_graph(facts)
    _, rows = score_checkpoint_explanations(graph, qa, {
        "exact_cutoff": {
            "text": "Evidence path: northport -[contacted]-> water (2024-06-08).",
            "token_ids": [], "ended_with_eos": True,
        },
        "premature_contact": {
            "text": "Evidence path: northport -[contacted]-> harbor (2024-06-20).",
            "token_ids": [], "ended_with_eos": True,
        },
    })
    (tmp_path / "explanations.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "answers.json").write_text(json.dumps([
        {"qa_id": record["qa_id"], "status": "ok", "predicted_answer_ids": ["water"]}
        for record in qa
    ]), encoding="utf-8")

    report = build_explanation_case_studies(facts, test, comparison)
    assert report == build_explanation_case_studies(facts, test, comparison)
    assert report["valid_generated_path_count"] == 1
    success, failure = report["cases"]
    assert success["selection"] == "valid_generated_path"
    assert failure["selection"] == "temporal_violation"
    assert failure["answer"]["exact_match"]
    assert failure["verified_graph_reference"]["supporting_path"][0]["source_id"] == (
        "gold:contact-log:1"
    )
    assert failure["verified_graph_reference"]["metrics"]["supporting_path_valid"]
    edge, = failure["generated_explanation"]["edge_evidence"]
    assert edge["matched_graph_fact"]["source_id"] == "gold:contact-log:2"
    assert not edge["within_temporal_constraint"]
    assert failure["generated_explanation"]["metrics"]["factual_edge_support"] == 1.0
    assert not failure["generated_explanation"]["metrics"]["supporting_path_valid"]

    rows[-1]["evaluation"]["supporting_path_valid"] = True
    (tmp_path / "explanations.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="stored evaluation disagrees"):
        build_explanation_case_studies(facts, test, comparison)
