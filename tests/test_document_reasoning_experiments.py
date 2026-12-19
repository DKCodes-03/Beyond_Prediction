from src.evaluation.document_reasoning_experiments import (
    add_synthetic_foil,
    build_two_hop_questions,
    counterfactual_foil_questions,
    last_relation_baseline,
    select_relation_distractors,
)
from src.evaluation.oracle_candidate_experiment import build_oracle_evidence


def _qa(qa_id, subject, relation, answer, document="doc"):
    return {
        "qa_id": qa_id,
        "document_id": document,
        "plain_text": {"question": "Which entity?"},
        "srq": {"seed_entity": subject, "relation_path": [relation], "answer": [answer]},
        "reference_graph_facts": [{
            "subject": subject, "predicate": relation, "object": answer,
            "timestamp": "2020-01-01",
        }],
    }


def test_two_hop_excludes_direct_and_ambiguous_paths():
    first = _qa("a", "project", "managed_by", "lab")
    second = _qa("b", "lab", "division_of", "institution")
    questions = build_two_hop_questions([first, second])
    assert len(questions) == 1
    qa = questions[0]
    assert qa["srq"]["answer"] == ["institution"]
    assert not any(
        fact["subject"] == "project" and fact["object"] == "institution"
        for fact in qa["reference_graph_facts"]
    )
    assert last_relation_baseline(questions)["macro_f1"] == 1.0
    foil = add_synthetic_foil(questions)
    counterfactual = counterfactual_foil_questions(foil)
    assert foil[0]["reference_graph_facts"] == counterfactual[0]["reference_graph_facts"]
    assert foil[0]["srq"]["answer"] != counterfactual[0]["srq"]["answer"]
    assert last_relation_baseline(foil)["macro_f1"] == 2 / 3
    with pytest.raises(ValueError, match="no unambiguous"):
        build_two_hop_questions([
            first, second, _qa("direct", "project", "direct", "institution"),
        ])
    with pytest.raises(ValueError, match="no unambiguous"):
        build_two_hop_questions([
            first, second, _qa("other", "lab", "division_of", "other institution"),
        ])


def test_relation_distractors_exclude_gold_and_prefer_same_document():
    base = _qa("a", "project", "awarded_to", "Company A")
    same = _qa("b", "other project", "awarded_to", "Company B")
    distant = _qa("c", "third project", "awarded_to", "Company C", document="elsewhere")
    unrelated = _qa("d", "project", "launch_date", "2028", document="elsewhere")
    selected = select_relation_distractors([base, distant, unrelated, same], limit=2)
    assert selected["a"] == ["Company B", "Company C"]
    assert "a" not in build_oracle_evidence(base)[0]["candidate_answer_ids"]
    assert "Company A" not in selected["a"]
    assert "2028" not in selected["a"]
import pytest

