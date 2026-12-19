from types import SimpleNamespace

import pytest
import torch

from src.evaluation.oracle_candidate_experiment import evaluate_oracle_candidates


class RecordingEncoder:
    training = False

    def __init__(self):
        self.inputs = []
        self.embeddings = SimpleNamespace(
            entity_index={}, relation_index={}, question_index={},
        )

    def __call__(self, evidence):
        self.inputs.append(evidence)
        candidates = tuple(evidence["candidate_answer_ids"])
        return SimpleNamespace(
            context_embedding=torch.zeros(2),
            node_embeddings=torch.zeros((len(candidates), 2)),
            edge_embeddings=torch.zeros((len(evidence["facts"]), 2)),
            candidate_embeddings=torch.zeros((len(candidates), 2)),
            candidate_ids=candidates,
        )


class TestModel:
    __test__ = False
    training = False
    encoder_dim = 2

    def _reason(self, inputs):
        return inputs["encoder_memory"], inputs["encoder_memory_mask"]

    def answer_head(self, states, mask, candidates, candidate_mask):
        return torch.tensor([[-2.0, 2.0]])


def make_qa():
    return {
        "qa_id": "q1",
        "plain_text": {"question": "Who?"},
        "srq": {"seed_entity": "Alice", "relation_path": ["knows"], "answer": ["Bob"]},
        "reference_graph_facts": [{
            "subject": "Alice", "predicate": "knows", "object": "Bob",
            "timestamp": "2020-01-01",
        }],
    }


def make_runtime():
    return SimpleNamespace(
        encoder=RecordingEncoder(), model=TestModel(), max_candidates=10,
        provenance={"checkpoint_id": "test"},
    )


def test_direct_evidence_scores_candidates_without_retrieval(monkeypatch):
    import src.pipeline

    def fail_retrieval(*args, **kwargs):
        raise AssertionError("retrieval must not run")

    monkeypatch.setattr(src.pipeline, "retrieve_subgraph", fail_retrieval)
    runtime = make_runtime()
    report, rows = evaluate_oracle_candidates([make_qa()], runtime)

    assert runtime.encoder.inputs[0]["candidate_answer_ids"] == ["Alice", "Bob"]
    assert len(runtime.encoder.inputs[0]["facts"]) == 1
    assert rows[0]["prediction"]["predicted_answer_ids"] == ["Bob"]
    assert rows[0]["answer_f1"] == 1.0
    assert rows[0]["candidate_answer_recall"] == 1.0
    assert report["supporting_fact_recall"] == 1.0
    assert report["candidate_answer_recall"] == 1.0
    assert report["answer_f1"] == 1.0
    assert report["all_candidates_baseline_metrics"]["macro_f1"] == pytest.approx(2 / 3)
    assert report["fact_objects_baseline_metrics"]["macro_f1"] == 1.0
    assert report["questions_with_negative_candidates"] == 1


def test_missing_gold_is_not_injected_into_candidate_pool():
    qa = make_qa()
    qa["srq"]["answer"] = ["Not in evidence"]
    runtime = make_runtime()
    report, rows = evaluate_oracle_candidates([qa], runtime)

    assert report["candidate_answer_recall"] == 0.0
    assert report["answer_f1"] == 0.0
    assert rows[0]["answer_f1"] == 0.0
    assert "Not in evidence" not in rows[0]["retrieval"]["candidate_answer_ids"]


def test_extra_candidates_are_scored_without_changing_facts():
    class DynamicModel(TestModel):
        def answer_head(self, states, mask, candidates, candidate_mask):
            return torch.tensor([[-2.0, 2.0, -2.0]])

    runtime = make_runtime()
    runtime.model = DynamicModel()
    report, rows = evaluate_oracle_candidates(
        [make_qa()], runtime, additional_candidates={"q1": ["Carol"]},
    )
    evidence = runtime.encoder.inputs[0]
    assert evidence["candidate_answer_ids"] == ["Alice", "Bob", "Carol"]
    assert len(evidence["facts"]) == 1
    assert rows[0]["prediction"]["predicted_answer_ids"] == ["Bob"]
    assert report["candidate_answer_recall"] == 1.0


def test_missing_facts_and_candidate_overflow_fail_explicitly():
    qa = make_qa()
    qa["reference_graph_facts"] = []
    with pytest.raises(ValueError, match="supporting facts"):
        evaluate_oracle_candidates([qa], make_runtime())

    runtime = make_runtime()
    runtime.max_candidates = 1
    with pytest.raises(ValueError, match="candidate limit"):
        evaluate_oracle_candidates([make_qa()], runtime)
