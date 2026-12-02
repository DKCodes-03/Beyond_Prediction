import json
from pathlib import Path

from src.evaluation.evidence_ablation import build_evidence_ablation_report
from src.evaluation.explanation_benchmark import (
    build_explanation_benchmark,
    load_explanation_graph,
)
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.preprocess import preprocess_facts


_FIXTURE = Path(__file__).parent / "fixtures" / "extracted_graph_qa"


def test_support_removal_and_control_use_same_budget_and_track_outputs():
    graph = load_explanation_graph(_FIXTURE / "gold_facts.json")
    questions = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))
    benchmark = build_explanation_benchmark(graph, questions)
    report = build_evidence_ablation_report(graph, questions, benchmark)

    assert report == build_evidence_ablation_report(graph, questions, benchmark)
    support = report["conditions"]["remove_first_supporting_fact"]
    control = report["conditions"]["remove_non_witness_control"]
    assert support["evaluated"] == control["evaluated"] == 6
    assert support["answer_set_changes"] == support["target_answer_losses"] == 6
    assert support["explanation_outcomes"] == {"unchanged": 0, "rerouted": 0, "lost": 6}
    assert control["answer_set_changes"] == control["target_answer_losses"] == 0
    assert control["explanation_outcomes"]["unchanged"] == 6
    for case in report["cases"]:
        witness_ids = case["baseline"]["explanation_fact_ids"]
        assert case["remove_first_supporting_fact"]["removed_fact_id"] == witness_ids[0]
        assert case["remove_non_witness_control"]["removed_fact_id"] not in witness_ids
    assert graph.fact_count == 6


def test_explanation_can_reroute_without_changing_the_answer():
    first = {
        "subject_id": "a", "relation_id": "met", "object_id": "b",
        "timestamp": "2024-06-01", "source_id": "source:1",
    }
    second = {**first, "timestamp": "2024-06-02", "source_id": "source:2"}
    graph = build_temporal_graph(preprocess_facts([first, second]))
    questions = [{
        "qa_id": "q", "question": "Who did A meet by June 2?",
        "seed_entity_ids": ["a"], "relation_sequence": ["met"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2024-06-02"},
        "accepted_answer_ids": ["b"],
    }]
    benchmark = build_explanation_benchmark(graph, questions)
    report = build_evidence_ablation_report(graph, questions, benchmark)
    case, = report["cases"]
    targeted = case["remove_first_supporting_fact"]

    assert targeted["answer"]["predicted_answer_ids"] == ["b"]
    assert not targeted["answer"]["answer_set_changed"]
    assert targeted["explanation"]["status"] == "rerouted"
    assert targeted["removed_fact_id"] not in targeted["explanation"]["fact_ids"]

    single = build_temporal_graph(preprocess_facts([first]))
    report = build_evidence_ablation_report(
        single, questions, build_explanation_benchmark(single, questions),
    )
    assert report["cases"][0]["remove_non_witness_control"] is None
    assert report["conditions"]["remove_non_witness_control"]["skipped"] == 1
