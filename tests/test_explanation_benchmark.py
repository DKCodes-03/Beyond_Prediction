import copy
import json
from pathlib import Path

import pytest

from src.evaluation.explanation_benchmark import (
    build_explanation_benchmark,
    validate_explanation_benchmark,
)
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.preprocess import preprocess_facts


_FIXTURE = Path(__file__).parent / "fixtures" / "extracted_graph_qa"


def _fixture_inputs():
    facts = json.loads((_FIXTURE / "gold_facts.json").read_text(encoding="utf-8"))
    questions = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))
    return facts, questions


def test_benchmark_covers_all_answers_with_deterministic_paths():
    facts, questions = _fixture_inputs()
    graph = build_temporal_graph(preprocess_facts(facts))
    benchmark = build_explanation_benchmark(graph, questions)

    assert benchmark == build_explanation_benchmark(graph, questions)
    assert validate_explanation_benchmark(graph, questions, benchmark) == {
        "qa_count": 5, "reference_count": 6, "verified_edge_count": 7,
    }
    meeting_answers = {
        row["answer_id"] for row in benchmark["references"]
        if row["qa_id"] == "partial_meeting_list"
    }
    assert meeting_answers == {"oak", "riverdale"}
    two_hop = next(row for row in benchmark["references"] if row["qa_id"] == "two_hop_path_loss")
    assert [fact["source_id"] for fact in two_hop["supporting_path"]] == [
        "gold:bulletin:1", "gold:bulletin:3",
    ]
    assert all(fact["timestamp"] == "2024-06-12" for fact in two_hop["supporting_path"])


def test_rejects_incomplete_coverage_mutated_sources_and_input_drift():
    facts, questions = _fixture_inputs()
    graph = build_temporal_graph(preprocess_facts(facts))
    benchmark = build_explanation_benchmark(graph, questions)

    missing = {**benchmark, "references": benchmark["references"][1:]}
    with pytest.raises(ValueError, match="missing benchmark references"):
        validate_explanation_benchmark(graph, questions, missing)

    unsupported = copy.deepcopy(benchmark)
    unsupported["references"][0]["supporting_path"][0]["source_id"] = "fabricated:source"
    with pytest.raises(ValueError, match="invalid fact or source link"):
        validate_explanation_benchmark(graph, questions, unsupported)

    changed_questions = copy.deepcopy(questions)
    changed_questions[0]["question"] += " Edited."
    with pytest.raises(ValueError, match="QA records checksum mismatch"):
        validate_explanation_benchmark(graph, changed_questions, benchmark)


def test_rejects_a_graph_supported_fact_after_the_cutoff():
    facts, questions = _fixture_inputs()
    water = next(fact for fact in facts if fact["object_id"] == "water")
    late = {**water, "timestamp": "2024-06-09", "source_id": "gold:late-contact"}
    graph = build_temporal_graph(preprocess_facts([*facts, late]))
    benchmark = build_explanation_benchmark(graph, questions[:1])
    future_fact = next(fact for fact in graph.facts if fact["source_id"] == "gold:late-contact")
    reference, = benchmark["references"]
    reference["supporting_path"] = [future_fact]
    reference["target_text"] = reference["target_text"].replace("2024-06-08", "2024-06-09")

    with pytest.raises(ValueError, match="temporal_violation"):
        validate_explanation_benchmark(graph, questions[:1], benchmark)
