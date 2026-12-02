import json
from pathlib import Path

import pytest

from src.evaluation.checkpoint_explanation_metrics import (
    exact_paired_p_value,
    parse_generated_path,
    score_checkpoint_explanations,
)
from src.evaluation.explanation_benchmark import load_explanation_graph


_FIXTURE = Path(__file__).parent / "fixtures" / "extracted_graph_qa"


def test_generated_path_parser_requires_complete_valid_claims():
    valid = "Evidence path: northport -[contacted]-> water (2024-06-08)."
    assert parse_generated_path(valid) == [{
        "subject_id": "northport", "relation_id": "contacted", "object_id": "water",
        "timestamp": "2024-06-08",
    }]
    assert parse_generated_path(valid[:-1]) == []
    assert parse_generated_path(valid.replace("2024-06-08", "2024-06-31")) == []
    assert parse_generated_path(valid[:-1] + "; malformed.") == []


def test_scores_unavailable_decoder_and_generated_paths_on_same_question():
    graph = load_explanation_graph(_FIXTURE / "gold_facts.json")
    questions = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))[:1]
    qa_id = questions[0]["qa_id"]
    unavailable, before = score_checkpoint_explanations(graph, questions, None)
    assert not unavailable["decoder_available"]
    assert unavailable["claimed_edge_count"] == 0
    assert before[0]["generation_status"] == "decoder_unavailable"

    valid = "Evidence path: northport -[contacted]-> water (2024-06-08)."
    submission = {"text": valid, "token_ids": [3, 4], "ended_with_eos": True}
    after, rows = score_checkpoint_explanations(graph, questions, {qa_id: submission})
    assert after["decoder_available"]
    assert after["supporting_path_validity"] == 1.0
    assert rows[0]["generation_status"] == "parsed"

    submission["ended_with_eos"] = False
    after, rows = score_checkpoint_explanations(graph, questions, {qa_id: submission})
    assert after["supporting_path_validity"] == 0.0
    assert rows[0]["generation_status"] == "missing_eos"


def test_exact_paired_test_uses_discordant_cases():
    assert exact_paired_p_value(0, 0) == 1.0
    assert exact_paired_p_value(4, 0) == pytest.approx(0.125)
    assert exact_paired_p_value(0, 4) == exact_paired_p_value(4, 0)
    assert exact_paired_p_value(10, 10) == 1.0
