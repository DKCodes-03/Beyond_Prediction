import json
from pathlib import Path

import pytest

from src.evaluation.explanation_benchmark import (
    build_explanation_benchmark,
    load_explanation_graph,
)
from src.evaluation.explanation_metrics_report import build_explanation_metrics_report


_FIXTURE = Path(__file__).parent / "fixtures" / "extracted_graph_qa"


@pytest.fixture
def inputs():
    graph = load_explanation_graph(_FIXTURE / "gold_facts.json")
    questions = json.loads((_FIXTURE / "questions.json").read_text(encoding="utf-8"))
    benchmark = build_explanation_benchmark(graph, questions)
    return graph, questions, benchmark


def test_mixed_submissions_keep_edge_time_path_and_missing_metrics_separate(inputs):
    submissions = json.loads(
        (_FIXTURE / "explanation_submissions.json").read_text(encoding="utf-8")
    )
    report = build_explanation_metrics_report(*inputs, submissions)

    assert report == build_explanation_metrics_report(*inputs, submissions)
    assert report["submitted_explanation_count"] == 4
    assert report["missing_explanation_count"] == 2
    assert report["metrics"]["factual_edge_support"] == 0.75
    assert report["metrics"]["temporal_consistency"] == 0.75
    assert report["metrics"]["supporting_path_validity"] == pytest.approx(2 / 6)
    assert report["path_failure_counts"] == {
        "missing_explanation": 2,
        "unsupported_edge": 1,
        "temporal_violation": 1,
        "wrong_answer_endpoint": 1,
    }
    rows = {
        (row["qa_id"], row["answer_id"]): row
        for row in report["metrics"]["per_explanation"]
    }
    assert rows["partial_meeting_list", "riverdale"]["supporting_path_valid"]
    assert not rows["partial_meeting_list", "oak"]["supporting_path_valid"]
    assert not rows["two_hop_path_loss", "hill"]["submission_present"]


def test_reference_paths_pass_and_absent_paths_remain_in_denominator(inputs):
    references = inputs[2]["references"]
    perfect = build_explanation_metrics_report(*inputs, references)
    missing = build_explanation_metrics_report(*inputs, [])

    for metric in ("factual_edge_support", "temporal_consistency", "supporting_path_validity"):
        assert perfect["metrics"][metric] == 1.0
        assert missing["metrics"][metric] == 0.0
    assert missing["metrics"]["explanation_count"] == 6
    assert missing["metrics"]["claimed_edge_count"] == 0
    assert missing["path_failure_counts"] == {"missing_explanation": 6}


def test_rejects_duplicate_and_unexpected_answer_pairs(inputs):
    record = inputs[2]["references"][0]
    with pytest.raises(ValueError, match="duplicate explanation submission"):
        build_explanation_metrics_report(*inputs, [record, record])
    with pytest.raises(ValueError, match="unexpected QA/answer pair"):
        build_explanation_metrics_report(*inputs, [{**record, "answer_id": "unknown"}])
