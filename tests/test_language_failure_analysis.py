import hashlib
import json

import pytest

from src.evaluation.language_failure_analysis import (
    build_task89_report,
    run_task89_analysis,
)


FAMILIES = ("direct", "evidence_focused", "clue_style")


def _qa(question="Who was reached?"):
    return [{
        "qa_id": "q1",
        "question": question,
        "accepted_answer_ids": ["answer"],
    }]


def _prediction(answer="answer", candidates=("answer",), status="ok"):
    return [{
        "qa_id": "q1",
        "status": status,
        "predicted_answer_ids": [answer] if status == "ok" else [],
        "answer_scores": [{"answer_id": value, "score": 1.0} for value in candidates],
    }]


def _report(graph_prediction, natural_prediction, task70_report=None):
    return build_task89_report(
        _qa(),
        {family: _qa(f"{family} question") for family in FAMILIES},
        {"run1": graph_prediction},
        {"run1": {family: natural_prediction for family in FAMILIES}},
        task70_report=task70_report,
    )


def _task70_report():
    retrieval_example = {
        "qa_id": "q1",
        "category": "retrieval_failure",
        "question": "Who was reached?",
        "accepted_answer_ids": ["answer"],
        "predicted_answer_ids": [],
        "candidate_answer_ids": [],
        "candidate_miss": True,
        "candidate_count": 0,
        "evidence_availability": "partial",
        "supporting_path_coverage": 0.5,
        "status": "no_candidates",
    }
    reasoning_example = {
        "qa_id": "q1",
        "category": "reasoning_failure",
        "question": "Who was reached?",
        "accepted_answer_ids": ["answer"],
        "predicted_answer_ids": ["wrong"],
        "candidate_answer_ids": ["answer", "wrong"],
        "candidate_miss": False,
        "candidate_count": 2,
        "evidence_availability": "complete",
        "supporting_path_coverage": 1.0,
        "status": "ok",
    }
    return {
        "status": "complete",
        "qa_count": 1,
        "example_count": 2,
        "category_summary": {
            "counts": {
                "correct": 0,
                "retrieval_failure": 1,
                "reasoning_failure": 1,
                "answer_generation_failure": 0,
            }
        },
        "run_analyses": [
            {
                "run_id": "node_limited__model__seed_17",
                "retrieval_condition": "node_limited",
                "category_counts": {
                    "correct": 0,
                    "retrieval_failure": 1,
                    "reasoning_failure": 0,
                    "answer_generation_failure": 0,
                },
                "examples": [retrieval_example],
            },
            {
                "run_id": "node_limited__model__seed_23",
                "retrieval_condition": "node_limited",
                "category_counts": {
                    "correct": 0,
                    "retrieval_failure": 0,
                    "reasoning_failure": 1,
                    "answer_generation_failure": 0,
                },
                "examples": [reasoning_example],
            },
        ],
    }


@pytest.mark.parametrize(
    ("graph_prediction", "natural_prediction", "expected"),
    [
        (_prediction(), _prediction(), "correct"),
        (_prediction(), _prediction("wrong"), "language_understanding_failure"),
        (
            _prediction("wrong"),
            _prediction("wrong"),
            "graph_reasoning_failure",
        ),
        (
            _prediction("wrong", candidates=("wrong",)),
            _prediction("wrong", candidates=("wrong",)),
            "retrieval_failure",
        ),
        (
            _prediction(status="model_error"),
            _prediction(),
            "model_failure",
        ),
    ],
)
def test_task89_attributes_paired_failures(
    graph_prediction, natural_prediction, expected
):
    report = _report(graph_prediction, natural_prediction)
    assert report["aggregate"]["category_counts"][expected] == 3
    assert report["aggregate"]["example_count"] == 3


def test_task89_rejects_changed_answers_and_candidate_pools():
    natural_qa = {family: _qa() for family in FAMILIES}
    natural_qa["direct"][0]["accepted_answer_ids"] = ["different"]
    with pytest.raises(ValueError, match="changed its accepted answers"):
        build_task89_report(
            _qa(),
            natural_qa,
            {"run1": _prediction()},
            {"run1": {family: _prediction() for family in FAMILIES}},
        )

    with pytest.raises(ValueError, match="candidate pools differ"):
        _report(_prediction(), _prediction(candidates=("answer", "other")))


def test_task89_adds_constrained_retrieval_and_reasoning_examples():
    report = _report(_prediction(), _prediction(), _task70_report())
    task70 = report["retrieval_reasoning_analysis"]
    assert task70["example_count"] == 2
    assert task70["aggregate"]["category_counts"]["retrieval_failure"] == 1
    assert task70["aggregate"]["category_counts"]["graph_reasoning_failure"] == 1
    assert report["representative_examples"]["retrieval_failure"][0][
        "source_cohort"
    ] == "task70_constrained_retrieval"
    assert report["representative_examples"]["graph_reasoning_failure"][0][
        "supporting_path_coverage"
    ] == 1.0


def test_task89_reclassifies_partial_gold_candidate_coverage_as_retrieval():
    graph_qa = _qa()
    graph_qa[0]["accepted_answer_ids"] = ["answer", "answer2"]
    natural_qa = {
        family: [dict(graph_qa[0], question=f"{family} question")]
        for family in FAMILIES
    }
    task70 = _task70_report()
    retrieval_example = task70["run_analyses"][0]["examples"][0]
    retrieval_example["accepted_answer_ids"] = ["answer", "answer2"]
    partial_candidate_example = task70["run_analyses"][1]["examples"][0]
    partial_candidate_example["accepted_answer_ids"] = ["answer", "answer2"]
    partial_candidate_example["candidate_answer_ids"] = ["answer", "wrong"]
    partial_candidate_example["predicted_answer_ids"] = ["wrong"]
    partial_candidate_example["candidate_count"] = 2
    partial_candidate_example["candidate_miss"] = False

    graph_prediction = [{
        "qa_id": "q1",
        "status": "ok",
        "predicted_answer_ids": ["answer", "answer2"],
        "answer_scores": [
            {"answer_id": "answer", "score": 1.0},
            {"answer_id": "answer2", "score": 0.9},
        ],
    }]
    report = build_task89_report(
        graph_qa,
        natural_qa,
        {"run1": graph_prediction},
        {"run1": {family: graph_prediction for family in FAMILIES}},
        task70_report=task70,
    )
    analysis = report["retrieval_reasoning_analysis"]
    assert analysis["task70_source_category_counts"]["reasoning_failure"] == 1
    assert analysis["aggregate"]["category_counts"]["retrieval_failure"] == 2
    assert analysis["aggregate"]["category_counts"]["graph_reasoning_failure"] == 0
    assert analysis["failure_subtype_counts"]["retrieval_failure"] == {
        "empty_candidate_pool": 1,
        "partial_candidate_coverage": 1,
    }
    assert analysis["representative_failures"]["retrieval_failure"][-1][
        "missing_candidate_answer_ids"
    ] == ["answer2"]
    assert analysis["representative_failures_by_subtype"]["retrieval_failure"][
        "partial_candidate_coverage"
    ][0]["missing_candidate_answer_ids"] == ["answer2"]


def test_task89_loads_task87_artifacts_and_writes_checksummed_report(tmp_path):
    task87 = tmp_path / "task87"
    (task87 / "graph_derived_predictions").mkdir(parents=True)
    for family in FAMILIES:
        (task87 / "natural_language_predictions" / family).mkdir(parents=True)
    (task87 / "graph_derived_qa.json").write_text(
        json.dumps(_qa()), encoding="utf-8"
    )
    (task87 / "natural_language_qa.json").write_text(
        json.dumps({family: _qa() for family in FAMILIES}), encoding="utf-8"
    )
    task70_path = tmp_path / "task70_error_analysis.json"
    task70_path.write_text(json.dumps(_task70_report()), encoding="utf-8")
    prediction = _prediction()
    (task87 / "graph_derived_predictions" / "run1.json").write_text(
        json.dumps(prediction), encoding="utf-8"
    )
    for family in FAMILIES:
        (task87 / "natural_language_predictions" / family / "run1.json").write_text(
            json.dumps(prediction), encoding="utf-8"
        )

    output = tmp_path / "task89"
    report = run_task89_analysis(
        task87,
        output_dir=output,
        task70_error_report=task70_path,
    )
    json_path = output / "task89_language_failure_analysis.json"
    checksum = output / "task89_language_failure_analysis.json.sha256"
    assert report["task_id"] == 89
    assert report["aggregate"]["category_counts"]["correct"] == 3
    saved_report = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_report["example_count"] == 3
    assert saved_report["retrieval_reasoning_analysis"]["example_count"] == 2
    assert "Representative failure examples" in (
        output / "task89_language_failure_analysis.md"
    ).read_text(encoding="utf-8")
    assert checksum.read_text(encoding="ascii").strip() == hashlib.sha256(
        json_path.read_bytes()
    ).hexdigest()
    assert (output / "task89_language_failure_analysis.md").is_file()
