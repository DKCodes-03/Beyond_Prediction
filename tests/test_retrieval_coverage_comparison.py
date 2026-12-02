import json
import hashlib
import pytest

from src.evaluation.retrieval_coverage_comparison import (
    build_task90_comparison_report,
    run_task90_comparison,
)
from src.evaluation.evaluate_answers import export_predictions


def _qa():
    return [{
        "qa_id": "q1",
        "question": "Which entity follows r1 from s1?",
        "accepted_answer_ids": ["gold"],
        "supporting_path_fact_ids": ["f1"],
    }]


def _natural_qa():
    from src.ingestion.natural_language_qa import PARAPHRASE_FAMILIES

    return {
        family: [{
            "qa_id": "q1",
            "question": f"{family} question",
            "accepted_answer_ids": ["gold"],
            "supporting_path_fact_ids": ["f1"],
        }]
        for family in PARAPHRASE_FAMILIES
    }


def _prediction(candidate="gold", retrieved=("f1",)):
    return [{
        "qa_id": "q1",
        "candidate_answer_ids": [candidate],
        "retrieved_fact_ids": list(retrieved),
    }]


def test_task90_compares_candidate_and_supporting_path_coverage():
    natural = _natural_qa()
    report = build_task90_comparison_report(
        _qa(),
        natural,
        {"run1": _prediction()},
        {"run1": {
            family: _prediction(
                candidate="wrong" if family == "clue_style" else "gold",
                retrieved=() if family == "evidence_focused" else ("f1",),
            )
            for family in natural
        }},
    )

    assert report["task_id"] == 90
    assert report["qa_count"] == 1
    assert report["structured_retrieval"]["run1"]["candidate_recall"][
        "candidate_recall"
    ] == 1.0
    assert report["natural_language_retrieval"]["run1"]["evidence_focused"][
        "supporting_path_coverage"
    ]["coverage_rate"] == 0.0
    assert report["structured_minus_natural"]["run1"]["overall"][
        "candidate_recall"
    ] == pytest.approx(1 / 3)


def test_task90_exports_checksummed_artifacts(tmp_path):
    report = run_task90_comparison(
        _qa(),
        _natural_qa(),
        {"run1": _prediction()},
        {"run1": {family: _prediction() for family in _natural_qa()}},
        output_dir=tmp_path,
    )

    json_path = tmp_path / "task90_retrieval_coverage_comparison.json"
    markdown_path = tmp_path / "task90_retrieval_coverage_comparison.md"
    sha_path = json_path.with_name(json_path.name + ".sha256")
    assert json_path.is_file()
    assert markdown_path.is_file()
    assert sha_path.read_text(encoding="ascii").strip() == hashlib.sha256(
        json_path.read_bytes()
    ).hexdigest()
    assert json.loads(json_path.read_text(encoding="utf-8"))["task_id"] == 90
    assert report["markdown_path"].endswith(
        "task90_retrieval_coverage_comparison.md"
    )


def test_task87_prediction_exports_retrieval_diagnostics(tmp_path):
    path = export_predictions(
        [{
            "qa_id": "q1",
            "model_variant": "baseline",
            "status": "ok",
            "predicted_answer_ids": ["gold"],
            "answer_scores": [{"answer_id": "gold", "score": 1.0}],
            "candidate_answer_ids": ["gold"],
            "retrieved_fact_ids": ["f1"],
        }],
        tmp_path / "prediction.json",
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["candidate_answer_ids"] == ["gold"]
    assert saved[0]["retrieved_fact_ids"] == ["f1"]
