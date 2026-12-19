import hashlib
import json
from pathlib import Path

import pytest

from src.evaluation.extracted_graph_qa import run_extracted_graph_qa


_MANIFEST = Path(__file__).parent / "fixtures" / "extracted_graph_qa" / "manifest.json"


def test_paired_qa_measures_extraction_loss_and_exports_evidence(tmp_path):
    report = run_extracted_graph_qa(_MANIFEST, output_dir=tmp_path)

    assert report["gold_metrics"]["exact_match_accuracy"] == 1.0
    assert report["extracted_metrics"]["exact_match_accuracy"] == 0.6
    assert report["exact_match_accuracy_drop"] == pytest.approx(0.4)
    assert report["fact_counts"] == {"gold": 6, "extracted": 5}
    assert report["outcome_counts"] == {
        "exact_match": 3,
        "missing_seed_no_answer": 1,
        "spurious_answers": 1,
    }
    assert report["extraction_failure_counts"] == {"event:unsupported_event_record": 1}
    assert len(report["input_sha256"]) == 5
    comparison = report["task132_comparison"]
    assert comparison["task_id"] == 132
    assert comparison["metrics"]["answer"]["extracted_exact_match_accuracy"] == 0.6
    assert comparison["metrics"]["graph_coverage"]["gold_fact_count"] == 6
    explanation = comparison["metrics"]["explanation"]
    assert explanation["status"] == "evaluated"
    assert explanation["gold_graph"]["factual_edge_support"] == 1.0
    assert explanation["extracted_graph"]["factual_edge_support"] == pytest.approx(6 / 7)
    assert explanation["extracted_graph"]["supporting_path_validity"] == pytest.approx(5 / 6)
    missing_seed_explanation = next(
        row for row in explanation["per_answer"] if row["qa_id"] == "missing_seed"
    )
    assert missing_seed_explanation["extracted_graph_evaluation"]["path_failure_reasons"] == [
        "unsupported_edge"
    ]
    assert missing_seed_explanation["gold_reference_path"][0]["extracted_graph_fact"] is None
    assert comparison["stage_attribution"][1]["status"] == "not_separately_measured"
    failure = comparison["representative_examples"]["failure"]
    assert failure["outcome"] == "spurious_answers"
    assert failure["explanation_comparisons"]
    record = failure["extracted_witnesses"][0]["steps"][0]["extraction_records"][0]
    assert record["provenance"]["locator"] == "record:2"
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert (
        (tmp_path / "report.json.sha256").read_text().strip()
        == hashlib.sha256((tmp_path / "report.json").read_bytes()).hexdigest()
    )
    pairs = json.loads((tmp_path / "paired_predictions.json").read_text())
    evidence = json.loads((tmp_path / "graph_evidence.json").read_text())
    assert (
        report["artifact_sha256"]["paired_predictions.json"]
        == hashlib.sha256((tmp_path / "paired_predictions.json").read_bytes()).hexdigest()
    )
    assert (
        report["artifact_sha256"]["graph_evidence.json"]
        == hashlib.sha256((tmp_path / "graph_evidence.json").read_bytes()).hexdigest()
    )
    assert pairs[-1]["spurious_answer_ids"] == ["harbor"]
    witness = next(
        path for path in pairs[-1]["extracted"]["witness_paths"] if path["answer_id"] == "harbor"
    )
    record, = evidence["evidence_by_fact_id"][witness["fact_ids"][0]]
    assert record["timestamp"]["date"] == "2024-06-10"
    assert record["provenance"]["locator"] == "record:2"
    repeated = run_extracted_graph_qa(_MANIFEST, output_dir=tmp_path / "repeat")
    assert repeated == report
    assert (tmp_path / "repeat" / "report.json").read_bytes() == (
        tmp_path / "report.json"
    ).read_bytes()


def test_aborts_if_gold_graph_does_not_match_labels(tmp_path):
    fixture_dir = _MANIFEST.parent
    manifest = json.loads(_MANIFEST.read_text())
    manifest["gold_facts"] = str(fixture_dir / "gold_facts.json")
    manifest["questions"] = "questions.json"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    questions = json.loads((fixture_dir / "questions.json").read_text())
    questions[0]["accepted_answer_ids"] = ["wrong"]
    (tmp_path / "questions.json").write_text(json.dumps(questions))

    destination = tmp_path / "output"
    with pytest.raises(ValueError, match="gold graph does not reproduce"):
        run_extracted_graph_qa(tmp_path / "manifest.json", output_dir=destination)
    assert not destination.exists()
