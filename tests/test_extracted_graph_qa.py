import json
from pathlib import Path

import pytest

from src.evaluation.extracted_graph_qa import run_extracted_graph_qa


_MANIFEST = Path(__file__).parent / "fixtures" / "extracted_graph_qa" / "manifest.json"


def test_paired_qa_measures_extraction_loss_and_exports_evidence(tmp_path):
    report = run_extracted_graph_qa(_MANIFEST, output_dir=tmp_path)

    assert report["gold_metrics"]["exact_match_accuracy"] == 1.0
    assert report["extracted_metrics"]["exact_match_accuracy"] == 0.2
    assert report["exact_match_accuracy_drop"] == pytest.approx(0.8)
    assert report["fact_counts"] == {"gold": 6, "extracted": 3}
    assert report["outcome_counts"] == {
        "exact_match": 1,
        "partial_answer_set": 1,
        "no_reachable_answer": 1,
        "missing_seed_no_answer": 1,
        "spurious_answers": 1,
    }
    assert report["extraction_failure_counts"] == {"event:unsupported_event_record": 3}
    assert len(report["input_sha256"]) == 5
    assert json.loads((tmp_path / "report.json").read_text()) == report
    pairs = json.loads((tmp_path / "paired_predictions.json").read_text())
    evidence = json.loads((tmp_path / "graph_evidence.json").read_text())
    assert pairs[-1]["spurious_answer_ids"] == ["harbor"]
    witness = next(
        path for path in pairs[-1]["extracted"]["witness_paths"] if path["answer_id"] == "harbor"
    )
    record, = evidence["evidence_by_fact_id"][witness["fact_ids"][0]]
    assert record["timestamp"]["date"] == "2024-06-10"
    assert record["provenance"]["locator"] == "record:2"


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
