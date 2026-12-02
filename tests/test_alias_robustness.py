import json
import hashlib

from src.evaluation.alias_robustness import (
    AMBIGUITIES,
    apply_entity_aliases,
    apply_systematic_ambiguity,
    build_alias_map,
    build_task88_robustness_report,
    run_task88_robustness,
)


def _qa():
    return [
        {
            "qa_id": "q1",
            "question": "Which entity was reached from Alice by consults with by 2020-12-31?",
            "seed_entity_ids": ["alice"],
            "seed_entity_label": "Alice",
            "relation_sequence": ["r1"],
            "relation_labels": {"r1": "consults with"},
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2020-12-31",
            },
            "accepted_answer_ids": ["bob"],
        }
    ]


def _prediction(answer="bob"):
    return [
        {
            "qa_id": "q1",
            "status": "ok",
            "predicted_answer_ids": [answer],
        }
    ]


def test_alias_and_ambiguity_variants_preserve_answers_and_temporal_fields():
    qa = _qa()
    aliases = build_alias_map([], {"alice": ["Alice", "ALice Smith"]})
    aliased = apply_entity_aliases(qa, aliases)
    assert aliased[0]["accepted_answer_ids"] == ["bob"]
    assert aliased[0]["answer_set_before_alias"] == ["bob"]
    assert aliased[0]["temporal_constraint_before_alias"] == qa[0]["temporal_constraint"]
    assert "Alice" not in aliased[0]["question"] or "ALice Smith" in aliased[0]["question"]

    for ambiguity in AMBIGUITIES:
        variant = apply_systematic_ambiguity(qa, ambiguity_type=ambiguity)
        assert variant[0]["accepted_answer_ids"] == ["bob"]
        assert variant[0]["answer_set_before_ambiguity"] == ["bob"]
        assert variant[0]["temporal_constraint"] == qa[0]["temporal_constraint"]


def test_task88_report_pairs_baseline_with_alias_and_ambiguity_metrics():
    qa = _qa()
    alias_qa = apply_entity_aliases(qa, {"alice": ["Alice", "Alice Smith"]})
    ambiguity_qa = apply_systematic_ambiguity(qa)

    report = build_task88_robustness_report(
        qa,
        _prediction(),
        _prediction("wrong"),
        _prediction(),
        alias_qa_records=alias_qa,
        ambiguity_qa_records=ambiguity_qa,
    )

    assert report["task_id"] == 88
    assert report["baseline_metrics"]["aggregate"]["exact_match_accuracy"] == 1.0
    assert report["entity_alias_metrics"]["aggregate"]["exact_match_accuracy"] == 0.0
    assert report["linguistic_ambiguity_metrics"]["aggregate"]["exact_match_accuracy"] == 1.0
    assert report["paired_delta"]["aggregate"]["entity_alias"]["exact_match_accuracy"] == -1.0
    assert report["failure_samples"]["aggregate"]["entity_alias"][0]["qa_id"] == "q1"
    assert report["answer_preservation"]["entity_alias"] is True


def test_task88_exports_versioned_artifacts(tmp_path):
    qa = _qa()
    alias_qa = apply_entity_aliases(qa, {"alice": ["Alice Smith"]})
    ambiguity_qa = apply_systematic_ambiguity(qa)
    report = run_task88_robustness(
        qa_records=qa,
        baseline_predictions=_prediction(),
        alias_predictions=_prediction(),
        ambiguity_predictions=_prediction(),
        alias_qa_records=alias_qa,
        ambiguity_qa_records=ambiguity_qa,
        output_dir=tmp_path,
    )

    assert report["task_id"] == 88
    assert (tmp_path / "task88_alias_robustness.json").is_file()
    assert (tmp_path / "task88_alias_robustness.json.sha256").is_file()
    assert (tmp_path / "task88_alias_robustness.md").is_file()
    json_path = tmp_path / "task88_alias_robustness.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    expected = hashlib.sha256(json_path.read_bytes()).hexdigest()
    assert (
        tmp_path / "task88_alias_robustness.json.sha256"
    ).read_text(encoding="ascii").strip() == expected


def test_task88_reports_each_ambiguity_type_separately():
    qa = _qa()
    alias_qa = apply_entity_aliases(qa, {"alice": ["Alice Smith"]})
    ambiguity_by_type = {
        ambiguity: apply_systematic_ambiguity(
            qa,
            ambiguity_type=ambiguity,
        )
        for ambiguity in AMBIGUITIES
    }
    ambiguity_predictions = {
        "aggregate": {
            ambiguity: _prediction()
            for ambiguity in AMBIGUITIES
        }
    }

    report = build_task88_robustness_report(
        qa,
        {"aggregate": _prediction()},
        {"aggregate": _prediction()},
        ambiguity_predictions,
        alias_qa_records=alias_qa,
        ambiguity_qa_by_type=ambiguity_by_type,
    )

    assert set(report["linguistic_ambiguity_metrics_by_type"]["aggregate"]) == set(
        AMBIGUITIES
    )
