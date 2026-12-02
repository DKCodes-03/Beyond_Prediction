import json

from src.evaluation.linguistic_realizations import (
    build_task85_realization_report,
    export_distribution_statistics,
    run_task85_linguistic_realizations,
    validate_linguistic_realizations,
)


def _qa_records():
    return [
        {
            "qa_id": "q1",
            "seed_entity_ids": ["Alice"],
            "seed_entity_label": "Alice",
            "relation_sequence": ["r1", "r2"],
            "relation_labels": {
                "r1": "consulted with",
                "r2": "provided aid to",
            },
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2020-12-31",
            },
            "accepted_answer_ids": ["gold"],
            "question": "Original graph question",
        },
        {
            "qa_id": "q2",
            "seed_entity_ids": ["Bob"],
            "seed_entity_label": "Bob",
            "relation_sequence": ["r3"],
            "relation_labels": {"r3": "made a statement to"},
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2021-01-31",
            },
            "temporal_conflict": {"present": True, "conflict_count": 1},
            "accepted_answer_ids": ["valid"],
        },
    ]


def test_task85_generates_deterministic_realizations_and_preserves_answers():
    first = build_task85_realization_report(_qa_records(), seed=85)
    second = build_task85_realization_report(_qa_records(), seed=85)

    assert first == second
    assert first["semantic_equivalence"]["status"] == "verified"
    assert first["realization_count"] == 18
    for record in first["qa_records"]:
        assert record["accepted_answer_ids"] == record["answer_set_before_realization"]
        assert set(record["linguistic_realizations"]) == {
            "direct",
            "evidence_focused",
            "clue_style",
        }
        for realizations in record["linguistic_realizations"].values():
            assert len(realizations) == 3
            assert len(set(realizations)) == 3
            for relation in record["relation_sequence"]:
                assert all(relation not in text for text in realizations)


def test_task85_semantic_validation_rejects_answer_and_cutoff_changes():
    report = build_task85_realization_report(_qa_records(), seed=85)
    record = report["qa_records"][0]
    record["accepted_answer_ids"] = ["changed"]
    validation = validate_linguistic_realizations([record])
    assert validation["status"] == "failed"
    assert any("answer set" in error for error in validation["errors"])

    record["accepted_answer_ids"] = ["gold"]
    first = next(iter(record["linguistic_realizations"].values()))
    record["linguistic_realizations"]["direct"] = [
        text.replace("2020-12-31", "2020-12-30")
        for text in record["linguistic_realizations"]["direct"]
    ]
    validation = validate_linguistic_realizations([record])
    assert validation["status"] == "failed"
    assert any("temporal cutoff" in error for error in validation["errors"])


def test_task85_exports_distribution_artifacts(tmp_path):
    qa = _qa_records()
    report = run_task85_linguistic_realizations(
        qa_records=qa,
        output_dir=tmp_path,
        seed=85,
    )

    assert (tmp_path / "task85_linguistic_realizations.json").is_file()
    assert (tmp_path / "task85_realization_distribution.json").is_file()
    assert (tmp_path / "task85_linguistic_realizations.md").is_file()

    distribution = export_distribution_statistics(report["qa_records"])
    assert sum(distribution["family_counts"].values()) == 18
    assert sum(distribution["question_type_counts"].values()) == 2

    payload = json.loads(
        (tmp_path / "task85_realization_distribution.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["realization_count"] == 18
