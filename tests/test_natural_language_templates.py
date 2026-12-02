from src.evaluation.natural_language_templates import (
    design_natural_language_templates,
    export_template_review_bundle,
    generate_natural_language_paraphrases,
    record_template_human_review,
    render_paraphrase,
    validate_natural_language_templates,
)


def test_task84_templates_cover_three_families_and_question_types():
    registry = design_natural_language_templates()

    assert registry["status"] == "designed"
    assert set(registry["template_families"]) >= {
        "direct",
        "evidence_focused",
        "clue_style",
    }
    assert set(registry["question_types"]) == {
        "one_hop",
        "two_hop",
        "multi_hop",
        "temporal_conflict",
    }
    assert all(
        count >= 3
        for family in registry["template_families"]
        for count in registry["family_variant_counts"][family].values()
    )
    assert registry["sha256"]


def test_task84_generation_preserves_answers_and_hides_relation_ids():
    qa = [
        {
            "qa_id": "q1",
            "seed_entity_ids": ["Alice"],
            "seed_entity_label": "Alice",
            "relation_sequence": ["r1", "r2"],
            "relation_labels": {"r1": "consulted with", "r2": "provided aid to"},
            "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
            "accepted_answer_ids": ["gold"],
            "question": "Which entity is reached from Alice by relation r1 followed by r2?",
        },
        {
            "qa_id": "q2",
            "seed_entity_ids": ["Bob"],
            "seed_entity_label": "Bob",
            "relation_sequence": ["r3"],
            "relation_labels": {"r3": "made a statement to"},
            "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2021-01-31"},
            "temporal_conflict": {"present": True, "conflict_count": 1},
            "accepted_answer_ids": ["valid"],
        },
    ]

    first = generate_natural_language_paraphrases(qa, seed=84)
    second = generate_natural_language_paraphrases(qa, seed=84)

    assert first == second
    assert first["template_registry"]["template_version"]
    assert len(first["human_check_sample"]) == 2
    assert validate_natural_language_templates(first["qa_records"])["status"] == "verified"
    for record in first["qa_records"]:
        assert set(record["paraphrased_question"]) == {
            "direct",
            "evidence_focused",
            "clue_style",
        }
        assert record["accepted_answer_ids"]
        for relation in record["relation_sequence"]:
            for realization in record["paraphrased_question"].values():
                assert relation not in realization


def test_task84_render_rejects_unknown_family():
    try:
        render_paraphrase(
            {"relation_sequence": ["r"], "seed_entity_ids": ["s"]},
            "unknown",
        )
    except ValueError as exc:
        assert "unknown" in str(exc)
    else:
        raise AssertionError("unknown template family should be rejected")


def test_task84_exports_review_bundle_and_records_complete_approval(tmp_path):
    export = export_template_review_bundle(tmp_path)

    assert export["status"] == "pending_human_review"
    assert export["review_item_count"] == 4
    assert (tmp_path / "task84_template_review.json").is_file()
    assert (tmp_path / "task84_template_review.md").is_file()

    import json

    review = json.loads(
        (tmp_path / "task84_template_review.json").read_text(encoding="utf-8")
    )
    decisions = [
        {
            "qa_id": item["qa_id"],
            "review_status": "approved",
            "graph_relation_identifiers_absent": True,
            "hop_counts_not_explicit": True,
            "human_readable": True,
            "meaningful_historical_relationship": True,
            "answer_set_unchanged": True,
            "temporal_constraints_preserved": True,
            "task_describable_without_graph_schema": True,
            "reviewer_notes": "Reviewed.",
        }
        for item in review["review_items"]
    ]
    completed = record_template_human_review(
        tmp_path / "task84_template_review.json",
        decisions,
        reviewer="Human Reviewer",
    )
    assert completed["status"] == "approved"
    assert completed["human_check"]["status"] == "verified"


def test_task84_records_approval_with_comments(tmp_path):
    export = export_template_review_bundle(tmp_path)
    import json

    review = json.loads(
        (tmp_path / "task84_template_review.json").read_text(encoding="utf-8")
    )
    decisions = [
        {
            "qa_id": item["qa_id"],
            "review_status": (
                "approved_with_comments"
                if item["qa_id"] == "task84_review_03"
                else "approved"
            ),
            "graph_relation_identifiers_absent": True,
            "hop_counts_not_explicit": True,
            "human_readable": True,
            "meaningful_historical_relationship": True,
            "answer_set_unchanged": True,
            "temporal_constraints_preserved": True,
            "task_describable_without_graph_schema": True,
            "reviewer_notes": "Accepted with recorded notes.",
        }
        for item in review["review_items"]
    ]
    completed = record_template_human_review(
        tmp_path / "task84_template_review.json",
        decisions,
        reviewer="Human Reviewer",
    )
    assert completed["human_check"]["status"] == "verified"
    assert completed["status"] == "approved_with_comments"


def test_task84_validation_rejects_missing_cutoff_and_answer_changes():
    record = {
        "qa_id": "q_validation",
        "relation_sequence": ["r1"],
        "relation_labels": {"r1": "consulted with"},
        "temporal_constraint": {"cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["gold"],
        "answer_set_before_paraphrase": ["gold"],
        "paraphrased_question": {
            "direct": "Which entity is associated with Northwind?",
        },
    }
    validation = validate_natural_language_templates([record])
    assert validation["status"] == "failed"
    assert any("temporal cutoff" in error for error in validation["errors"])

    record["paraphrased_question"]["direct"] = (
        "Which entity is associated with Northwind through evidence by 2020-12-31?"
    )
    record["accepted_answer_ids"] = ["changed"]
    validation = validate_natural_language_templates([record])
    assert validation["status"] == "failed"
    assert any("answer set" in error for error in validation["errors"])


def test_task84_validation_requires_semantic_relation_labels():
    record = {
        "qa_id": "q_missing_labels",
        "relation_sequence": ["Consult"],
        "temporal_constraint": {"cutoff_date": "2013-01-01"},
        "accepted_answer_ids": ["Turkey"],
        "answer_set_before_paraphrase": ["Turkey"],
        "paraphrased_question": {
            "direct": "Which entity consulted with Syria by 2013-01-01?",
        },
    }
    validation = validate_natural_language_templates([record])
    assert validation["status"] == "failed"
    assert any("semantic relation_labels" in error for error in validation["errors"])
