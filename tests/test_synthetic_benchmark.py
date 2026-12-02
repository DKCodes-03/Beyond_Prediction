import hashlib
import json

import pytest

from src.evaluation.synthetic_benchmark import (
    design_synthetic_benchmark,
    generate_distractor_paths,
    generate_harder_synthetic_benchmark,
    generate_temporal_conflict_questions,
    prepare_fact_scale_samples,
    run_synthetic_benchmark,
    run_fact_scale_sample_preparation,
    validate_distractor_paths,
    validate_temporal_conflict_questions,
    export_temporal_conflict_counts_by_split,
    generate_candidate_density_slices,
    generate_ambiguity_slices,
    validate_candidate_density_and_ambiguity_slices,
    export_slice_distribution_counts,
)


def test_distractor_paths_are_valid_different_and_preserve_answers():
    facts = [
        {"fact_id": "f1", "subject_id": "s", "relation_id": "r1", "object_id": "a", "timestamp": "2020-01-01", "source_id": "test"},
        {"fact_id": "f2", "subject_id": "a", "relation_id": "r2", "object_id": "gold", "timestamp": "2020-01-02", "source_id": "test"},
        {"fact_id": "f3", "subject_id": "s", "relation_id": "r1", "object_id": "b", "timestamp": "2020-01-01", "source_id": "test"},
        {"fact_id": "f4", "subject_id": "b", "relation_id": "r2", "object_id": "wrong", "timestamp": "2020-01-02", "source_id": "test"},
    ]
    qa = [{
        "qa_id": "q1",
        "seed_entity_ids": ["s"],
        "relation_sequence": ["r1", "r2"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["gold"],
        "supporting_path_fact_ids": ["f1", "f2"],
    }]

    first = generate_distractor_paths(facts, qa, seed=77)
    second = generate_distractor_paths(facts, qa, seed=77)
    assert first == second
    record = first["qa_records"][0]
    assert record["accepted_answer_ids"] == ["gold"]
    assert record["distractor_paths"]
    distractor = record["distractor_paths"][0]
    assert distractor["hop_count"] == 2
    assert distractor["relation_sequence"] == ["r1", "r2"]
    assert tuple(distractor["path_fact_ids"]) not in {
        tuple(record["supporting_path_fact_ids"])
    }

    validation = validate_distractor_paths(facts, first["qa_records"])
    assert validation["status"] == "verified"


def test_distractor_validation_rejects_duplicate_or_cutoff_invalid_paths():
    facts = [
        {"fact_id": "f1", "subject_id": "s", "relation_id": "r1", "object_id": "gold", "timestamp": "2020-01-01", "source_id": "test"},
        {"fact_id": "f2", "subject_id": "s", "relation_id": "r1", "object_id": "wrong", "timestamp": "2021-01-01", "source_id": "test"},
    ]
    qa = [{
        "qa_id": "q1",
        "seed_entity_ids": ["s"],
        "relation_sequence": ["r1"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["gold"],
        "supporting_path_fact_ids": ["f1"],
        "distractor_paths": [
            {"path_fact_ids": ["f1"], "relation_sequence": ["r1"], "hop_count": 1,
             "structural_characteristic": "same_relation_sequence", "explicit_temporal_violation": False},
        ],
    }]
    duplicate = validate_distractor_paths(facts, qa)
    assert duplicate["status"] == "failed"

    qa[0]["distractor_paths"][0]["path_fact_ids"] = ["f2"]
    cutoff_invalid = validate_distractor_paths(facts, qa)
    assert cutoff_invalid["status"] == "failed"


def test_distractor_validation_rejects_gold_endpoint_and_wrong_seed():
    facts = [
        {"fact_id": "f1", "subject_id": "s", "relation_id": "r1", "object_id": "gold", "timestamp": "2020-01-01", "source_id": "test"},
        {"fact_id": "f2", "subject_id": "other", "relation_id": "r1", "object_id": "wrong", "timestamp": "2020-01-01", "source_id": "test"},
    ]
    qa = [{
        "qa_id": "q1",
        "seed_entity_ids": ["s"],
        "relation_sequence": ["r1"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["gold"],
        "supporting_path_fact_ids": [],
        "distractor_paths": [
            {"path_fact_ids": ["f1"], "relation_sequence": ["r1"], "hop_count": 1,
             "structural_characteristic": "same_relation_sequence", "explicit_temporal_violation": False},
            {"path_fact_ids": ["f2"], "relation_sequence": ["r1"], "hop_count": 1,
             "structural_characteristic": "same_relation_sequence", "explicit_temporal_violation": False},
        ],
    }]

    validation = validate_distractor_paths(facts, qa)
    assert validation["status"] == "failed"
    assert any("accepted answer set" in error for error in validation["records"][0]["errors"])
    assert any("declared seed" in error for error in validation["records"][0]["errors"])


def test_temporal_conflict_generation_validates_answers_and_exports_splits():
    facts = [
        {"fact_id": "f1", "subject_id": "s", "relation_id": "r", "object_id": "valid", "timestamp": "2020-01-01", "source_id": "test"},
        {"fact_id": "f2", "subject_id": "s", "relation_id": "r", "object_id": "future", "timestamp": "2022-01-01", "source_id": "test"},
    ]
    qa = [{
        "qa_id": "q_conflict",
        "seed_entity_ids": ["s"],
        "relation_sequence": ["r"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["valid", "future"],
        "supporting_path_fact_ids": ["f1"],
        "split": "train",
    }]

    first = generate_temporal_conflict_questions(facts, qa, seed=78)
    second = generate_temporal_conflict_questions(facts, qa, seed=78)
    assert first == second
    assert len(first["qa_records"]) == 1
    record = first["qa_records"][0]
    assert record["accepted_answer_ids"] == ["valid"]
    assert len(record["candidate_paths"]) >= 2
    assert any(path["violates_cutoff"] for path in record["candidate_paths"])
    assert first["conflict_counts_by_split"] == {"train": 1}
    assert validate_temporal_conflict_questions(facts, first["qa_records"])["status"] == "verified"
    assert export_temporal_conflict_counts_by_split(first["qa_records"]) == {"train": 1}


def test_temporal_conflict_generation_rejects_instances_without_a_violation():
    facts = [
        {"fact_id": "f1", "subject_id": "s", "relation_id": "r", "object_id": "valid", "timestamp": "2020-01-01", "source_id": "test"},
    ]
    qa = [{
        "qa_id": "q_valid_only",
        "seed_entity_ids": ["s"],
        "relation_sequence": ["r"],
        "temporal_constraint": {"operator": "on_or_before", "cutoff_date": "2020-12-31"},
        "accepted_answer_ids": ["valid"],
        "supporting_path_fact_ids": ["f1"],
    }]

    report = generate_temporal_conflict_questions(facts, qa, seed=78)
    assert report["qa_records"] == []
    assert report["rejected_qa_records"][0]["qa_id"] == "q_valid_only"
    assert validate_temporal_conflict_questions(facts, [])["status"] == "failed"


def test_candidate_density_and_supporting_path_slices_are_verified():
    facts = [
        {
            "fact_id": f"f{i}",
            "subject_id": "s",
            "relation_id": "r",
            "object_id": f"entity_{i}",
            "timestamp": "2020-01-01",
            "source_id": "test",
        }
        for i in range(100)
    ]
    qa = [
        {
            "qa_id": f"q{i}",
            "accepted_answer_ids": [f"entity_{i % 100}"],
            "supporting_path_count": (1, 3, 5)[i % 3],
            "seed_entity_ids": ["s"],
            "relation_sequence": ["r"],
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": "2020-12-31",
            },
        }
        for i in range(15)
    ]

    density = generate_candidate_density_slices(facts, qa, seed=79)
    ambiguity = generate_ambiguity_slices(density["qa_records"])
    records = ambiguity["qa_records"]

    assert density["status"] == "verified"
    assert set(density["candidate_density_targets"]) == {5, 10, 25, 50, 100}
    for record in records:
        candidate = record["candidate_density"]
        assert candidate["candidate_count"] == candidate["target"]
        assert len(set(candidate["candidate_entity_ids"])) == candidate["target"]
        assert set(record["accepted_answer_ids"]).issubset(
            set(candidate["candidate_entity_ids"])
        )

    validation = validate_candidate_density_and_ambiguity_slices(records)
    assert validation["status"] == "verified"
    distribution = export_slice_distribution_counts(records)
    assert sum(distribution["candidate_density"].values()) == len(records)
    assert sum(distribution["ambiguity"].values()) == len(records)
    assert set(distribution["ambiguity"]) == {
        "ambiguity_low",
        "ambiguity_medium",
        "ambiguity_high",
    }


def test_harder_synthetic_benchmark_is_deterministic_and_multi_hop():
    first = generate_harder_synthetic_benchmark(
        seed=61,
        seed_count=2,
        branches=3,
        max_hops=4,
    )
    second = generate_harder_synthetic_benchmark(
        seed=61,
        seed_count=2,
        branches=3,
        max_hops=4,
    )

    assert first == second
    assert first["facts"]
    assert any(
        len(record["relation_sequence"]) >= 3
        for record in first["qa_records"]
    )
    assert any(
        len(record["accepted_answer_ids"]) >= 3
        for record in first["qa_records"]
    )


def test_synthetic_benchmark_defines_slices_and_matched_limits(tmp_path):
    report = design_synthetic_benchmark(
        seed=61,
        seed_count=2,
        branches=3,
        max_hops=4,
    )

    assert report["status"] == "designed"
    assert report["difficulty_slice_ids"]
    assert report["difficulty_slices"]["three_or_more_hops"]["record_count"] > 0
    assert report["difficulty_slices"]["dense_candidates"]["record_count"] > 0
    conditions = report["matched_comparison_conditions"]
    assert [item["condition_id"] for item in conditions] == [
        "matched_unlimited",
        "matched_node_limited",
        "matched_edge_limited",
    ]
    assert conditions[1]["settings"]["max_nodes"] < conditions[0]["settings"]["max_nodes"]
    assert conditions[2]["settings"]["max_edges"] < conditions[0]["settings"]["max_edges"]

    result = run_synthetic_benchmark(output_dir=tmp_path, seed=61)
    saved = json.loads(
        (tmp_path / "synthetic_benchmark.json").read_text(encoding="utf-8")
    )
    assert saved["benchmark"] == "hard_synthetic"
    assert result["qa_count"] == saved["qa_count"]


def test_reasoning_dimensions_have_three_four_five_hops_and_manifest_hash(tmp_path):
    report = design_synthetic_benchmark(
        seed=76,
        seed_count=2,
        branches=3,
        max_hops=5,
    )

    assert report["graph_verification"]["status"] == "verified"
    assert report["generation_parameters"]["hop_counts"] == [3, 4, 5]
    assert set(report["complexity_dimensions"]["ambiguity_levels"]) == {
        "low", "medium", "high",
    }
    assert set(report["complexity_dimensions"]["temporal_conflict_levels"]) == {
        "none", "single", "multiple",
    }
    assert report["difficulty_slices"]["three_hop"]["record_count"] > 0
    assert report["difficulty_slices"]["four_hop"]["record_count"] > 0
    assert report["difficulty_slices"]["five_hop"]["record_count"] > 0
    assert report["slice_validation"]["status"] == "verified"
    assert report["answer_verification_after_slicing"]["status"] == "verified"
    assert sum(report["slice_distribution_counts"]["candidate_density"].values()) == report["qa_count"]
    assert sum(report["slice_distribution_counts"]["ambiguity"].values()) == report["qa_count"]
    assert all(
        control["held_constant"][-1] == "retrieval_settings"
        for control in report["independent_complexity_controls"].values()
    )
    assert all(
        set(control["matched_groups"]) == set(map(str, control["varied_values"]))
        for control in report["independent_complexity_controls"].values()
    )
    assert report["independent_complexity_control_status"] == "verified"
    assert all(
        record["reasoning_complexity"]["hop_count"] >= 1
        for record in report["qa_records"]
    )
    for record in report["qa_records"]:
        candidate = record["candidate_density"]
        assert candidate["candidate_count"] == candidate["target"]
        assert candidate["candidate_count"] in {5, 10, 25, 50, 100}
        assert len(set(candidate["candidate_entity_ids"])) == candidate["target"]

        conflict = record["temporal_conflict"]
        if conflict["level"] == "none":
            assert not conflict["present"]
            assert conflict["conflict_count"] == 0
        else:
            assert conflict["present"]
            assert (
                conflict["conflict_count"] > 0
                or conflict["competing_path_count"] > 0
            )
    for slice_id in (
        "candidate_density_5",
        "candidate_density_10",
        "candidate_density_25",
        "candidate_density_50",
        "candidate_density_100",
    ):
        assert report["difficulty_slices"][slice_id]["record_count"] > 0

    result = run_synthetic_benchmark(
        output_dir=tmp_path,
        facts=report["facts"],
        qa_records=report["qa_records"],
        seed=76,
        max_hops=5,
    )
    manifest = json.loads(
        (tmp_path / "manifest.json").read_text(encoding="utf-8")
    )
    artifact = manifest["artifacts"]["synthetic_benchmark.json"]
    assert manifest["graph_verification"] == "verified"
    assert hashlib.sha256(
        (tmp_path / "synthetic_benchmark.json").read_bytes()
    ).hexdigest() == artifact["sha256"]
    assert result["manifest_path"].endswith("manifest.json")


@pytest.mark.parametrize("value", [-1, True])
def test_harder_synthetic_benchmark_rejects_invalid_seed(value):
    with pytest.raises(ValueError, match="seed"):
        generate_harder_synthetic_benchmark(seed=value)


def test_fact_scale_samples_are_deterministic_and_exported(tmp_path):
    raw_facts = [
        {
            "subject_id": f"s{index}",
            "relation_id": "r1",
            "object_id": f"o{index}",
            "timestamp": f"2014-01-{(index % 28) + 1:02d}",
            "source_id": f"source:{index}",
        }
        for index in range(30)
    ]

    first = prepare_fact_scale_samples(
        raw_facts,
        sizes=(10, 20),
        fact_sampling_seed=17,
        qa_seed=61,
        max_hops=2,
        dataset={"id": "ICEWS14", "source": "test_fixture"},
    )
    second = prepare_fact_scale_samples(
        raw_facts,
        sizes=(10, 20),
        fact_sampling_seed=17,
        qa_seed=61,
        max_hops=2,
        dataset={"id": "ICEWS14", "source": "test_fixture"},
    )

    assert first == second
    assert first["sample_names"] == ["10", "20"]
    assert first["resource_limits"]["max_resident_memory_bytes"] == 3221225472
    assert first["samples"]["10"]["facts"]
    assert first["samples"]["10"]["qa_records"]

    result = run_fact_scale_sample_preparation(
        raw_facts=raw_facts,
        output_dir=tmp_path,
        sizes=(10, 20),
        fact_sampling_seed=17,
        qa_seed=61,
        max_hops=2,
        dataset={"id": "ICEWS14", "source": "test_fixture"},
    )
    assert (tmp_path / "scale_samples_manifest.json").is_file()
    assert (tmp_path / "10" / "facts.json").is_file()
    assert (tmp_path / "20" / "qa_records.json").is_file()
    assert result["sample_count"] == 2
    manifest = json.loads(
        (tmp_path / "scale_samples_manifest.json").read_text(encoding="utf-8")
    )
    for name in manifest["sample_names"]:
        sample_dir = tmp_path / name
        sample = manifest["samples"][name]
        assert hashlib.sha256(
            (sample_dir / "facts.json").read_bytes()
        ).hexdigest() == sample["facts_sha256"]
        assert hashlib.sha256(
            (sample_dir / "qa_records.json").read_bytes()
        ).hexdigest() == sample["qa_sha256"]
