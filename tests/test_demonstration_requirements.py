import json

import pytest

from src.evaluation.demonstration_requirements import (
    build_task115_requirements,
    resolve_supported_query,
    write_task115_requirements,
)


def test_task115_requirements_are_complete_and_writeable(tmp_path):
    requirements = build_task115_requirements()

    assert requirements["status"] == "defined"
    assert requirements["task"] == 115
    assert requirements["supported_query_types"] == [
        "one_hop",
        "two_hop",
        "multi_hop",
        "temporal_conflict",
    ]
    assert "Arbitrary natural-language" in requirements["scope"]["natural_language_policy"]

    paths = write_task115_requirements(requirements, output_dir=tmp_path)
    assert json.loads(open(paths["json"], "r", encoding="utf-8").read()) == requirements
    assert "Task 115" in open(paths["markdown"], "r", encoding="utf-8").read()
    assert (tmp_path / "mockups" / "query.svg").is_file()
    assert (tmp_path / "mockups" / "evidence.svg").is_file()
    assert (tmp_path / "mockups" / "comparison.svg").is_file()


def test_task115_resolves_structured_query_not_arbitrary_language():
    resolved = resolve_supported_query(
        {
            "seed_entity_ids": ["entity:US"],
            "relation_sequence": ["rel:cooperates", "rel:trades"],
            "temporal_constraint": {"cutoff_date": "2014-07-01"},
        },
        question="What is the answer?",
    )

    assert resolved["status"] == "resolved"
    assert resolved["query_type"] == "two_hop"
    assert resolved["seed_entity_ids"] == ["entity:US"]
    assert resolved["relation_sequence"] == [
        "rel:cooperates",
        "rel:trades",
    ]
    assert resolved["cutoff"] == "2014-07-01"

    with pytest.raises(ValueError, match="structured qa_record"):
        resolve_supported_query(question="Which country...")
