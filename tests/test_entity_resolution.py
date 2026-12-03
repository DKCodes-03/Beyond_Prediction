import json
from pathlib import Path

import pytest

from src.ingestion.entity_extraction import extract_entity_mentions
from src.ingestion.entity_resolution import evaluate_entity_resolution, resolve_entity_mentions


_FIXTURES = Path(__file__).parent / "fixtures"
_GOLD = _FIXTURES / "entity_resolution_gold.json"


def test_catalog_aliases_merge_and_keep_each_source_location():
    gold = json.loads(_GOLD.read_text(encoding="utf-8"))
    result = resolve_entity_mentions(gold["mentions"], catalog=gold["catalog"])

    by_id = {entity["entity_id"]: entity["mentions"] for entity in result["entities"]}
    merged = by_id["northport_council"]
    assert len(merged) == 3
    assert [link["provenance"] for link in merged] == [
        mention["provenance"] for mention in gold["mentions"][:3]
    ]
    assert result["duplicate_mentions_merged"] == 3
    ambiguous = result["links"][5]
    assert ambiguous["entity_id"] is None
    assert ambiguous["status"] == "ambiguous"
    assert ambiguous["candidate_entity_ids"] == ["northport_council", "riverdale_council"]


def test_generated_ids_are_stable_across_extracted_sources_and_input_order():
    directory = _FIXTURES / "entity_extraction"
    mentions = [
        mention
        for name in ("events.txt", "bulletin.md")
        for mention in extract_entity_mentions(directory / name)["mentions"]
    ]
    first = resolve_entity_mentions(mentions, catalog={})
    second = resolve_entity_mentions(list(reversed(mentions)), catalog={})

    assert first["links"] == list(reversed(second["links"]))
    assert first["duplicate_mentions_merged"] == 3
    northport = first["links"][0]["entity_id"]
    assert northport.startswith("entity:mention:")
    assert first["links"][4]["entity_id"] == northport
    assert first["links"][1]["entity_id"] != northport


def test_reports_linkage_accuracy_and_missing_catalog_alias():
    report = evaluate_entity_resolution(_GOLD)

    assert report["correct_decisions"] == 6
    assert report["decision_accuracy"] == pytest.approx(6 / 7)
    assert report["status_counts"] == {"catalog_match": 5, "ambiguous": 1, "generated_id": 1}
    assert report["mismatches"][0]["expected_entity_id"] == "northport_council"


def test_rejects_missing_provenance_and_reserved_catalog_ids():
    with pytest.raises(ValueError, match="locator"):
        resolve_entity_mentions([{"text": "Council", "role": "subject"}], catalog={})
    with pytest.raises(ValueError, match="canonical entity ID"):
        resolve_entity_mentions([], catalog={"entity:mention:reserved": ["Council"]})
