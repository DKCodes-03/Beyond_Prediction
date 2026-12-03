import json
from pathlib import Path

import pytest

from src.ingestion.ingestion_pipeline import run_ingestion_config


_MIXED_CONFIG = Path(__file__).parent / "fixtures" / "extracted_graph_qa" / "ingestion_config.json"


def test_ingestion_runs_mixed_sources_and_logs_record_failures(caplog):
    result = run_ingestion_config(_MIXED_CONFIG)

    assert result["status"] == "complete_with_failures"
    assert result["completed_stage"] == "graph"
    assert result["accepted_extraction_records"] == result["fact_count"] == 3
    assert result["failure_counts"] == {"event:unsupported_event_record": 3}
    assert {
        record["provenance"]["source_type"]
        for evidence in result["evidence_by_fact_id"].values()
        for record in evidence
    } == {"csv", "document"}
    assert "paragraph:2/sentence:1" in caplog.text


def test_configured_stage_anchor_and_failure_policy(tmp_path):
    (tmp_path / "bulletin.txt").write_text(
        "Northport Council met Riverdale Council yesterday.\n", encoding="utf-8",
    )
    cfg = {
        "schema_version": 1,
        "sources": [
            {"path": "bulletin.txt", "source_type": "document", "anchor_date": "2024-06-15"},
            {"path": "missing.csv"},
        ],
        "default_anchor_date": "2024-06-13",
        "stop_after": "extraction",
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    result = run_ingestion_config(config)

    assert result["status"] == "complete_with_failures"
    assert result["completed_stage"] == "extraction"
    assert "facts" not in result
    assert result["extraction_records"][0]["timestamp"]["date"] == "2024-06-14"
    assert result["failure_counts"] == {"event:source_error": 1}

    cfg.update(on_failure="fail", stop_after="graph")
    config.write_text(json.dumps(cfg), encoding="utf-8")
    result = run_ingestion_config(config)
    assert result["status"] == "failed"
    assert result["failure_reason"] == "record_failures"
    assert "facts" not in result

    cfg.update(on_failure="continue", allow_generated_entities=False)
    config.write_text(json.dumps(cfg), encoding="utf-8")
    result = run_ingestion_config(config)
    assert result["failure_reason"] == "no_accepted_records"
    assert result["failure_counts"]["entity_resolution:uncataloged_entity"] == 1


def test_rejects_misspelled_config_options(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema_version": 1, "stop_afer": "graph"}))

    with pytest.raises(ValueError, match="unknown fields.*stop_afer"):
        run_ingestion_config(config)
