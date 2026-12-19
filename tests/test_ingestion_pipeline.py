import json
from pathlib import Path

import pytest

from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.ingestion.document_lifecycle import DocumentLifecycleManager


_MIXED_CONFIG = Path(__file__).parent / "fixtures" / "extracted_graph_qa" / "ingestion_config.json"


def test_ingestion_runs_mixed_sources_and_logs_record_failures(caplog):
    result = run_ingestion_config(_MIXED_CONFIG)

    assert result["status"] == "complete_with_failures"
    assert result["completed_stage"] == "graph"
    assert result["accepted_extraction_records"] == result["fact_count"] == 5
    assert result["failure_counts"] == {"event:unsupported_event_record": 1}
    assert {
        record["provenance"]["source_type"]
        for evidence in result["evidence_by_fact_id"].values()
        for record in evidence
    } == {"csv", "document"}
    assert "paragraph:4/sentence:1" in caplog.text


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


def test_graph_visualization_statistics_are_accurate_and_confidence_is_available(tmp_path):
    (tmp_path / "events.csv").write_text(
        "subject,relation,object,date\n"
        "Alpha,met,Beta,2024-06-13\n"
        "Alpha,met,Beta,2024-06-13\n"
        "Gamma,visited,Delta,2024-06-14\n",
        encoding="utf-8",
    )
    config = tmp_path / "ingestion.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "sources": [{"path": "events.csv", "source_type": "csv"}],
        "entity_catalog": {
            "entity:alpha": ["Alpha"],
            "entity:beta": ["Beta"],
            "entity:gamma": ["Gamma"],
            "entity:delta": ["Delta"],
        },
        "on_failure": "continue",
        "stop_after": "graph",
    }), encoding="utf-8")

    result = run_ingestion_config(config)

    assert result["accepted_extraction_records"] == 3
    assert result["fact_count"] == 2
    assert result["node_count"] == 4
    assert result["edge_count"] == 2
    assert result["temporal_coverage"] == {
        "start": "2024-06-13",
        "end": "2024-06-14",
    }
    assert result["duplicate_resolution"]["accepted_records"] == 3
    assert result["duplicate_resolution"]["resolved_facts"] == 2
    assert result["duplicate_resolution"]["duplicate_count"] == 1
    assert len(result["graph_visualization"]["nodes"]) == 4
    assert len(result["graph_visualization"]["edges"]) == 2
    assert all(
        edge["confidence"] == 1.0
        for edge in result["graph_visualization"]["edges"]
    )


def test_ingestion_automatically_registers_graph_for_active_session(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    lifecycle.create_session(session_id="session-a")

    result = run_ingestion_config(
        _MIXED_CONFIG,
        document_lifecycle=lifecycle,
        session_id="session-a",
    )

    assert result["active_session_id"] == "session-a"
    registration = result["active_graph_registration"]
    assert registration["graph_id"] == f"graph-{result['config_sha256'][:20]}"
    assert registration["schema"] == "document_derived_temporal_graph"
    assert registration["compatibility"]["status"] == "compatible"

    restored = lifecycle.restore_session("session-a")
    assert restored["active_graph_ids"] == [registration["graph_id"]]
    assert lifecycle.list_registered_graphs("session-a")[0]["graph_id"] == registration["graph_id"]
    looked_up = lifecycle.get_registered_graph(
        "session-a",
        registration["graph_id"],
        registration["version"],
    )
    assert looked_up["graph"]["facts"]
