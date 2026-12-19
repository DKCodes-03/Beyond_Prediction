import json

import pytest

from src.ingestion.document_lifecycle import (
    DocumentLifecycleError,
    DocumentLifecycleManager,
)
from src.inference.service import InferenceService


def _graph():
    return {
        "facts": [
            {
                "fact_id": "f1",
                "subject_id": "e1",
                "relation_id": "r1",
                "object_id": "e2",
                "timestamp": "2024-01-01",
            }
        ],
        "statistics": {"node_count": 2, "edge_count": 1},
    }


def test_document_lifecycle_persists_verifies_and_restores(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    session = lifecycle.create_session(session_id="session-a", name="QA session")

    document = lifecycle.persist_document(
        "session-a",
        "A factual source document.",
        filename="source.txt",
        provenance={"source_id": "source-1"},
    )
    extraction = lifecycle.persist_extraction(
        "session-a",
        document["document_id"],
        [{"event": "release", "timestamp": "2024-01-01"}],
        provenance={"extractor": "test"},
    )
    graph = lifecycle.persist_graph(
        "session-a",
        _graph(),
        document_ids=[document["document_id"]],
        graph_id="graph-a",
        version="v1",
        provenance={"builder": "test"},
    )

    restored = lifecycle.restore_session("session-a")
    looked_up = lifecycle.get_graph("session-a", "graph-a", "v1")

    assert restored["active_document_ids"] == [document["document_id"]]
    assert restored["active_graph_ids"] == ["graph-a"]
    assert extraction["sha256"]
    assert len(graph["sha256"]) == 64
    assert looked_up["artifact"]["graph_id"] == "graph-a"
    assert looked_up["graph"]["facts"] == _graph()["facts"]
    assert lifecycle.list_sessions()[0]["ownership"]["authenticated_multi_user"] is False


def test_document_lifecycle_rejects_invalid_graph_and_unknown_scope(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    lifecycle.create_session(session_id="session-a")

    with pytest.raises(DocumentLifecycleError, match="facts"):
        lifecycle.persist_graph("session-a", {}, graph_id="bad")

    lifecycle.persist_document("session-a", "source")
    with pytest.raises(DocumentLifecycleError, match="unknown document_id"):
        lifecycle.persist_graph(
            "session-a",
            _graph(),
            document_ids=["missing-document"],
        )


def test_document_lifecycle_cleanup_and_service_integration(tmp_path):
    lifecycle = DocumentLifecycleManager(
        tmp_path,
        max_sessions=1,
        max_documents_per_session=1,
    )
    lifecycle.create_session(session_id="session-a")
    lifecycle.create_session(session_id="session-b")

    assert not (tmp_path / "document_sessions" / "session-a").exists()
    assert (tmp_path / "document_sessions" / "session-b").exists()

    service = InferenceService(tmp_path, document_lifecycle=lifecycle)
    report = service.task135_lifecycle()
    assert report["task_id"] == 135
    assert report["ownership"]["authenticated_multi_user"] is False


def test_active_graph_registration_exposes_metadata_and_survives_restore(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    lifecycle.create_session(session_id="session-a")
    document = lifecycle.persist_document(
        "session-a",
        "The agency released a report.",
        filename="report.txt",
        provenance={"source_id": "document-1"},
    )

    descriptor = lifecycle.register_graph(
        "session-a",
        _graph(),
        document_ids=[document["document_id"]],
        graph_id="graph-a",
        version="v2",
        provenance={"builder": "document-ingestion"},
        compatibility={"status": "compatible", "reasoner": "temporal"},
    )

    assert descriptor["graph_id"] == "graph-a"
    assert descriptor["version"] == "v2"
    assert descriptor["schema"] == "temporal_knowledge_graph"
    assert descriptor["statistics"]["edge_count"] == 1
    assert descriptor["compatibility"]["status"] == "compatible"
    assert descriptor["source_summaries"][0]["document_id"] == document["document_id"]

    restored = lifecycle.restore_session("session-a")
    assert restored["active_graphs"][0]["graph_id"] == "graph-a"
    assert lifecycle.list_registered_graphs("session-a")[0]["graph_id"] == "graph-a"
    looked_up = lifecycle.get_registered_graph("session-a", "graph-a", "v2")
    assert looked_up["artifact"]["provenance"]["builder"] == "document-ingestion"


def test_active_graph_registration_rejects_invalid_schema_and_compatibility(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    lifecycle.create_session(session_id="session-a")

    with pytest.raises(DocumentLifecycleError, match="unsupported graph schema"):
        lifecycle.register_graph(
            "session-a",
            _graph(),
            graph_id="graph-b",
            schema="unknown",
        )

    with pytest.raises(DocumentLifecycleError, match="compatibility status"):
        lifecycle.register_graph(
            "session-a",
            _graph(),
            graph_id="graph-b",
            compatibility={"status": "incompatible"},
        )


def test_task136_service_registration_api(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    service = InferenceService(tmp_path, document_lifecycle=lifecycle)
    lifecycle.create_session(session_id="session-a")

    result = service.task136_register_graph({
        "session_id": "session-a",
        "graph": _graph(),
        "graph_id": "graph-a",
        "version": "v1",
    })

    assert result["task_id"] == 136
    assert result["registered"] is True
    listed = service.task136_list_graphs({"session_id": "session-a"})
    assert listed["graphs"][0]["graph_id"] == "graph-a"


def test_task136_ingestion_api_automatically_registers_active_graph(tmp_path):
    lifecycle = DocumentLifecycleManager(tmp_path)
    service = InferenceService(tmp_path, document_lifecycle=lifecycle)

    result = service.ingest_raw_sources({
        "session_id": "session-a",
        "sources": [{
            "name": "events.csv",
            "source_type": "csv",
            "content": (
                "subject,relation,object,date\n"
                "Alpha,met,Beta,2024-06-13\n"
            ),
        }],
        "entity_catalog": {
            "entity:alpha": ["Alpha"],
            "entity:beta": ["Beta"],
        },
    })

    assert result["active_session_id"] == "session-a"
    assert result["active_graph_registration"]["graph_id"]
    restored = lifecycle.restore_session("session-a")
    assert restored["active_graph_ids"] == [
        result["active_graph_registration"]["graph_id"]
    ]
    resolved = lifecycle.resolve_active_graph("session-a")
    assert resolved["artifact"]["graph_id"] == result["active_graph_registration"]["graph_id"]
    resolved_by_service = service.task136_lookup_graph({"session_id": "session-a"})
    assert resolved_by_service["artifact"]["graph_id"] == result["active_graph_registration"]["graph_id"]
