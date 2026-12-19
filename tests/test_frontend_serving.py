import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.inference.service import InferenceService, create_app


def test_inference_app_serves_question_submission_interface(tmp_path):
    client = TestClient(create_app(InferenceService(tmp_path)))

    page = client.get("/")
    assert page.status_code == 200
    assert "Temporal question answering" in page.text
    assert "System benchmarking dashboard" in page.text
    assert "/static/app.mjs" in page.text

    script = client.get("/static/app.mjs")
    assert script.status_code == 200
    assert '"/api/query"' in script.text
    assert "buildBenchmarkDashboardModel" in script.text
    assert "Generated explanation" in script.text
    assert "answer_only" in script.text

    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    assert capabilities.json()["datasets"] == []


def test_system_benchmark_endpoint_distinguishes_unavailable_artifacts(tmp_path):
    client = TestClient(create_app(InferenceService(tmp_path)))
    response = client.get("/api/system-benchmark")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"
    assert response.json()["task_id"] == 133
    assert client.get("/api/benchmark").status_code == 200
    assert client.get("/api/system-benchmark/export").status_code == 200
    live = client.post("/api/system-benchmark/live", json={"max_queries": 1})
    assert live.status_code == 409


def test_system_benchmark_export_supports_summary_and_diagnostics(tmp_path):
    artifact_dir = tmp_path / "outputs" / "experiments" / "task112_pipeline_benchmark"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "report.json").write_text(
        """
        {
          "schema_version": 1,
          "report": "task112_pipeline_benchmark",
          "stages": {
            "extraction": {"median_ms": 1},
            "graph_construction": {"median_ms": 2},
            "retrieval": {"median_ms": 3},
            "reasoning": {"median_ms": 4},
            "explanation": {"median_ms": 5}
          },
          "overall_latency": {"median_ms": 15},
          "host": {"device": "cpu"},
          "measurement_scope": {"latency": "per-run"}
        }
        """,
        encoding="utf-8",
    )
    client = TestClient(create_app(InferenceService(tmp_path)))

    summary = client.get("/api/system-benchmark/export?format=summary")
    diagnostic = client.get("/api/system-benchmark/export?format=diagnostic")

    assert summary.status_code == 200
    assert summary.json()["report"] == "task133_benchmark_summary"
    assert summary.json()["latency"]["explanation"]["median_ms"] == 5
    assert "diagnostics" not in summary.json()
    assert diagnostic.status_code == 200
    assert diagnostic.json()["report"] == "task133_benchmark_diagnostic"
    assert diagnostic.json()["diagnostics"]["measurement_scope"]["latency"] == "per-run"
    assert diagnostic.json()["source_report"]["report"] == "task133_system_benchmark_dashboard"
    assert client.get("/api/system-benchmark/export?format=invalid").status_code == 400


@pytest.mark.parametrize(
    ("name", "source", "expected_type"),
    [
        ("events.JSON", {"content": '[{"subject": "Alpha", "relation": "met", "object": "Beta", "timestamp": "2014-01-01"}]'}, "json"),
        ("report.pdf", {"base64": "JVBERi0xLjQK"}, "pdf"),
        ("notes.txt", {"source_type": "extracted_text", "content": "Alpha met Beta."}, "extracted_text"),
    ],
)
def test_ingestion_detects_adapter_unless_explicitly_selected(
    tmp_path, name, source, expected_type
):
    import json

    client = TestClient(create_app(InferenceService(tmp_path)))
    response = client.post(
        "/api/ingestion",
        json={"sources": [{"name": name, **source}]},
    )
    assert response.status_code == 200
    report = response.json()
    config = json.loads((tmp_path / report["config_path"]).read_text(encoding="utf-8"))
    assert config["sources"][0]["source_type"] == expected_type
    assert report["sources"][0]["source_type"] == expected_type


def test_phase12_ingestion_and_analytics_routes(tmp_path):
    client = TestClient(create_app(InferenceService(tmp_path)))

    capabilities = client.get("/api/ingestion/capabilities")
    assert capabilities.status_code == 200
    assert capabilities.json()["task_id"] == 125
    assert {"txt", "pdf", "docx", "csv", "json"} <= set(
        capabilities.json()["supported_source_types"]
    )

    response = client.post(
        "/api/ingestion",
        json={
            "sources": [{
                "name": "sample.txt",
                "source_type": "txt",
                "content": "Alpha met Beta at 2014-01-01\n",
            }],
        },
    )
    assert response.status_code == 200
    report = response.json()
    assert report["task_id"] == 125
    assert report["report"] == "task125_ingestion_workspace"
    assert report["completed_stage"] == "graph"

    quality = client.post("/api/extraction-quality", json={"ingestion": report})
    assert quality.status_code == 200
    assert quality.json()["task_id"] == 128

    explorer = client.post(
        "/api/pipeline/explorer",
        json={"pipeline": "task109_raw_source_to_selr", "ingestion": report, "execution": {}},
    )
    assert explorer.status_code == 200
    assert explorer.json()["task_id"] == 129

    provenance = client.post(
        "/api/provenance/drilldown",
        json={"pipeline_report": {"provenance_drilldown": {"q1": {}}}},
    )
    assert provenance.status_code == 200
    assert provenance.json()["task_id"] == 127

    assert client.get("/api/source-agnostic").status_code == 200
    assert client.get("/api/gold-extracted-comparison").status_code == 200


def test_inference_app_exposes_comparison_endpoint_and_validates_roles(tmp_path):
    service = InferenceService(
        tmp_path,
        trusted_checkpoints={
            "wrong_order": {
                "path": "missing.pt",
                "model_variant": "selr",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
            },
            "also_wrong": {
                "path": "missing.pt",
                "model_variant": "baseline",
                "dataset_ids": ["ICEWS14"],
                "graph_versions": ["icews14-processed-v1"],
            },
        },
    )
    client = TestClient(create_app(service))

    response = client.post(
        "/api/compare",
        json={
            "dataset_id": "ICEWS14",
            "graph_version": "icews14-processed-v1",
            "checkpoint_ids": ["wrong_order", "also_wrong"],
            "qa_record_id": "fixture_query",
        },
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "COMPARISON_CHECKPOINTS_INVALID"
