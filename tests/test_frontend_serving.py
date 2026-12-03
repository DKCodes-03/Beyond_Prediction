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
    assert "/static/app.mjs" in page.text

    script = client.get("/static/app.mjs")
    assert script.status_code == 200
    assert '"/api/query"' in script.text
    assert "Generated explanation" in script.text
    assert "answer_only" in script.text

    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    assert capabilities.json()["datasets"] == []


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
