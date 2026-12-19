import json

from src.evaluation.universal_framework import (
    build_task134_workflow_report,
    build_task134_scenario,
    load_workflow_session,
    save_workflow_session,
    validate_deployed_checkpoint,
)
from src.inference.service import InferenceService, create_app


def _pipeline_report():
    return {
        "schema_version": 1,
        "pipeline": "task109_raw_source_to_selr",
        "status": "complete",
        "explanations_enabled": True,
        "model_provenance": {"seed": 17, "checkpoint_sha256": "abc"},
        "execution": {
            "stage_timings_ms": {
                "extraction": {"calls": 1, "total_ms": 1},
                "graph_construction": {"calls": 1, "total_ms": 2},
                "retrieval": {"calls": 1, "total_ms": 3},
                "reasoning": {"calls": 1, "total_ms": 4},
                "explanation": {"calls": 1, "total_ms": 5},
            },
        },
        "ingestion": {
            "status": "complete",
            "sources": [{"path": "raw/new-source.txt", "source_name": "unseen.txt"}],
            "fact_count": 2,
        },
        "queries": [{"qa_id": "q1", "prediction": {"status": "ok"}}],
        "provenance": {"source_documents": [{"source_document_id": "source:1"}]},
    }


def test_task134_workflow_session_round_trip(tmp_path):
    report = build_task134_workflow_report(
        _pipeline_report(),
        name="Previously unseen source",
    )

    assert report["schema_version"] == 1
    assert report["task_id"] == 134
    assert report["status"] == "complete"
    assert report["session"]["name"] == "Previously unseen source"
    assert set(report["validation"]["available_stages"]) >= {
        "extraction",
        "graph_construction",
        "retrieval",
        "reasoning",
        "explanation",
        "provenance",
        "diagnostics",
    }

    path = tmp_path / "workflow.json"
    save_workflow_session(report, path)
    assert json.loads(path.read_text())["task_id"] == 134
    assert load_workflow_session(path) == report


def test_task134_report_and_routes(tmp_path):
    from fastapi.testclient import TestClient

    report = _pipeline_report()
    client = TestClient(create_app(InferenceService(tmp_path)))

    response = client.post(
        "/api/universal-workflow/report",
        json={"pipeline_report": report},
    )
    assert response.status_code == 200
    assert response.json()["task_id"] == 134
    assert response.json()["status"] == "complete"
    assert client.get("/api/universal-workflow").status_code == 200
    assert client.get("/api/universal-framework").status_code == 200
    scenarios = client.get("/api/task134/scenarios")
    assert scenarios.status_code == 200


def test_task134_scenario_and_checkpoint_validation(tmp_path):
    scenario = build_task134_scenario(
        name="Unseen raw sources",
        ingestion_config="examples/reproduction/ingestion.json",
        questions="examples/reproduction/evaluation_questions.json",
    )
    assert scenario["report"] == "task134_universal_framework_scenario"
    assert scenario["required_stages"][-1] == "diagnostics"

    class Runtime:
        provenance = {
            "checkpoint_path": "outputs/checkpoints/best.pt",
            "checkpoint_sha256": "abc123",
            "encoder_inputs_sha256": {"facts": "def456"},
        }

    compatibility = validate_deployed_checkpoint(Runtime())
    assert compatibility["status"] == "compatible"
    assert compatibility["compatible"] is True


def test_task134_execute_route_persists_session(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.evaluation.universal_framework import build_task134_workflow_report

    def fake_execute(ingestion_config, questions, runtime, **kwargs):
        return build_task134_workflow_report(
            _pipeline_report(),
            name=kwargs.get("name"),
            description=kwargs.get("description"),
        )

    monkeypatch.setattr(
        "src.evaluation.universal_framework.execute_task134_workflow",
        fake_execute,
    )

    class Runtime:
        provenance = {
            "checkpoint_path": "outputs/checkpoints/best.pt",
            "checkpoint_sha256": "abc123",
            "encoder_inputs_sha256": {"facts": "def456"},
        }

    client = TestClient(
        create_app(InferenceService(tmp_path, universal_runtime=Runtime()))
    )
    tmp_path.joinpath("examples/reproduction").mkdir(parents=True)
    tmp_path.joinpath("examples/reproduction/task134_scenario.json").write_text(
        json.dumps({
            "schema_version": 1,
            "task_id": 134,
            "scenarios": [{
                "name": "Previously unseen heterogeneous sources",
                "ingestion_config": "examples/reproduction/ingestion.json",
                "questions": "examples/reproduction/questions.json",
            }],
        }),
        encoding="utf-8",
    )
    tmp_path.joinpath("examples/reproduction/ingestion.json").write_text("{}", encoding="utf-8")
    tmp_path.joinpath("examples/reproduction/questions.json").write_text("[]", encoding="utf-8")

    response = client.post(
        "/api/universal-workflow/execute",
        json={
            "scenario": "Previously unseen heterogeneous sources",
            "explain": True,
        },
    )
    assert response.status_code == 200
    report = response.json()
    assert report["task_id"] == 134
    assert report["status"] == "complete"
    assert report["session"]["path"].startswith("outputs/experiments/task134_universal_framework/")
    saved = tmp_path.joinpath(report["session"]["path"])
    assert saved.is_file()
    assert saved.with_name(saved.name + ".sha256").is_file()
