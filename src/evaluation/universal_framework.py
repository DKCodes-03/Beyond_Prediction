"""Task 134: reproducible complete universal-framework workflows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


STAGES = (
    "extraction",
    "graph_construction",
    "retrieval",
    "reasoning",
    "explanation",
    "provenance",
    "diagnostics",
)


def _object(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def validate_complete_workflow(pipeline_report: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the minimum evidence needed for a complete demonstration."""
    if not isinstance(pipeline_report, Mapping):
        raise ValueError("pipeline report must be a JSON object")
    if pipeline_report.get("schema_version") != 1:
        raise ValueError("Unsupported pipeline report schema")
    if pipeline_report.get("pipeline") != "task109_raw_source_to_selr":
        raise ValueError("Expected a Task 109 raw-source-to-SELR pipeline report")

    ingestion = _object(pipeline_report.get("ingestion"))
    if ingestion.get("status") not in {"complete", "complete_with_failures"}:
        raise ValueError("The workflow has not completed source ingestion")
    if not isinstance(ingestion.get("sources"), list) or not ingestion["sources"]:
        raise ValueError("The workflow has no source documents")
    if not isinstance(pipeline_report.get("queries"), list):
        raise ValueError("The workflow has no query executions")
    if not pipeline_report["queries"]:
        raise ValueError("The workflow has no executed queries")

    execution = _object(pipeline_report.get("execution"))
    timings = _object(execution.get("stage_timings_ms"))
    missing: list[str] = []
    for stage in ("extraction", "graph_construction", "retrieval", "reasoning", "explanation"):
        if stage not in timings:
            missing.append(stage)

    available = {
        "extraction": bool(timings.get("extraction")),
        "graph_construction": bool(timings.get("graph_construction")),
        "retrieval": bool(timings.get("retrieval")),
        "reasoning": bool(timings.get("reasoning") or timings.get("encoder") or timings.get("selr")),
        "explanation": pipeline_report.get("explanations_enabled") is True,
        "provenance": isinstance(pipeline_report.get("provenance"), Mapping),
        "diagnostics": isinstance(execution.get("stage_timings_ms"), Mapping),
    }
    return {
        "status": "complete" if not missing and isinstance(pipeline_report.get("provenance"), Mapping) else "partial",
        "missing_stages": missing,
        "available_stages": available,
        "source_count": len(ingestion["sources"]),
        "query_count": len(pipeline_report["queries"]),
    }


def validate_deployed_checkpoint(runtime: Any) -> dict[str, Any]:
    """Verify the restored model/checkpoint metadata needed by a workflow."""
    provenance = getattr(runtime, "provenance", None)
    if not isinstance(provenance, Mapping):
        return {
            "status": "unavailable",
            "compatible": False,
            "reason": "checkpoint provenance is unavailable",
        }
    checkpoint_path = provenance.get("checkpoint_path")
    checkpoint_hash = provenance.get("checkpoint_sha256")
    encoder_hashes = provenance.get("encoder_inputs_sha256")
    if not isinstance(checkpoint_path, str) or not checkpoint_path.strip():
        return {
            "status": "incompatible",
            "compatible": False,
            "reason": "deployed checkpoint path is unavailable",
        }
    if not isinstance(checkpoint_hash, str) or not checkpoint_hash.strip():
        return {
            "status": "incompatible",
            "compatible": False,
            "reason": "deployed checkpoint checksum is unavailable",
        }
    return {
        "status": "compatible",
        "compatible": True,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_hash,
        "encoder_inputs_sha256": (
            dict(encoder_hashes) if isinstance(encoder_hashes, Mapping) else {}
        ),
    }


def build_task134_workflow_report(
    pipeline_report: Mapping[str, Any],
    *,
    name: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Adapt a Task 109 report into a saved Task 134 workflow session."""
    validation = validate_complete_workflow(pipeline_report)
    canonical = json.dumps(
        pipeline_report,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    session_id = hashlib.sha256(canonical).hexdigest()[:20]
    provenance = _object(pipeline_report.get("provenance"))
    return {
        "schema_version": 1,
        "report": "task134_universal_framework_workflow",
        "task_id": 134,
        "status": validation["status"],
        "session": {
            "session_id": session_id,
            "name": name or "Raw-source end-to-end workflow",
            "description": description or (
                "Previously unseen sources through extraction, graph construction, "
                "retrieval, reasoning, explanation, provenance, and diagnostics."
            ),
            "sha256": hashlib.sha256(canonical).hexdigest(),
        },
        "validation": validation,
        "stages": list(STAGES),
        "source_documents": list(_object(pipeline_report.get("ingestion")).get("sources", [])),
        "ingestion": pipeline_report.get("ingestion"),
        "execution": pipeline_report.get("execution"),
        "queries": pipeline_report.get("queries", []),
        "provenance": provenance,
        "provenance_drilldown": pipeline_report.get("provenance_drilldown"),
        "model_provenance": pipeline_report.get("model_provenance"),
        "source_pipeline": dict(pipeline_report),
    }


def build_task134_scenario(
    *,
    name: str,
    ingestion_config: str | Path,
    questions: str | Path,
    description: str | None = None,
) -> dict[str, Any]:
    """Build a portable description of a reproducible Task 134 scenario."""
    config_path = Path(ingestion_config)
    questions_path = Path(questions)
    if not name.strip():
        raise ValueError("scenario name must be nonblank")
    return {
        "schema_version": 1,
        "report": "task134_universal_framework_scenario",
        "task_id": 134,
        "name": name.strip(),
        "description": description or "Run an unseen raw-source document workflow.",
        "ingestion_config": str(config_path),
        "questions": str(questions_path),
        "required_stages": list(STAGES),
    }


def execute_task134_workflow(
    ingestion_config: str | Path,
    questions: Sequence[Mapping[str, Any]] | str | Path,
    runtime: Any,
    *,
    explain: bool = True,
    name: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Execute Task 109 for unseen sources and wrap its verified report as Task 134."""
    from src.pipeline import run_source_qa_pipeline

    if isinstance(questions, (str, Path)):
        questions_path = Path(questions)
        loaded = json.loads(questions_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError("questions must be a JSON array")
        query_records: Sequence[Mapping[str, Any]] = loaded
    else:
        query_records = questions

    pipeline_report = run_source_qa_pipeline(
        ingestion_config,
        query_records,
        runtime,
        explain=explain,
    )
    report = build_task134_workflow_report(
        pipeline_report,
        name=name,
        description=description,
    )
    report["checkpoint_compatibility"] = validate_deployed_checkpoint(runtime)
    if report["checkpoint_compatibility"]["compatible"] is not True:
        report["status"] = "partial"
    return report


run_task134_workflow = execute_task134_workflow


build_universal_framework_workflow = build_task134_workflow_report
build_universal_framework_report = build_task134_workflow_report


def save_workflow_session(report: Mapping[str, Any], path: str | Path) -> Path:
    """Save a portable, schema-tagged Task 134 session and checksum sidecar."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    destination.write_text(payload, encoding="utf-8")
    checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_name(destination.name + ".sha256").write_text(checksum + "\n", encoding="ascii")
    return destination


def load_workflow_session(path: str | Path) -> dict[str, Any]:
    """Load a session, verifying its sidecar when present."""
    session_path = Path(path)
    if not session_path.is_file():
        raise FileNotFoundError(str(session_path))
    payload = session_path.read_bytes()
    checksum_path = session_path.with_name(session_path.name + ".sha256")
    if checksum_path.is_file():
        expected = checksum_path.read_text(encoding="ascii").strip()
        actual = hashlib.sha256(payload).hexdigest()
        if expected != actual:
            raise ValueError("Workflow session checksum mismatch")
    report = json.loads(payload.decode("utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError("Workflow session must be a JSON object")
    if report.get("schema_version") != 1 or report.get("task_id") != 134:
        raise ValueError("Unsupported Task 134 workflow session")
    return dict(report)


run_universal_framework_workflow = build_task134_workflow_report
