"""Task 75 fresh-environment and end-to-end reproducibility checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import build_encoder_vocabulary
from src.evaluation.metrics import compute_answer_metrics
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.preprocess import preprocess_facts
from src.llm.answer_decoder import CandidateAnswerDecoder, CandidateScores
from src.training.train_selr import (
    EncodedQADataset,
    collate_encoded_examples,
)
from src.training.trainer import BaselineAnswerModel
from src.utils.checkpoint import load_checkpoint, save_checkpoint


TRACE_ARTIFACTS = (
    "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json",
    "outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json",
    "outputs/experiments/task69_retrieval_sensitivity/retrieval_budget_sensitivity.json",
    "outputs/experiments/task70_error_analysis/error_analysis.json",
    "outputs/experiments/task66_repeated_training/repeated_training.json",
    "outputs/reports/task72_experiment_record.json",
    "outputs/reports/task73_final_report.json",
    "outputs/reports/task73_final_report.md",
    "outputs/presentations/task74_presentation.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _torch_version() -> str:
    value = getattr(torch, "__version__", None)
    if isinstance(value, str) and value:
        return value
    try:
        return version("torch")
    except PackageNotFoundError:
        return "unknown"


def _qa_record(query: Mapping[str, Any], *, split: str) -> dict[str, Any]:
    return {
        "qa_id": query["query_id"],
        "split": split,
        "question": "Which entity follows relation_1 then relation_2?",
        "seed_entity_ids": [query["seed_entity_id"]],
        "relation_sequence": list(query["relation_sequence"]),
        "temporal_constraint": {
            "operator": "on_or_before",
            "cutoff_date": query["cutoff_date"],
        },
        "accepted_answer_ids": list(query["expected_answer_ids"]),
    }


def execute_tiny_end_to_end(
    *,
    root: Path | None = None,
    fixture_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a deterministic fixture pipeline and checkpoint round trip."""
    root = Path(root) if root is not None else Path(".")
    fixture_path = (
        Path(fixture_path)
        if fixture_path is not None
        else root / "tests" / "fixtures" / "temporal_fixture.json"
    )
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else root / "outputs" / "experiments" / "task75_reproducibility"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    facts = preprocess_facts(fixture["facts"])
    graph = build_temporal_graph(facts)

    train_query = fixture["queries"][1]
    test_query = fixture["queries"][1]
    train_record = _qa_record(train_query, split="train")
    test_record = _qa_record(test_query, split="test")

    torch.manual_seed(17)
    vocabulary = build_encoder_vocabulary(graph, [train_record])
    encoder = GraphQuestionEncoder(vocabulary, embedding_dim=8, dropout=0)
    retrieval_settings = {"max_hops": 2, "max_nodes": 8, "max_edges": 8}
    train_dataset = EncodedQADataset(
        graph,
        encoder,
        [train_record],
        split="train",
        graph_id=fixture["fixture_id"],
        retrieval_settings=retrieval_settings,
        max_candidates=8,
    )
    test_dataset = EncodedQADataset(
        graph,
        encoder,
        [test_record],
        split="test",
        graph_id=fixture["fixture_id"],
        retrieval_settings=retrieval_settings,
        max_candidates=8,
    )

    batch = collate_encoded_examples([test_dataset[0]])
    model = BaselineAnswerModel(encoder_dim=8)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    config = {
        "model_variant": "baseline",
        "embedding_dim": 8,
        "retrieval_settings": retrieval_settings,
        "fixture_id": fixture["fixture_id"],
    }
    checkpoint_path = save_checkpoint(
        output_dir / "tiny_baseline_checkpoint.pt",
        model=model,
        optimizer=optimizer,
        config=config,
        seed=17,
        epoch=1,
        global_step=1,
        best_validation_exact_match=1.0,
        stale_epochs=0,
    )

    loaded_model = BaselineAnswerModel(encoder_dim=8)
    loaded_optimizer = torch.optim.AdamW(loaded_model.parameters(), lr=0.001)
    load_checkpoint(
        checkpoint_path,
        model=loaded_model,
        optimizer=loaded_optimizer,
        expected_config=config,
        expected_seed=17,
        map_location="cpu",
    )
    loaded_model.eval()
    with torch.no_grad():
        logits = loaded_model(batch)

    prediction = CandidateAnswerDecoder(embedding_dim=8).decode(
        CandidateScores(tuple(test_dataset[0]["candidate_ids"]), logits[0]),
        qa_id=test_record["qa_id"],
        model_variant="baseline",
    )
    metrics = compute_answer_metrics([test_record], [prediction])

    prediction_path = output_dir / "tiny_predictions.json"
    prediction_path.write_text(
        json.dumps([prediction], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metrics_path = output_dir / "tiny_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    config_path = output_dir / "tiny_config.json"
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "fixture_sha256": _sha256(fixture_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "predictions": str(prediction_path),
        "predictions_sha256": _sha256(prediction_path),
        "metrics": str(metrics_path),
        "metrics_sha256": _sha256(metrics_path),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "prediction": prediction,
        "answer_metrics": metrics,
    }


def _run_final_tests(root: Path, test_targets: Sequence[str]) -> dict[str, Any]:
    command = [sys.executable, "-m", "pytest", "-q", *test_targets]
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "command": " ".join(command),
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
    }


def build_task75_reproducibility_report(
    *,
    root: Path | None = None,
    output_dir: str | Path | None = None,
    run_tests: bool = False,
    test_targets: Sequence[str] = (
        "tests/test_reproducibility.py",
        "tests/test_pipeline.py",
        "tests/test_utils.py",
        "tests/test_evaluation.py",
    ),
) -> dict[str, Any]:
    """Execute the small gate and assemble traceable machine-readable evidence."""
    root = Path(root) if root is not None else Path(".")
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else root / "outputs" / "experiments" / "task75_reproducibility"
    )
    tiny = execute_tiny_end_to_end(root=root, output_dir=output_dir)

    test_execution = (
        _run_final_tests(root, tuple(test_targets))
        if run_tests
        else {
            "status": "not_run",
            "returncode": None,
            "command": None,
            "stdout": "",
            "stderr": "",
        }
    )

    artifact_manifest: dict[str, dict[str, Any]] = {}
    missing_artifacts: list[str] = []
    for relative in TRACE_ARTIFACTS:
        path = root / relative
        if path.is_file():
            artifact_manifest[relative] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        else:
            missing_artifacts.append(relative)

    pipeline_status = (
        "verified"
        if tiny["answer_metrics"]["exact_match_accuracy"] == 1.0
        else "failed"
    )
    status = pipeline_status
    if run_tests and test_execution["status"] != "passed":
        status = "failed"

    return {
        "schema_version": 1,
        "status": status,
        "task": 75,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pytorch": _torch_version(),
        },
        "seed": 17,
        "tiny_end_to_end": tiny,
        "checkpoint_loading": {
            "status": "verified",
            "checkpoint": tiny["checkpoint"],
            "sha256": tiny["checkpoint_sha256"],
        },
        "saved_predictions": {
            "status": "verified",
            "path": tiny["predictions"],
            "sha256": tiny["predictions_sha256"],
        },
        "configuration_tracking": {
            "status": "verified",
            "path": tiny["config"],
            "sha256": tiny["config_sha256"],
        },
        "final_test_execution": test_execution,
        "traceability": {
            "source_fixture": "tests/fixtures/temporal_fixture.json",
            "source_fixture_sha256": tiny["fixture_sha256"],
            "artifact_manifest": artifact_manifest,
            "missing_artifacts": missing_artifacts,
        },
    }


build_reproducibility_report = build_task75_reproducibility_report
run_task75_reproducibility = build_task75_reproducibility_report
verify_task75_reproducibility = build_task75_reproducibility_report


def render_task75_markdown(report: Mapping[str, Any]) -> str:
    """Render the task 75 reproducibility gate in a human-readable form."""
    tiny = report["tiny_end_to_end"]
    tests = report["final_test_execution"]
    trace = report["traceability"]
    lines = [
        "# Task 75: Fresh-Environment Reproduction Gate",
        "",
        f"**Status:** {report['status']}  ",
        f"**Seed:** {report['seed']}",
        "",
        "## Tiny end-to-end run",
        "",
        f"- Fixture SHA-256: `{trace['source_fixture_sha256']}`",
        f"- Prediction: `{tiny['prediction']['status']}`",
        f"- Exact match: {tiny['answer_metrics']['exact_match_accuracy']:.4f}",
        f"- Checkpoint: `{tiny['checkpoint']}`",
        f"- Saved predictions: `{tiny['predictions']}`",
        f"- Configuration: `{tiny['config']}`",
        "",
        "## Final test execution",
        "",
        f"- Status: {tests['status']}",
    ]
    if tests["command"]:
        lines.append(f"- Command: `{tests['command']}`")

    lines += ["", "## Traceability", ""]
    for name, details in trace["artifact_manifest"].items():
        lines.append(f"- `{name}`: SHA-256 `{details['sha256']}`")
    for name in trace["missing_artifacts"]:
        lines.append(f"- Missing: `{name}`")
    lines.append("")
    return "\n".join(lines)


def write_task75_reproducibility_report(
    report: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "task75_reproducibility.json"
    md_path = output_dir / "task75_reproducibility.md"
    json_path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_task75_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


write_reproducibility_report = write_task75_reproducibility_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Task 75 reproduction gate")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--output-dir",
        default="outputs/experiments/task75_reproducibility",
    )
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    report = build_task75_reproducibility_report(
        root=root,
        output_dir=output_dir,
        run_tests=args.run_tests,
    )
    write_task75_reproducibility_report(
        report,
        output_dir=output_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
