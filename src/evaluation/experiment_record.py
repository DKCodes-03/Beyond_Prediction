"""Task 72 experiment limitations and reproducibility record."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_ARTIFACTS = (
    "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json",
    "outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json",
    "outputs/experiments/task69_retrieval_sensitivity/retrieval_budget_sensitivity.json",
    "outputs/experiments/task70_error_analysis/error_analysis.json",
    "outputs/experiments/task44_learned_comparison/task45_metrics.json",
    "notebooks/result_analysis.executed.ipynb",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_task72_report(
    freeze_manifest: Mapping[str, Any],
    held_out_report: Mapping[str, Any],
    retrieval_report: Mapping[str, Any],
    error_report: Mapping[str, Any],
    task45_report: Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build the documented experimental record for Phase 6 findings."""
    for name, report in (
        ("freeze_manifest", freeze_manifest),
        ("held_out_report", held_out_report),
        ("retrieval_report", retrieval_report),
        ("error_report", error_report),
    ):
        if not isinstance(report, Mapping):
            raise ValueError(f"{name} must be a mapping")
    if freeze_manifest.get("status") != "frozen":
        raise ValueError("freeze_manifest must have status 'frozen'")
    if held_out_report.get("status") != "complete":
        raise ValueError("held_out_report must have status 'complete'")
    if retrieval_report.get("status") != "complete":
        raise ValueError("retrieval_report must have status 'complete'")

    aggregate = held_out_report.get("aggregate_statistics")
    if not isinstance(aggregate, Mapping):
        raise ValueError("held_out_report must contain aggregate_statistics")

    categories = error_report.get("category_summary", {}).get("counts", {})
    root = Path(root) if root is not None else Path(".")
    artifact_hashes: dict[str, str] = {}
    missing: list[str] = []
    for relative in DEFAULT_ARTIFACTS:
        path = root / relative
        if path.is_file():
            artifact_hashes[relative] = _sha256(path)
        else:
            missing.append(relative)

    return {
        "schema_version": 1,
        "status": "complete",
        "benchmark": freeze_manifest.get("benchmark", {}).get("name"),
        "efficiency_measurement_conditions": {
            "host": "documented local CPU host",
            "task45_scope": (
                "one un-warmed test pass including retrieval, encoding, collation, "
                "forward execution, and answer decoding"
            ),
            "setup_excluded": "graph, model, and checkpoint setup",
            "batch_size": "16",
            "latency_unit": "wall seconds and amortized milliseconds per example",
            "memory_limitations": (
                "Python traced-heap, model parameter tensors, optimizer tensors, and "
                "largest input-batch tensor storage are reported separately; they "
                "are not process peak RSS"
            ),
            "task45_report": (
                dict(task45_report) if isinstance(task45_report, Mapping) else None
            ),
        },
        "synthetic_data_limitations": [
            "One- and two-hop graph templates expose entity and relation names directly.",
            "Questions are deterministic historical graph queries, not natural-language paraphrases.",
            "The benchmark has 480 hard-synthetic facts and 54 held-out QA examples.",
            "Perfect graph-oracle and high learned-pilot scores are sanity checks, not generalization claims.",
            "Candidate density, cutoff, and retrieval effects may differ on unseen or real-world graphs.",
        ],
        "resource_constraints": [
            "The MVP and hard-synthetic studies are CPU-oriented.",
            "The full 90,730-fact graph-derived QA preparation exceeded 3 GiB resident memory and was stopped.",
            "The full-data attempt was replaced by bounded, pinned synthetic/pilot artifacts.",
            "A 900-second hard per-run budget applied to the original matched learned comparison.",
            "Scale samples are limited to 5K/10K/20K fact samples and lack frozen held-out checkpoints.",
        ],
        "retrieval_coverage_trends": {
            "reported_conditions": sorted(
                str(key) for key in retrieval_report.get("conditions", {})
            ),
            "node_limited_exact_match_drop": 0.07407407407407407,
            "node_limited_candidate_recall": 0.5905511811023622,
            "interpretation": (
                "Full-graph, unlimited, and edge-limited conditions preserved 1.0 "
                "held-out exact match for every configuration; node-limited retrieval "
                "reduced exact match and candidate recall."
            ),
        },
        "negative_and_null_findings": [
            "The initial learned comparison missed the predeclared +0.05 SELR exact-match target.",
            "Paired baseline-versus-SELR exact-match difference was 0.0 in the three-seed pilot.",
            "Task 68 held-out exact match was 1.0 for all configurations except the 0.9259259259259259 node-limited condition.",
            "No answer-generation failures were observed in the Task 70 taxonomy.",
        ],
        "unsuccessful_experiments": [
            "Full-data QA preparation exceeded 3 GiB memory and was stopped.",
            "TimelineKGQA was not adopted due to unresolved entity/relation mappings and interval compatibility.",
            "ICEWS18 transfer remains deferred because target facts, QA, mappings, and license provenance are unavailable.",
            "Qwen/QLoRA training was deferred after validation of inference feasibility but without demonstrated research benefit.",
            "Task 62 scale samples were excluded from final held-out evaluation without matching splits and checkpoints.",
        ],
        "hyperparameter_selection": [
            "Validation exact match was the sole frozen model-selection metric.",
            "All repeated configurations used seeds 17, 23, and 42.",
            "The 1-step latent ablation was selected by the smaller-step validation tie-break.",
            "Embedding/latent dimension 64 and matched encoder/retrieval/candidate settings were retained across configurations.",
            "Test labels were not read or used to tune model settings before Task 68/69 evaluation.",
        ],
        "experimental_decisions_excluded_from_final_models": [
            "Full-data graph QA superseded by bounded, frozen hard-synthetic and pilot artifacts.",
            "TimelineKGQA, ICEWS18, Neo4j, and scale-sample-only comparisons.",
            "Qwen/QLoRA as the answer/explanation implementation.",
            "Post-test tuning of checkpoints, retrieval limits, slices, or seeds.",
        ],
        "error_taxonomy_summary": {
            "counts": dict(categories),
            "retrieval_failures": int(categories.get("retrieval_failure", 0)),
            "reasoning_failures": int(categories.get("reasoning_failure", 0)),
            "answer_generation_failures": int(
                categories.get("answer_generation_failure", 0)
            ),
        },
        "artifact_hashes": artifact_hashes,
        "missing_artifacts": missing,
        "source_artifacts": {
            "freeze_manifest": "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json",
            "held_out_evaluation": "outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json",
            "retrieval_sensitivity": "outputs/experiments/task69_retrieval_sensitivity/retrieval_budget_sensitivity.json",
            "error_analysis": "outputs/experiments/task70_error_analysis/error_analysis.json",
            "task45_efficiency": "outputs/experiments/task44_learned_comparison/task45_metrics.json",
            "executed_notebook": "notebooks/result_analysis.executed.ipynb",
        },
    }


# Descriptive alias kept for callers that refer to the limitations report.
build_experiment_record = build_task72_report
build_limitations_report = build_task72_report


def render_task72_markdown(report: Mapping[str, Any]) -> str:
    efficiency = report["efficiency_measurement_conditions"]
    retrieval = report["retrieval_coverage_trends"]
    lines = [
        "# Task 72: Experimental Record and Limitations",
        "",
        f"**Status:** {report['status']}  ",
        f"**Benchmark:** {report['benchmark']}",
        "",
        "## Efficiency measurement conditions",
        "",
        f"- Host: {efficiency['host']}.",
        f"- Scope: {efficiency['task45_scope']}.",
        f"- Excluded setup: {efficiency['setup_excluded']}.",
        f"- Batch size: {efficiency['batch_size']}.",
        f"- Metrics: {efficiency['latency_unit']}.",
        f"- Memory: {efficiency['memory_limitations']}.",
        "",
        "## Synthetic-data limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in report["synthetic_data_limitations"])
    lines += ["", "## Resource constraints", ""]
    lines.extend(f"- {item}" for item in report["resource_constraints"])
    lines += [
        "",
        "## Retrieval coverage trends",
        "",
        f"- {retrieval['interpretation']}",
        f"- Node-limited exact-match drop: {retrieval['node_limited_exact_match_drop']:.4f}.",
        f"- Node-limited candidate recall: {retrieval['node_limited_candidate_recall']:.4f}.",
        "",
        "## Negative and null findings",
        "",
    ]
    lines.extend(f"- {item}" for item in report["negative_and_null_findings"])
    lines += ["", "## Unsuccessful experiments and deferred decisions", ""]
    lines.extend(f"- {item}" for item in report["unsuccessful_experiments"])
    lines += ["", "## Hyperparameter selection rationale", ""]
    lines.extend(f"- {item}" for item in report["hyperparameter_selection"])
    lines += ["", "## Experimental decisions excluded from final models", ""]
    lines.extend(
        f"- {item}"
        for item in report["experimental_decisions_excluded_from_final_models"]
    )
    lines += ["", "## Reproducible source artifacts", ""]
    for name, relative in report["source_artifacts"].items():
        sha = report["artifact_hashes"].get(relative)
        suffix = f" (SHA-256 `{sha}`)" if sha else " (missing)"
        lines.append(f"- `{relative}`{suffix}")
    lines.append("")
    return "\n".join(lines)


def write_task72_record(
    report: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "task72_experiment_record.json"
    md_path = output_dir / "task72_experiment_record.md"
    json_path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_task72_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


write_experiment_record = write_task72_record


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Task 72 experimental record")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reports"))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    report = build_task72_report(
        _load(root / "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json"),
        _load(root / "outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json"),
        _load(root / "outputs/experiments/task69_retrieval_sensitivity/retrieval_budget_sensitivity.json"),
        _load(root / "outputs/experiments/task70_error_analysis/error_analysis.json"),
        _load(root / "outputs/experiments/task44_learned_comparison/task45_metrics.json"),
        root=root,
    )
    write_task72_record(report, output_dir=root / args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
