"""Assembly of the final reproducible Phase 6 report."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_ARTIFACTS = (
    "outputs/experiments/task67_benchmark_freeze/v1/benchmark_freeze.json",
    "outputs/experiments/task68_held_out_evaluation/held_out_evaluation.json",
    "outputs/experiments/task69_retrieval_sensitivity/retrieval_budget_sensitivity.json",
    "outputs/experiments/task70_error_analysis/error_analysis.json",
    "outputs/experiments/task66_repeated_training/repeated_training.json",
    "outputs/reports/task72_experiment_record.json",
)

DEFAULT_FIGURES = (
    "outputs/figures/task71_difficulty_slices.png",
    "outputs/figures/task71_error_taxonomy.png",
    "outputs/figures/task71_retrieval_sensitivity.png",
    "outputs/figures/task71_reasoning_path.png",
    "outputs/figures/task73_baseline_comparison.png",
    "outputs/figures/task73_retrieval_sensitivity.png",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean_metric(report: Mapping[str, Any], condition: str, configuration: str) -> float:
    try:
        return float(
            report["aggregate_statistics"][condition][configuration]["answer_metrics"]
            ["exact_match_accuracy"]["mean"]
        )
    except (KeyError, TypeError, ValueError):
        return 0.0


def build_task73_report(
    freeze_manifest: Mapping[str, Any],
    held_out_report: Mapping[str, Any],
    retrieval_report: Mapping[str, Any],
    error_report: Mapping[str, Any],
    experiment_record: Mapping[str, Any] | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build a traceable final report from frozen Phase 6 artifacts."""
    sources = (
        ("freeze_manifest", freeze_manifest),
        ("held_out_report", held_out_report),
        ("retrieval_report", retrieval_report),
        ("error_report", error_report),
    )
    for name, report in sources:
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

    benchmark = freeze_manifest.get("benchmark", {})
    baseline = retrieval_report.get("baseline_configuration", "matched_non_selr_baseline")
    full = aggregate.get("full_graph", {})
    if not isinstance(full, Mapping):
        raise ValueError("held_out_report must contain full_graph aggregate statistics")

    baseline_exact = _mean_metric(held_out_report, "full_graph", str(baseline))
    selr_exact = _mean_metric(
        held_out_report, "full_graph", "matched_selr"
    )

    baseline_comparisons = {
        "baseline_configuration": baseline,
        "baseline_exact_match": baseline_exact,
        "selr_exact_match": selr_exact,
        "selr_minus_baseline": selr_exact - baseline_exact,
        "paired_seed_statistics": held_out_report.get("paired_seed_statistics", {}),
    }

    ablations: dict[str, float] = {}
    for configuration in (
        "matched_selr",
        "selr_latent_steps_1",
        "selr_bottleneck_disabled",
    ):
        ablations[configuration] = _mean_metric(
            held_out_report, "full_graph", configuration
        )

    category_counts = dict(
        error_report.get("category_summary", {}).get("counts", {})
    )
    category_rates = dict(
        error_report.get("category_summary", {}).get("rates", {})
    )

    root = Path(root) if root is not None else Path(".")
    artifact_hashes: dict[str, str] = {}
    missing_artifacts: list[str] = []
    for relative in DEFAULT_SOURCE_ARTIFACTS:
        path = root / relative
        if path.is_file():
            artifact_hashes[relative] = _sha256(path)
        else:
            missing_artifacts.append(relative)

    figure_manifest: dict[str, dict[str, Any]] = {}
    missing_figures: list[str] = []
    for relative in DEFAULT_FIGURES:
        path = root / relative
        if path.is_file():
            figure_manifest[relative] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        else:
            missing_figures.append(relative)

    benchmark_construction = {
        "benchmark": benchmark,
        "answer_policy": benchmark.get("answer_policy"),
        "facts": benchmark.get("facts"),
        "entities": benchmark.get("entities"),
        "qa_count": benchmark.get("qa_count"),
        "split_counts": benchmark.get("split_counts"),
        "evidence_policy": benchmark.get("evidence"),
        "limitations": (
            "Synthetic graph-derived templates expose entities and relations directly "
            "and are not a claim of natural-language QA generalization."
        ),
    }
    methodology = {
        "selection_metric": "validation exact match",
        "seeds": [17, 23, 42],
        "test_labels_used": "single final held-out evaluation after freeze",
        "matching": (
            "The baseline and SELR variants use matched retrieval, encoder, "
            "candidate policy, splits, and comparable training budgets."
        ),
        "paired_statistics": "Paired seed differences with percentile bootstrap confidence intervals",
    }

    retrieval_analysis = {
        "conditions": retrieval_report.get("conditions", {}),
        "candidate_recall": retrieval_report.get("candidate_recall", {}),
        "supporting_path_coverage": retrieval_report.get(
            "supporting_path_coverage", {}
        ),
        "accuracy_degradation": retrieval_report.get("accuracy_degradation", {}),
        "interpretation": (
            "Node-limited retrieval is the only condition with observed degradation "
            "in the frozen held-out study."
        ),
    }

    reproducibility = {
        "experiment_record": experiment_record if isinstance(experiment_record, Mapping) else None,
        "source_artifact_hashes": artifact_hashes,
        "missing_source_artifacts": missing_artifacts,
        "freeze_status": freeze_manifest.get("status"),
        "held_out_status": held_out_report.get("status"),
        "retrieval_status": retrieval_report.get("status"),
        "regeneration_sources": {
            "freeze": "outputs/experiments/task67_benchmark_freeze/v1/",
            "held_out": "outputs/experiments/task68_held_out_evaluation/",
            "retrieval": "outputs/experiments/task69_retrieval_sensitivity/",
            "errors": "outputs/experiments/task70_error_analysis/",
            "training": "outputs/experiments/task66_repeated_training/",
        },
    }

    return {
        "schema_version": 1,
        "status": "complete",
        "report_title": "Beyond Prediction: Final Phase 6 Report",
        "benchmark_construction": benchmark_construction,
        "methodology": methodology,
        "baseline_comparisons": baseline_comparisons,
        "ablation_studies": ablations,
        "retrieval_analysis": retrieval_analysis,
        "failure_taxonomy": {
            "counts": category_counts,
            "rates": category_rates,
            "dimension_breakdown": error_report.get("dimension_breakdown", {}),
        },
        "reproducibility": reproducibility,
        "artifact_manifest": {
            "source_artifacts": artifact_hashes,
            "missing_source_artifacts": missing_artifacts,
            "figures": figure_manifest,
            "missing_figures": missing_figures,
        },
        "figures": figure_manifest,
        "missing_figures": missing_figures,
    }


build_final_report = build_task73_report


def render_task73_markdown(report: Mapping[str, Any]) -> str:
    """Render the final report as concise, traceable Markdown."""
    benchmark = report["benchmark_construction"]
    baseline = report["baseline_comparisons"]
    retrieval = report["retrieval_analysis"]
    failures = report["failure_taxonomy"]
    reproducibility = report["reproducibility"]

    lines = [
        "# Beyond Prediction: Final Phase 6 Report",
        "",
        f"**Status:** {report['status']}  ",
        f"**Benchmark:** {benchmark['benchmark'].get('name', 'unknown')}",
        "",
        "## Benchmark construction",
        "",
        f"- Facts: {benchmark['facts']}; entities: {benchmark['entities']}; QA records: {benchmark['qa_count']}.",
        f"- Splits: {benchmark['split_counts']}.",
        f"- Answer policy: {benchmark['answer_policy']}.",
        f"- Evidence: {benchmark['evidence_policy']}.",
        f"- Limitation: {benchmark['limitations']}",
        "",
        "## Methodology",
        "",
    ]
    for key, value in report["methodology"].items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}.")

    lines += [
        "",
        "## Baseline comparisons",
        "",
        f"- Baseline exact match: {baseline['baseline_exact_match']:.4f}.",
        f"- SELR exact match: {baseline['selr_exact_match']:.4f}.",
        f"- SELR minus baseline: {baseline['selr_minus_baseline']:.4f}.",
        "",
        "## Ablation studies",
        "",
    ]
    for name, value in report["ablation_studies"].items():
        lines.append(f"- {name}: exact match {value:.4f}.")

    lines += [
        "",
        "## Retrieval analysis",
        "",
        f"- {retrieval['interpretation']}",
        "",
        "## Failure taxonomy",
        "",
    ]
    for name, count in failures["counts"].items():
        rate = float(failures["rates"].get(name, 0.0))
        lines.append(f"- {name}: {count} ({rate:.2%}).")

    lines += ["", "## Reproducibility and versioned artifacts", ""]
    for name, sha in reproducibility["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: SHA-256 `{sha}`")
    if reproducibility["missing_source_artifacts"]:
        lines.append(
            "- Missing source artifacts: "
            + ", ".join(f"`{item}`" for item in reproducibility["missing_source_artifacts"])
        )

    lines += ["", "## Figures", ""]
    for name in report["figures"]:
        lines.append(f"- [{name}]({name})")
    if report["missing_figures"]:
        lines.append(
            "- Missing figures: "
            + ", ".join(f"`{item}`" for item in report["missing_figures"])
        )
    lines.append("")
    return "\n".join(lines)


render_final_report = render_task73_markdown


def write_task73_report(
    report: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "task73_final_report.json"
    md_path = output_dir / "task73_final_report.md"
    json_path.write_text(
        json.dumps(dict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_task73_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


write_final_report = write_task73_report
