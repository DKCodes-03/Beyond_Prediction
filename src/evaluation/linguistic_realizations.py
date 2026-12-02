"""Task 85: deterministic multiple linguistic realizations for natural-language QA."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.ingestion.natural_language_qa import (
    export_realization_distribution_statistics,
    generate_multiple_linguistic_realizations,
    validate_semantic_equivalence,
)


def build_task85_realization_report(
    qa_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 85,
    realizations_per_family: int = 3,
) -> dict[str, Any]:
    """Build and validate the complete Task 85 realization report."""
    if not isinstance(qa_records, (list, tuple)):
        raise ValueError("qa_records must be a sequence")
    if not qa_records:
        raise ValueError("qa_records must be a non-empty sequence")
    generated = generate_multiple_linguistic_realizations(
        qa_records,
        seed=seed,
        realizations_per_family=realizations_per_family,
    )
    return {
        "status": generated["status"],
        "task_id": 85,
        "dataset_version": generated["dataset_version"],
        "seed": seed,
        "realizations_per_family": realizations_per_family,
        "qa_count": len(generated["qa_records"]),
        "realization_count": generated["distribution_statistics"]["realization_count"],
        "template_registry": generated["template_registry"],
        "semantic_equivalence": generated["semantic_equivalence"],
        "distribution_statistics": generated["distribution_statistics"],
        "qa_records": generated["qa_records"],
    }


def run_task85_linguistic_realizations(
    *,
    qa_records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    seed: int = 85,
    realizations_per_family: int = 3,
) -> dict[str, Any]:
    """Export JSON and Markdown Task 85 artifacts."""
    report = build_task85_realization_report(
        qa_records,
        seed=seed,
        realizations_per_family=realizations_per_family,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    json_path = destination / "task85_linguistic_realizations.json"
    distribution_path = destination / "task85_realization_distribution.json"
    markdown_path = destination / "task85_linguistic_realizations.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    distribution_path.write_text(
        json.dumps(report["distribution_statistics"], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    distribution = report["distribution_statistics"]
    lines = [
        "# Task 85 Linguistic Realization Report",
        "",
        f"- Status: `{report['status']}`",
        f"- QA records: {report['qa_count']}",
        f"- Realizations per QA/family: {realizations_per_family}",
        f"- Total realizations: {distribution['realization_count']}",
        f"- Unique realizations: {distribution['unique_realization_count']}",
        f"- Semantic equivalence: `{report['semantic_equivalence']['status']}`",
        "",
        "## Family distribution",
        "",
    ]
    for family, count in distribution["family_counts"].items():
        lines.append(f"- `{family}`: {count}")
    lines.extend(["", "## Question-type distribution", ""])
    for question_type, count in distribution["question_type_counts"].items():
        lines.append(f"- `{question_type}`: {count}")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        **report,
        "json_path": str(json_path),
        "distribution_path": str(distribution_path),
        "markdown_path": str(markdown_path),
    }


# Task-facing aliases.
generate_linguistic_realizations = generate_multiple_linguistic_realizations
generate_multiple_realizations = generate_multiple_linguistic_realizations
validate_linguistic_realizations = validate_semantic_equivalence
export_distribution_statistics = export_realization_distribution_statistics
build_realization_report = build_task85_realization_report
run_task85_realizations = run_task85_linguistic_realizations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task 85 deterministic linguistic realizations"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reports/task85_linguistic_realizations"),
    )
    parser.add_argument("--seed", type=int, default=85)
    parser.add_argument("--realizations-per-family", type=int, default=3)
    args = parser.parse_args(argv)

    # The Task 84 review fixture is a bounded default for a standalone smoke run.
    from src.ingestion.natural_language_qa import _task84_review_fixture

    report = run_task85_linguistic_realizations(
        qa_records=_task84_review_fixture(),
        output_dir=args.output_dir,
        seed=args.seed,
        realizations_per_family=args.realizations_per_family,
    )
    print(json.dumps({
        "status": report["status"],
        "task_id": 85,
        "qa_count": report["qa_count"],
        "realization_count": report["distribution_statistics"]["realization_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
