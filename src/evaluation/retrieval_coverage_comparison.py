"""Task 90: compare retrieval for structured and natural-language questions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.held_out_evaluation import (
    candidate_recall,
    supporting_evidence_coverage,
)
from src.ingestion.natural_language_qa import PARAPHRASE_FAMILIES


def _records_by_id(records: Sequence[Mapping[str, Any]], kind: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(records, (list, tuple)):
        raise ValueError(f"{kind} must be a sequence")
    result: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{kind}[{index}] must be a mapping")
        qa_id = record.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"{kind}[{index}] must contain a non-empty qa_id")
        qa_id = qa_id.strip()
        if qa_id in result:
            raise ValueError(f"duplicate qa_id {qa_id!r} in {kind}")
        result[qa_id] = record
    if not result:
        raise ValueError(f"{kind} must contain at least one record")
    return result


def _validate_paired_qa(
    structured_qa: Sequence[Mapping[str, Any]],
    natural_qa: Sequence[Mapping[str, Any]],
    family: str,
) -> None:
    structured = _records_by_id(structured_qa, "structured QA")
    natural = _records_by_id(natural_qa, f"{family} natural-language QA")
    if set(structured) != set(natural):
        raise ValueError(
            f"{family} natural-language QA IDs do not match structured QA IDs"
        )
    for qa_id, structured_record in structured.items():
        natural_record = natural[qa_id]
        if set(map(str, structured_record.get("accepted_answer_ids", []))) != set(
            map(str, natural_record.get("accepted_answer_ids", []))
        ):
            raise ValueError(
                f"{family} natural-language QA {qa_id!r} changed its accepted answers"
            )
        if structured_record.get("supporting_path_fact_ids") != natural_record.get(
            "supporting_path_fact_ids"
        ):
            raise ValueError(
                f"{family} natural-language QA {qa_id!r} changed its supporting path"
            )


def _metrics(
    qa_records: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    recall = candidate_recall(qa_records, predictions)
    evidence = supporting_evidence_coverage(qa_records, predictions)
    return {
        "example_count": len(qa_records),
        "retrieval_coverage": {
            "examples_with_any_retrieved_answer": recall[
                "examples_with_any_gold_answer"
            ],
            "examples_with_all_retrieved_answers": recall[
                "examples_with_all_gold_answers"
            ],
            "any_answer_coverage_rate": recall["any_gold_answer_rate"],
            "all_answers_coverage_rate": recall["all_gold_answers_rate"],
        },
        "candidate_recall": recall,
        "supporting_path_coverage": evidence,
    }


def _aggregate(reports: Sequence[Mapping[str, Any]], metric_key: str) -> dict[str, float]:
    values = [
        float(report[metric_key])
        for report in reports
        if isinstance(report.get(metric_key), (int, float))
        and not isinstance(report.get(metric_key), bool)
    ]
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values)}


def build_task90_comparison_report(
    structured_qa_records: Sequence[Mapping[str, Any]] | None = None,
    natural_qa_by_family: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    structured_predictions_by_run: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    natural_predictions_by_run: (
        Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None
    ) = None,
    *,
    provenance: Mapping[str, Any] | None = None,
    graph_qa_records: Sequence[Mapping[str, Any]] | None = None,
    graph_predictions_by_run: Mapping[
        str, Sequence[Mapping[str, Any]]
    ] | None = None,
) -> dict[str, Any]:
    """Compare retrieval completeness for paired structured/NL questions."""
    if structured_qa_records is None:
        structured_qa_records = graph_qa_records
    if structured_predictions_by_run is None:
        structured_predictions_by_run = graph_predictions_by_run
    if structured_qa_records is None:
        raise ValueError("structured_qa_records must be provided")
    if natural_qa_by_family is None:
        raise ValueError("natural_qa_by_family must be provided")
    if structured_predictions_by_run is None:
        raise ValueError("structured_predictions_by_run must be provided")
    if natural_predictions_by_run is None:
        raise ValueError("natural_predictions_by_run must be provided")
    structured = _records_by_id(structured_qa_records, "structured QA")
    if not isinstance(natural_qa_by_family, Mapping):
        raise ValueError("natural_qa_by_family must be a mapping")
    if set(natural_qa_by_family) != set(PARAPHRASE_FAMILIES):
        raise ValueError(
            f"natural_qa_by_family must contain exactly {list(PARAPHRASE_FAMILIES)!r}"
        )
    if not isinstance(structured_predictions_by_run, Mapping) or not structured_predictions_by_run:
        raise ValueError("structured_predictions_by_run must be a non-empty mapping")
    if not isinstance(natural_predictions_by_run, Mapping):
        raise ValueError("natural_predictions_by_run must be a mapping")
    if set(structured_predictions_by_run) != set(natural_predictions_by_run):
        raise ValueError("structured and natural-language run identifiers must match")

    for family in PARAPHRASE_FAMILIES:
        _validate_paired_qa(
            structured_qa_records,
            natural_qa_by_family[family],
            family,
        )

    structured_metrics: dict[str, Any] = {}
    natural_metrics: dict[str, dict[str, Any]] = {}
    differences: dict[str, dict[str, Any]] = {}

    for run_id in sorted(structured_predictions_by_run):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        structured_run = _metrics(
            structured_qa_records,
            structured_predictions_by_run[run_id],
        )
        structured_metrics[run_id] = structured_run

        family_payload = natural_predictions_by_run[run_id]
        if not isinstance(family_payload, Mapping) or set(family_payload) != set(
            PARAPHRASE_FAMILIES
        ):
            raise ValueError(
                f"natural predictions for {run_id!r} have invalid families"
            )
        natural_metrics[run_id] = {}
        family_results: list[Mapping[str, Any]] = []
        for family in PARAPHRASE_FAMILIES:
            family_metrics = _metrics(
                natural_qa_by_family[family],
                family_payload[family],
            )
            natural_metrics[run_id][family] = family_metrics
            family_results.append(family_metrics)

        natural_metrics[run_id]["overall"] = {
            "example_count": sum(
                int(result["example_count"]) for result in family_results
            ),
            "candidate_recall": {
                key: value
                for key, value in natural_metrics[run_id][PARAPHRASE_FAMILIES[0]][
                    "candidate_recall"
                ].items()
            },
            "supporting_path_coverage": {
                key: value
                for key, value in natural_metrics[run_id][PARAPHRASE_FAMILIES[0]][
                    "supporting_path_coverage"
                ].items()
            },
            "retrieval_coverage": {
                key: value
                for key, value in natural_metrics[run_id][PARAPHRASE_FAMILIES[0]][
                    "retrieval_coverage"
                ].items()
            },
        }

        # Aggregate counts and rates across all families and QA examples.
        natural_metrics[run_id]["overall"] = _aggregate_paired_metrics(
            family_results,
            len(structured),
        )

        differences[run_id] = {
            setting: _difference(
                structured_run,
                natural_metrics[run_id][setting],
            )
            for setting in ("overall", *PARAPHRASE_FAMILIES)
        }

    return {
        "schema_version": 1,
        "task_id": 90,
        "status": "completed",
        "qa_count": len(structured),
        "run_count": len(structured_predictions_by_run),
        "natural_language_families": list(PARAPHRASE_FAMILIES),
        "structured_retrieval": structured_metrics,
        "natural_language_retrieval": natural_metrics,
        "structured_minus_natural": differences,
        "structured_metrics": structured_metrics,
        "natural_language_metrics": natural_metrics,
        "paired_delta": differences,
        "differences": differences,
        "provenance": dict(provenance or {}),
        "interpretation": (
            "Structured and natural-language questions are evaluated with identical "
            "accepted answers and supporting paths. Candidate recall measures gold "
            "answers present in retrieved candidates; supporting-path coverage "
            "measures complete declared witness facts."
        ),
    }


def _aggregate_paired_metrics(
    family_results: Sequence[Mapping[str, Any]],
    qa_count: int,
) -> dict[str, Any]:
    recall_candidates = [result["candidate_recall"] for result in family_results]
    evidence_results = [
        result["supporting_path_coverage"] for result in family_results
    ]
    total_gold = sum(int(result["total_gold_answers"]) for result in recall_candidates)
    covered_gold = sum(
        int(result["covered_gold_answers"]) for result in recall_candidates
    )
    total_edges = sum(
        int(result["total_supporting_edges"]) for result in evidence_results
    )
    covered_edges = sum(
        int(result["covered_supporting_edges"]) for result in evidence_results
    )
    examples_any = sum(
        int(result["examples_with_any_gold_answer"]) for result in recall_candidates
    )
    examples_all = sum(
        int(result["examples_with_all_gold_answers"]) for result in recall_candidates
    )
    complete_examples = sum(
        int(result["complete_examples"]) for result in evidence_results
    )
    total_examples = sum(int(result["example_count"]) for result in recall_candidates)
    recall = {
        "example_count": total_examples,
        "examples_with_any_gold_answer": examples_any,
        "examples_with_all_gold_answers": examples_all,
        "any_gold_answer_rate": (
            examples_any / total_examples if total_examples else 0.0
        ),
        "all_gold_answers_rate": (
            examples_all / total_examples if total_examples else 0.0
        ),
        "total_gold_answers": total_gold,
        "covered_gold_answers": covered_gold,
        "candidate_recall": covered_gold / total_gold if total_gold else 0.0,
    }
    evidence = {
        "example_count": total_examples,
        "complete_examples": complete_examples,
        "coverage_rate": complete_examples / total_examples if total_examples else 0.0,
        "covered_supporting_edges": covered_edges,
        "total_supporting_edges": total_edges,
        "supporting_edge_coverage": (
            covered_edges / total_edges if total_edges else 0.0
        ),
    }
    return {
        "example_count": total_examples,
        "retrieval_coverage": {
            "examples_with_any_retrieved_answer": examples_any,
            "examples_with_all_retrieved_answers": examples_all,
            "any_answer_coverage_rate": recall["any_gold_answer_rate"],
            "all_answers_coverage_rate": recall["all_gold_answers_rate"],
        },
        "candidate_recall": recall,
        "supporting_path_coverage": evidence,
    }


def _difference(
    structured: Mapping[str, Any],
    natural: Mapping[str, Any],
) -> dict[str, float]:
    return {
        "candidate_recall": (
            float(structured["candidate_recall"]["candidate_recall"])
            - float(natural["candidate_recall"]["candidate_recall"])
        ),
        "supporting_path_coverage": (
            float(
                structured["supporting_path_coverage"]["coverage_rate"]
            )
            - float(natural["supporting_path_coverage"]["coverage_rate"])
        ),
        "any_answer_retrieval_coverage": (
            float(
                structured["retrieval_coverage"]["any_answer_coverage_rate"]
            )
            - float(natural["retrieval_coverage"]["any_answer_coverage_rate"])
        ),
        "all_answers_retrieval_coverage": (
            float(
                structured["retrieval_coverage"]["all_answers_coverage_rate"]
            )
            - float(natural["retrieval_coverage"]["all_answers_coverage_rate"])
        ),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Task 90 Retrieval Coverage Comparison",
        "",
        f"- Structured QA records: {report['qa_count']}",
        f"- Checkpoints/runs: {report['run_count']}",
        "",
        "| Run | Setting | Candidate recall | Supporting-path coverage | "
        "Any-answer coverage | All-answer coverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for run_id, structured in report["structured_retrieval"].items():
        rows = [("structured", structured)]
        rows.extend(
            (setting, result)
            for setting, result in report["natural_language_retrieval"][run_id].items()
        )
        for setting, result in rows:
            lines.append(
                f"| {run_id} | {setting} "
                f"| {result['candidate_recall']['candidate_recall']:.6f} "
                f"| {result['supporting_path_coverage']['coverage_rate']:.6f} "
                f"| {result['retrieval_coverage']['any_answer_coverage_rate']:.6f} "
                f"| {result['retrieval_coverage']['all_answers_coverage_rate']:.6f} |"
            )
    lines.extend(["", "## Structured minus natural-language differences", ""])
    for run_id, settings in report["structured_minus_natural"].items():
        for setting, difference in settings.items():
            lines.append(
                f"- `{run_id}` / `{setting}`: candidate recall "
                f"{difference['candidate_recall']:+.6f}; supporting-path coverage "
                f"{difference['supporting_path_coverage']:+.6f}"
            )
    lines.extend(["", "## Interpretation", "", report["interpretation"], ""])
    return "\n".join(lines)


def run_task90_comparison(
    structured_qa_records: Sequence[Mapping[str, Any]],
    natural_qa_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
    structured_predictions_by_run: Mapping[
        str, Sequence[Mapping[str, Any]]
    ],
    natural_predictions_by_run: Mapping[
        str, Mapping[str, Sequence[Mapping[str, Any]]]
    ],
    *,
    output_dir: str | Path,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a checksummed Task 90 JSON report and Markdown summary."""
    report = build_task90_comparison_report(
        structured_qa_records,
        natural_qa_by_family,
        structured_predictions_by_run,
        natural_predictions_by_run,
        provenance=provenance,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "task90_retrieval_coverage_comparison.json"
    markdown_path = destination / "task90_retrieval_coverage_comparison.md"
    sidecar_path = json_path.with_name(json_path.name + ".sha256")

    payload = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _atomic_write(json_path, payload)
    _atomic_write(sidecar_path, (_sha256(json_path) + "\n").encode("ascii"))
    _atomic_write(
        markdown_path,
        (_markdown_report(report) + "\n").encode("utf-8"),
    )
    return {
        **report,
        "json_path": str(json_path),
        "sha256_path": str(sidecar_path),
        "markdown_path": str(markdown_path),
    }


def run_task90_analysis(
    task87_dir: str | Path,
    *,
    output_dir: str | Path = "outputs/experiments/task90_retrieval_coverage",
) -> dict[str, Any]:
    """Load Task 87 artifacts and run the structured/NL retrieval comparison."""
    source = Path(task87_dir)
    structured_path = source / "graph_derived_qa.json"
    natural_path = source / "natural_language_qa.json"
    structured_prediction_dir = source / "graph_derived_predictions"
    natural_prediction_dir = source / "natural_language_predictions"
    required = [
        structured_path,
        natural_path,
        structured_prediction_dir,
        natural_prediction_dir,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Task 87 artifacts are missing: {missing!r}")

    structured_qa = json.loads(structured_path.read_text(encoding="utf-8"))
    natural_qa = json.loads(natural_path.read_text(encoding="utf-8"))
    structured_predictions: dict[str, list[dict[str, Any]]] = {}
    natural_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    input_paths = [structured_path, natural_path]

    structured_files = sorted(structured_prediction_dir.glob("*.json"))
    if not structured_files:
        raise ValueError("Task 87 graph-derived predictions are missing")
    for path in structured_files:
        structured_predictions[path.stem] = json.loads(
            path.read_text(encoding="utf-8")
        )
        input_paths.append(path)
        natural_predictions[path.stem] = {}
        for family in PARAPHRASE_FAMILIES:
            family_path = natural_prediction_dir / family / path.name
            if not family_path.is_file():
                raise FileNotFoundError(
                    f"Missing natural-language prediction artifact: {family_path}"
                )
            natural_predictions[path.stem][family] = json.loads(
                family_path.read_text(encoding="utf-8")
            )
            input_paths.append(family_path)

    hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in input_paths
    }
    return run_task90_comparison(
        structured_qa,
        natural_qa,
        structured_predictions,
        natural_predictions,
        output_dir=output_dir,
        provenance={
            "source_task_id": 87,
            "source_task87_dir": str(source),
            "input_sha256": hashes,
        },
    )


# Task-facing aliases.
build_task90_report = build_task90_comparison_report
build_task90_retrieval_comparison_report = build_task90_comparison_report
build_task90_retrieval_coverage_report = build_task90_comparison_report
build_retrieval_coverage_comparison = build_task90_comparison_report
compare_retrieval_coverage = build_task90_comparison_report
run_task90_retrieval_comparison = run_task90_comparison
run_task90_comparison_report = run_task90_comparison
run_task90_retrieval_coverage = run_task90_comparison
run_retrieval_coverage_comparison = run_task90_comparison


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task 90 structured versus natural-language retrieval coverage"
    )
    parser.add_argument(
        "--task87-dir",
        type=Path,
        default=Path("outputs/experiments/task87_graph_vs_natural_language"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task90_retrieval_coverage_comparison"),
    )
    args = parser.parse_args(argv)
    report = run_task90_analysis(
        args.task87_dir,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "task_id": report["task_id"],
                "qa_count": report["qa_count"],
                "run_count": report["run_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
