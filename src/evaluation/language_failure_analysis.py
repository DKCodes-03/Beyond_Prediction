"""Task 89 attribution of language, retrieval, and reasoning failures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.graph_vs_natural_language import PARAPHRASE_FAMILIES
from src.evaluation.metrics import normalize_answer_ids

_CATEGORIES = (
    "correct",
    "language_understanding_failure",
    "retrieval_failure",
    "graph_reasoning_failure",
    "model_failure",
)


def _index_records(
    records: Sequence[Mapping[str, Any]],
    *,
    field: str,
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(records, (list, tuple)):
        raise ValueError(f"{field} must be a sequence")
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{field}[{index}] must be a mapping")
        qa_id = record.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"{field}[{index}].qa_id must be a non-empty string")
        if qa_id in indexed:
            raise ValueError(f"{field} contains duplicate qa_id {qa_id!r}")
        indexed[qa_id] = record
    return indexed


def _candidate_ids(prediction: Mapping[str, Any], *, field: str) -> tuple[str, ...]:
    candidates = prediction.get("candidate_answer_ids")
    if candidates is None:
        scores = prediction.get("answer_scores")
        if not isinstance(scores, (list, tuple)):
            raise ValueError(f"{field} must include candidate_answer_ids or answer_scores")
        candidates = []
        for index, score in enumerate(scores):
            if not isinstance(score, Mapping) or "answer_id" not in score:
                raise ValueError(f"{field}.answer_scores[{index}] must include answer_id")
            candidates.append(score["answer_id"])
    return normalize_answer_ids(
        candidates,
        field=f"{field}.candidate_answer_ids",
        allow_empty=True,
    )


def _prediction_ids(
    prediction: Mapping[str, Any],
    *,
    field: str,
) -> tuple[str, ...]:
    return normalize_answer_ids(
        prediction.get("predicted_answer_ids", []),
        field=f"{field}.predicted_answer_ids",
        allow_empty=True,
    )


def _classify(
    accepted: tuple[str, ...],
    graph_prediction: Mapping[str, Any],
    natural_prediction: Mapping[str, Any],
    *,
    field: str,
) -> tuple[str, dict[str, Any]]:
    graph_candidates = _candidate_ids(
        graph_prediction, field=f"{field}.graph_prediction"
    )
    natural_candidates = _candidate_ids(
        natural_prediction, field=f"{field}.natural_prediction"
    )
    if graph_candidates != natural_candidates:
        raise ValueError(f"{field} candidate pools differ across paired settings")

    graph_status = graph_prediction.get("status")
    natural_status = natural_prediction.get("status")
    allowed_statuses = {"ok", "retrieval_miss", "no_candidates", "model_error"}
    if not isinstance(graph_status, str) or graph_status not in allowed_statuses:
        raise ValueError(f"{field} has an invalid graph prediction status")
    if not isinstance(natural_status, str) or natural_status not in allowed_statuses:
        raise ValueError(f"{field} has an invalid natural-language prediction status")

    graph_answers = _prediction_ids(
        graph_prediction, field=f"{field}.graph_prediction"
    )
    natural_answers = _prediction_ids(
        natural_prediction, field=f"{field}.natural_prediction"
    )
    graph_correct = graph_status == "ok" and graph_answers == accepted
    natural_correct = natural_status == "ok" and natural_answers == accepted
    candidate_miss = not set(accepted).issubset(graph_candidates)

    if graph_status == "model_error" or natural_status == "model_error":
        category = "model_failure"
    elif (
        graph_status in {"retrieval_miss", "no_candidates"}
        or natural_status in {"retrieval_miss", "no_candidates"}
        or candidate_miss
    ):
        category = "retrieval_failure"
    elif not graph_correct:
        category = "graph_reasoning_failure"
    elif not natural_correct:
        category = "language_understanding_failure"
    else:
        category = "correct"

    return category, {
        "graph_prediction_correct": graph_correct,
        "natural_prediction_correct": natural_correct,
        "candidate_miss": candidate_miss,
        "candidate_count": len(graph_candidates),
        "accepted_candidate_count": len(set(accepted) & set(graph_candidates)),
        "graph_status": graph_status,
        "natural_status": natural_status,
        "graph_predicted_answer_ids": list(graph_answers),
        "natural_predicted_answer_ids": list(natural_answers),
    }


def _category_summary(
    counts: Mapping[str, int],
    categories: Sequence[str],
    example_count: int,
) -> dict[str, Any]:
    return {
        "example_count": example_count,
        "category_counts": {name: counts[name] for name in categories},
        "category_rates": {
            name: counts[name] / example_count if example_count else 0.0
            for name in categories
        },
    }


def _summarize_task70_report(
    report: Mapping[str, Any],
    *,
    expected_qa_records: Mapping[str, Mapping[str, Any]],
    representative_limit: int,
) -> dict[str, Any]:
    """Validate and aggregate Task 70's constrained-retrieval classifications."""
    task70_to_task89 = {
        "correct": "correct",
        "retrieval_failure": "retrieval_failure",
        "reasoning_failure": "graph_reasoning_failure",
        "answer_generation_failure": "model_failure",
    }
    if report.get("status") != "complete":
        raise ValueError("Task 70 report must have status 'complete'")
    expected_qa_ids = set(expected_qa_records)
    if report.get("qa_count") != len(expected_qa_ids):
        raise ValueError("Task 70 and Task 87 QA counts must match")
    runs = report.get("run_analyses")
    if not isinstance(runs, (list, tuple)) or not runs:
        raise ValueError("Task 70 report must contain run_analyses")

    counts: Counter[str] = Counter({name: 0 for name in _CATEGORIES})
    condition_counts: dict[str, Counter[str]] = {}
    run_counts: dict[str, Counter[str]] = {}
    representatives: dict[str, list[dict[str, Any]]] = {
        name: [] for name in _CATEGORIES
    }
    subtype_counts: dict[str, Counter[str]] = {
        name: Counter() for name in _CATEGORIES
    }
    subtype_representatives: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: {} for name in _CATEGORIES
    }
    total = 0
    seen_runs: set[str] = set()
    for run_index, run in enumerate(runs):
        if not isinstance(run, Mapping):
            raise ValueError(f"Task 70 run_analyses[{run_index}] must be a mapping")
        run_id = run.get("run_id")
        condition = run.get("retrieval_condition")
        if not isinstance(run_id, str) or not run_id.strip() or run_id in seen_runs:
            raise ValueError(f"Task 70 run_analyses[{run_index}] has invalid run_id")
        if not isinstance(condition, str) or not condition.strip():
            raise ValueError(f"Task 70 run {run_id!r} has invalid retrieval_condition")
        seen_runs.add(run_id)
        examples = run.get("examples")
        by_id = _index_records(
            examples,
            field=f"Task 70 run {run_id!r} examples",
        )
        if set(by_id) != expected_qa_ids:
            raise ValueError(f"Task 70 run {run_id!r} QA IDs do not match Task 87")
        run_category_counts: Counter[str] = Counter({name: 0 for name in _CATEGORIES})
        condition_counts.setdefault(
            condition, Counter({name: 0 for name in _CATEGORIES})
        )

        run_source_counts: Counter[str] = Counter(
            {name: 0 for name in task70_to_task89}
        )
        for qa_id in sorted(by_id):
            example = by_id[qa_id]
            if (
                example.get("retrieval_limitation") is not None
                and example["retrieval_limitation"] != condition
            ):
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} has a mismatched retrieval condition"
                )
            expected_answers = normalize_answer_ids(
                expected_qa_records[qa_id].get("accepted_answer_ids"),
                field=f"Task 87 {qa_id} accepted_answer_ids",
            )
            source_category = example.get("category")
            if source_category not in task70_to_task89:
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} has unknown category"
                )
            accepted = set(normalize_answer_ids(
                example.get("accepted_answer_ids"),
                field=f"Task 70 {run_id}/{qa_id} accepted_answer_ids",
            ))
            if tuple(sorted(accepted)) != expected_answers:
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} changed accepted answers"
                )
            predicted = set(normalize_answer_ids(
                example.get("predicted_answer_ids", []),
                field=f"Task 70 {run_id}/{qa_id} predicted_answer_ids",
                allow_empty=True,
            ))
            candidates = set(normalize_answer_ids(
                example.get("candidate_answer_ids", []),
                field=f"Task 70 {run_id}/{qa_id} candidate_answer_ids",
                allow_empty=True,
            ))
            candidate_miss = accepted.isdisjoint(candidates)
            if example.get("candidate_miss") != candidate_miss:
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} has inconsistent candidate_miss"
                )
            candidate_coverage_complete = accepted.issubset(candidates)
            evidence = example.get("evidence_availability")
            if evidence not in {"complete", "partial", "none"}:
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} has invalid evidence_availability"
                )
            status = example.get("status")
            is_correct = predicted == accepted
            if is_correct:
                expected_source_category = "correct"
            elif status == "model_error":
                expected_source_category = "answer_generation_failure"
            elif candidate_miss or evidence != "complete":
                expected_source_category = "retrieval_failure"
            else:
                expected_source_category = "reasoning_failure"
            if source_category != expected_source_category:
                raise ValueError(
                    f"Task 70 example {run_id}/{qa_id} classification is inconsistent "
                    "with its source taxonomy and recorded evidence"
                )

            run_source_counts[source_category] += 1
            if is_correct:
                category = "correct"
            elif status == "model_error":
                category = "model_failure"
            elif (
                status in {"retrieval_miss", "no_candidates"}
                or not candidate_coverage_complete
                or evidence != "complete"
            ):
                category = "retrieval_failure"
            else:
                category = "graph_reasoning_failure"
            if category == "retrieval_failure":
                failure_subtype = (
                    "empty_candidate_pool" if not candidates
                    else "partial_candidate_coverage" if not candidate_coverage_complete
                    else "incomplete_supporting_path" if evidence != "complete"
                    else "retrieval_status_failure"
                )
            elif category == "graph_reasoning_failure":
                failure_subtype = "complete_candidates_and_evidence"
            elif category == "model_failure":
                failure_subtype = "model_error"
            else:
                failure_subtype = None
            counts[category] += 1
            condition_counts[condition][category] += 1
            run_category_counts[category] += 1
            total += 1
            if category != "correct":
                representative = {
                    "source_cohort": "task70_constrained_retrieval",
                    "run_id": run_id,
                    "retrieval_condition": condition,
                    "qa_id": qa_id,
                    "question": example.get("question"),
                    "category": category,
                    "accepted_answer_ids": sorted(accepted),
                    "predicted_answer_ids": sorted(predicted),
                    "candidate_answer_ids": sorted(candidates),
                    "candidate_miss": candidate_miss,
                    "candidate_coverage_complete": candidate_coverage_complete,
                    "missing_candidate_answer_ids": sorted(accepted - candidates),
                    "candidate_count": example.get("candidate_count", len(candidates)),
                    "evidence_availability": evidence,
                    "supporting_path_coverage": example.get(
                        "supporting_path_coverage"
                    ),
                    "status": status,
                    "failure_subtype": failure_subtype,
                }
                if len(representatives[category]) < representative_limit:
                    representatives[category].append(representative)
                subtype_counts[category][failure_subtype] += 1
                subtype_examples = subtype_representatives[category].setdefault(
                    failure_subtype, []
                )
                if len(subtype_examples) < representative_limit:
                    subtype_examples.append(representative)

        reported_counts = run.get("category_counts")
        if isinstance(reported_counts, Mapping):
            for task70_category in task70_to_task89:
                if reported_counts.get(task70_category, 0) != run_source_counts[task70_category]:
                    raise ValueError(
                        f"Task 70 run {run_id!r} category counts do not match examples"
                    )
        run_counts[run_id] = run_category_counts

    total_from_runs = report.get("example_count")
    if total_from_runs != total:
        raise ValueError("Task 70 report example_count does not match its run examples")
    source_counts: Counter[str] = Counter({name: 0 for name in task70_to_task89})
    for run in runs:
        for example in run["examples"]:
            source_counts[example["category"]] += 1
    category_summary = report.get("category_summary")
    reported_counts = (
        category_summary.get("counts")
        if isinstance(category_summary, Mapping)
        else None
    )
    if not isinstance(reported_counts, Mapping):
        raise ValueError("Task 70 report category_summary.counts must be a mapping")
    for category in (
        "correct",
        "retrieval_failure",
        "reasoning_failure",
        "answer_generation_failure",
    ):
        reported_total = reported_counts.get(category)
        if reported_total != source_counts[category]:
            raise ValueError(
                f"Task 70 aggregate count for {category!r} does not match examples"
            )

    return {
        "source_task_id": 70,
        "qa_count": len(expected_qa_ids),
        "run_count": len(run_counts),
        "example_count": total,
        "aggregate": _category_summary(counts, _CATEGORIES, total),
        "failure_subtype_counts": {
            category: dict(sorted(values.items()))
            for category, values in subtype_counts.items()
            if values
        },
        "by_retrieval_condition": {
            condition: _category_summary(condition_counts[condition], _CATEGORIES, sum(condition_counts[condition].values()))
            for condition in sorted(condition_counts)
        },
        "by_run": {
            run_id: _category_summary(run_counts[run_id], _CATEGORIES, sum(run_counts[run_id].values()))
            for run_id in sorted(run_counts)
        },
        "representative_failures": representatives,
        "representative_failures_by_subtype": subtype_representatives,
        "classification_basis": (
            "A wrong answer is attributed to retrieval when any accepted answer is "
            "absent from candidates or the supporting path is incomplete. It is "
            "attributed to graph reasoning only when all accepted answers and the "
            "complete supporting path are available. This refines Task 70's original "
            "candidate-miss rule, which counted a miss only when no accepted answer "
            "was retrieved."
        ),
        "task70_source_category_counts": dict(source_counts),
    }


def build_task89_report(
    graph_qa_records: Sequence[Mapping[str, Any]],
    natural_qa_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
    graph_predictions_by_run: Mapping[str, Sequence[Mapping[str, Any]]],
    natural_predictions_by_run: Mapping[
        str, Mapping[str, Sequence[Mapping[str, Any]]]
    ],
    *,
    provenance: Mapping[str, Any] | None = None,
    representative_limit: int = 5,
    task70_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine Task 87 language controls with Task 70 retrieval/reasoning evidence."""
    if (
        isinstance(representative_limit, bool)
        or not isinstance(representative_limit, int)
        or representative_limit < 0
    ):
        raise ValueError("representative_limit must be a non-negative integer")
    if not isinstance(natural_qa_by_family, Mapping) or set(
        natural_qa_by_family
    ) != set(PARAPHRASE_FAMILIES):
        raise ValueError(
            f"natural_qa_by_family must contain exactly {list(PARAPHRASE_FAMILIES)!r}"
        )
    if not isinstance(graph_predictions_by_run, Mapping) or not graph_predictions_by_run:
        raise ValueError("graph_predictions_by_run must be non-empty")
    if set(graph_predictions_by_run) != set(natural_predictions_by_run):
        raise ValueError("graph and natural-language run identifiers must match")

    graph_qa = _index_records(graph_qa_records, field="graph_qa_records")
    if not graph_qa:
        raise ValueError("graph_qa_records must be non-empty")
    natural_qa: dict[str, dict[str, Mapping[str, Any]]] = {}
    for family in PARAPHRASE_FAMILIES:
        family_records = _index_records(
            natural_qa_by_family[family],
            field=f"natural_qa_by_family[{family!r}]",
        )
        if set(family_records) != set(graph_qa):
            raise ValueError(f"{family} QA IDs must match graph-derived QA IDs")
        for qa_id, record in family_records.items():
            graph_answers = normalize_answer_ids(
                graph_qa[qa_id].get("accepted_answer_ids"),
                field=f"graph QA {qa_id}.accepted_answer_ids",
            )
            natural_answers = normalize_answer_ids(
                record.get("accepted_answer_ids"),
                field=f"{family} QA {qa_id}.accepted_answer_ids",
            )
            if graph_answers != natural_answers:
                raise ValueError(f"{family} QA {qa_id} changed its accepted answers")
        natural_qa[family] = family_records

    category_counts: Counter[str] = Counter({name: 0 for name in _CATEGORIES})
    family_counts = {
        family: Counter({name: 0 for name in _CATEGORIES})
        for family in PARAPHRASE_FAMILIES
    }
    run_counts = {
        run_id: Counter({name: 0 for name in _CATEGORIES})
        for run_id in sorted(graph_predictions_by_run)
    }
    representatives: dict[str, list[dict[str, Any]]] = {
        name: [] for name in _CATEGORIES
    }
    total = 0

    for run_id in sorted(graph_predictions_by_run):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run identifiers must be non-empty strings")
        graph_by_id = _index_records(
            graph_predictions_by_run[run_id],
            field=f"graph_predictions_by_run[{run_id!r}]",
        )
        if set(graph_by_id) != set(graph_qa):
            raise ValueError(f"{run_id} graph prediction IDs must match QA IDs")
        family_predictions = natural_predictions_by_run[run_id]
        if not isinstance(family_predictions, Mapping) or set(
            family_predictions
        ) != set(PARAPHRASE_FAMILIES):
            raise ValueError(f"{run_id} natural predictions have invalid families")

        for family in PARAPHRASE_FAMILIES:
            natural_by_id = _index_records(
                family_predictions[family],
                field=f"natural_predictions_by_run[{run_id!r}][{family!r}]",
            )
            if set(natural_by_id) != set(graph_qa):
                raise ValueError(f"{run_id}/{family} prediction IDs must match QA IDs")

            for qa_id in sorted(graph_qa):
                qa_record = graph_qa[qa_id]
                natural_record = natural_qa[family][qa_id]
                graph_prediction = graph_by_id[qa_id]
                natural_prediction = natural_by_id[qa_id]
                accepted = normalize_answer_ids(
                    qa_record.get("accepted_answer_ids"),
                    field=f"graph QA {qa_id}.accepted_answer_ids",
                )
                category, outcome = _classify(
                    accepted,
                    graph_prediction,
                    natural_prediction,
                    field=f"{run_id}/{family}/{qa_id}",
                )
                category_counts[category] += 1
                family_counts[family][category] += 1
                run_counts[run_id][category] += 1
                total += 1
                if len(representatives[category]) < representative_limit:
                    representatives[category].append({
                        "source_cohort": "task87_oracle_retrieval",
                        "run_id": run_id,
                        "qa_id": qa_id,
                        "family": family,
                        "category": category,
                        "question": natural_record.get("question"),
                        "graph_derived_question": qa_record.get("question"),
                        "accepted_answer_ids": list(accepted),
                        **outcome,
                    })

    per_family_count = len(graph_qa) * len(graph_predictions_by_run)
    language_summary = _category_summary(category_counts, _CATEGORIES, total)
    task70_summary = (
        _summarize_task70_report(
            task70_report,
                expected_qa_records=graph_qa,
            representative_limit=representative_limit,
        )
        if task70_report is not None
        else None
    )
    if task70_summary is not None:
        for category in ("retrieval_failure", "graph_reasoning_failure", "model_failure"):
            representatives[category].extend(
                task70_summary["representative_failures"][category]
            )

    return {
        "schema_version": 2,
        "task_id": 89,
        "status": "completed",
        "attribution_policy": {
            "retrieval_failure": (
                "Any accepted answer is missing from the shared candidate pool, "
                "the supporting path is incomplete, or a paired prediction reports "
                "retrieval_miss/no_candidates."
            ),
            "graph_reasoning_failure": (
                "The complete accepted-answer candidate set and supporting path "
                "are available, but the graph-derived prediction is incorrect."
            ),
            "language_understanding_failure": (
                "Candidates cover every accepted answer and the paired "
                "graph-derived prediction is correct, but the natural-language "
                "prediction is incorrect."
            ),
            "model_failure": "Either paired prediction reports model_error.",
            "scope_note": (
                "Task 87 language attribution uses oracle retrieval. Task 70 "
                "constrained-retrieval classifications are reported as a separate "
                "cohort; the cohort rates are not pooled. Natural-language retrieval "
                "coverage is not evaluated here."
            ),
        },
        "qa_count": len(graph_qa),
        "run_count": len(graph_predictions_by_run),
        "family_count": len(PARAPHRASE_FAMILIES),
        "example_count": total,
        "aggregate": language_summary,
        "evaluation_cohorts": {
            "task87_oracle_retrieval_language": language_summary,
            "task70_constrained_retrieval": (
                task70_summary["aggregate"] if task70_summary is not None else None
            ),
        },
        "by_family": {
            family: _category_summary(
                family_counts[family], _CATEGORIES, per_family_count
            )
            for family in PARAPHRASE_FAMILIES
        },
        "by_run": {
            run_id: _category_summary(
                run_counts[run_id], _CATEGORIES, per_family_count
            )
            for run_id in sorted(run_counts)
        },
        "retrieval_reasoning_analysis": task70_summary,
        "representative_examples": representatives,
        "provenance": dict(provenance or {}),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _markdown_report(report: Mapping[str, Any]) -> str:
    aggregate = report["aggregate"]
    lines = [
        "# Task 89 Language Failure Attribution",
        "",
        f"- QA records: {report['qa_count']}",
        f"- Checkpoints: {report['run_count']}",
        f"- Paired QA/family examples: {report['example_count']}",
        "- Task 87 language control: matched graph-derived predictions with oracle retrieval",
        "",
        "## Task 87 language attribution",
        "",
        "| Category | Count | Rate |",
        "|---|---:|---:|",
    ]
    for category in _CATEGORIES:
        lines.append(
            f"| {category} | {aggregate['category_counts'][category]} "
            f"| {aggregate['category_rates'][category]:.6f} |"
        )
    lines.extend(["", "## By natural-language family", ""])
    lines.append("| Family | " + " | ".join(_CATEGORIES) + " |")
    lines.append("|---|" + "---:|" * len(_CATEGORIES))
    for family, result in report["by_family"].items():
        lines.append(
            f"| {family} | "
            + " | ".join(
                str(result["category_counts"][category])
                for category in _CATEGORIES
            )
            + " |"
        )
    task70 = report.get("retrieval_reasoning_analysis")
    if task70 is not None:
        task70_aggregate = task70["aggregate"]
        lines.extend([
            "",
            "## Task 70 constrained-retrieval attribution",
            "",
            f"- QA records: {task70['qa_count']}",
            f"- Runs: {task70['run_count']}",
            f"- Run/QA outcomes: {task70['example_count']}",
            "",
            "| Category | Count | Rate |",
            "|---|---:|---:|",
        ])
        for category in _CATEGORIES:
            lines.append(
                f"| {category} | {task70_aggregate['category_counts'][category]} "
                f"| {task70_aggregate['category_rates'][category]:.6f} |"
            )
        lines.extend([
            "",
            "### By retrieval condition",
            "",
            "| Condition | " + " | ".join(_CATEGORIES) + " |",
            "|---|" + "---:|" * len(_CATEGORIES),
        ])
        for condition, result in task70["by_retrieval_condition"].items():
            lines.append(
                f"| {condition} | "
                + " | ".join(
                    str(result["category_counts"][category])
                    for category in _CATEGORIES
                )
                + " |"
            )
        if task70["failure_subtype_counts"]:
            lines.extend(["", "### Retrieval/reasoning failure subtypes", ""])
            for category, subtypes in task70["failure_subtype_counts"].items():
                for subtype, count in subtypes.items():
                    lines.append(f"- {category} / {subtype}: {count}")

    failure_examples: list[Mapping[str, Any]] = []
    seen_examples: set[tuple[str, str, str, str]] = set()
    failure_categories = (
        "language_understanding_failure",
        "retrieval_failure",
        "graph_reasoning_failure",
        "model_failure",
    )
    for category in failure_categories:
        for example in report["representative_examples"][category]:
            if example["source_cohort"] == "task87_oracle_retrieval":
                key = (
                    example["source_cohort"],
                    example["run_id"],
                    example["qa_id"],
                    example.get("family", ""),
                )
                if key not in seen_examples:
                    failure_examples.append(example)
                    seen_examples.add(key)
    if task70 is not None:
        for category in failure_categories:
            for subtype_examples in task70["representative_failures_by_subtype"][
                category
            ].values():
                for example in subtype_examples:
                    key = (
                        example["source_cohort"],
                        example["run_id"],
                        example["qa_id"],
                        example["retrieval_condition"],
                    )
                    if key not in seen_examples:
                        failure_examples.append(example)
                        seen_examples.add(key)
    lines.extend(["", "## Representative failure examples", ""])
    if failure_examples:
        lines.extend([
            "| Category | Subtype | Cohort | Run / condition | QA ID | Evidence | Question |",
            "|---|---|---|---|---|---|---|",
        ])
        for example in failure_examples:
            question = str(example.get("question") or "").replace("|", "\\|").replace("\n", " ")
            evidence = example.get("evidence_availability", "candidate coverage recorded")
            subtype = example.get("failure_subtype")
            if subtype is None:
                subtype = "paired_language_regression"
            lines.append(
                f"| {example['category']} | {subtype} | {example['source_cohort']} "
                f"| {example['run_id']} / "
                f"{example.get('retrieval_condition', example.get('family', 'n/a'))} "
                f"| {example['qa_id']} | {evidence} | {question} |"
            )
    else:
        lines.append("No failures were observed in either cohort.")
    lines.extend([
        "",
        "## Interpretation",
        "",
        report["attribution_policy"]["scope_note"],
        "Language-understanding failures are only assigned when the paired "
        "graph-derived question succeeds and the shared candidate pool contains "
        "all accepted answers. Task 70 and Task 87 counts use separate denominators "
        "and are not pooled.",
        report["retrieval_reasoning_analysis"]["classification_basis"]
        if report.get("retrieval_reasoning_analysis") is not None
        else "",
        "",
    ])
    return "\n".join(lines)


def run_task89_analysis(
    task87_dir: str | Path,
    *,
    output_dir: str | Path = "outputs/experiments/task89_language_failure_analysis",
    task70_error_report: str | Path = (
        "outputs/experiments/reasoning_error_analysis/error_analysis.json"
    ),
    representative_limit: int = 5,
) -> dict[str, Any]:
    """Analyze Task 87 language controls and Task 70 retrieval evidence."""
    source = Path(task87_dir)
    task70_path = Path(task70_error_report)
    graph_qa_path = source / "graph_derived_qa.json"
    natural_qa_path = source / "natural_language_qa.json"
    graph_prediction_dir = source / "graph_derived_predictions"
    natural_prediction_dir = source / "natural_language_predictions"
    required = (
        graph_qa_path,
        natural_qa_path,
        graph_prediction_dir,
        natural_prediction_dir,
        task70_path,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Task 87 artifacts are missing: {missing!r}")

    graph_qa = _read_json(graph_qa_path)
    natural_qa = _read_json(natural_qa_path)
    task70_report = _read_json(task70_path)
    if not isinstance(natural_qa, Mapping):
        raise ValueError("natural_language_qa.json must contain a family mapping")
    if not isinstance(task70_report, Mapping):
        raise ValueError("Task 70 error analysis must contain a JSON object")
    graph_predictions: dict[str, list[dict[str, Any]]] = {}
    natural_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    input_paths = [graph_qa_path, natural_qa_path]

    graph_files = sorted(graph_prediction_dir.glob("*.json"))
    if not graph_files:
        raise ValueError("Task 87 graph-derived predictions are missing")
    for path in graph_files:
        graph_predictions[path.stem] = _read_json(path)
        input_paths.append(path)
        family_payload: dict[str, list[dict[str, Any]]] = {}
        for family in PARAPHRASE_FAMILIES:
            family_path = natural_prediction_dir / family / path.name
            if not family_path.is_file():
                raise FileNotFoundError(
                    f"Task 87 natural-language predictions are missing: {family_path}"
                )
            family_payload[family] = _read_json(family_path)
            input_paths.append(family_path)
        natural_predictions[path.stem] = family_payload

    provenance = {
        "task87": {
            "directory": str(source),
            "input_sha256": {
                str(path.relative_to(source)): _sha256(path)
                for path in sorted(input_paths)
            },
        },
        "task70": {
            "error_analysis_path": str(task70_path),
            "error_analysis_sha256": _sha256(task70_path),
        },
    }
    report = build_task89_report(
        graph_qa,
        natural_qa,
        graph_predictions,
        natural_predictions,
        provenance=provenance,
        representative_limit=representative_limit,
        task70_report=task70_report,
    )
    destination = Path(output_dir)
    json_path = destination / "task89_language_failure_analysis.json"
    markdown_path = destination / "task89_language_failure_analysis.md"
    checksum_path = destination / "task89_language_failure_analysis.json.sha256"
    payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _atomic_write(json_path, payload)
    _atomic_write(checksum_path, (hashlib.sha256(payload).hexdigest() + "\n").encode("ascii"))
    _atomic_write(markdown_path, _markdown_report(report).encode("utf-8"))
    report["output_paths"] = {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "sha256": str(checksum_path),
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Task 89 paired language/retrieval/reasoning failure analysis"
    )
    parser.add_argument(
        "--task87-dir",
        type=Path,
        default=Path("outputs/experiments/task87_graph_vs_natural_language"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task89_language_failure_analysis"),
    )
    parser.add_argument(
        "--task70-error-report",
        type=Path,
        default=Path("outputs/experiments/reasoning_error_analysis/error_analysis.json"),
    )
    parser.add_argument("--representative-limit", type=int, default=5)
    args = parser.parse_args(argv)
    report = run_task89_analysis(
        args.task87_dir,
        output_dir=args.output_dir,
        task70_error_report=args.task70_error_report,
        representative_limit=args.representative_limit,
    )
    print(json.dumps({
        "status": report["status"],
        "task_id": report["task_id"],
        "example_count": report["example_count"],
        "category_counts": report["aggregate"]["category_counts"],
        "task70_category_counts": report["retrieval_reasoning_analysis"][
            "aggregate"
        ]["category_counts"],
        "output_dir": str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
