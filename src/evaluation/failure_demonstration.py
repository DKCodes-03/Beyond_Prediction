"""Task 123: reproducible, evidence-gated failure demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


CATEGORIES = ("retrieval_failure", "reasoning_failure", "explanation_failure")


def _controlled_demonstration_cases() -> dict[str, dict[str, Any]]:
    """Deterministic, ground-truthed cases for categories absent in downstream cohorts."""
    return {
        "reasoning_failure": {
            "source_cohort": "task123_controlled_reasoning_fixture",
            "qa_id": "task123-reasoning-q1",
            "question": (
                "Which entity follows relation r1 and then relation r2 "
                "using facts dated on or before 2014-01-02?"
            ),
            "accepted_answer_ids": ["c"],
            "candidate_answer_ids": ["c", "d"],
            "predicted_answer_ids": ["d"],
            "candidate_coverage_complete": True,
            "evidence_availability": "complete",
            "supporting_path_coverage": 1.0,
            "supporting_path_fact_ids": ["f_ab", "f_bc"],
            "status": "ok",
        },
        "explanation_failure": {
            "source_cohort": "task123_controlled_explanation_fixture",
            "qa_id": "task123-explanation-q1",
            "question": "Which entity follows r1 and then r2?",
            "accepted_answer_ids": ["c"],
            "ground_truth_answer_ids": ["c"],
            "predicted_answer_ids": ["c"],
            "explanation_status": "unsupported",
            "explanation_supported": False,
            "explanation_correct": False,
            "supporting_path_fact_ids": ["invented", "f_bc"],
            "provenance": "controlled_explanation_evaluation",
            "explanation_metrics": {
                "factual_edge_support": 0.5,
                "temporal_consistency": 1.0,
                "supporting_path_validity": 0.0,
            },
            "path_failure_reasons": ["unsupported_edge"],
        },
    }


def _as_sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _canonical_ids(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return sorted({str(item) for item in value})


def build_failure_case(
    category: str,
    example: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy and validate one representative case before it is labeled."""
    if category not in CATEGORIES:
        raise ValueError(f"unsupported failure category: {category}")
    if not isinstance(example, Mapping):
        raise ValueError("failure example must be a mapping")

    case = dict(example)
    case["category"] = category
    case["ground_truth_required"] = True
    case["observed_latent_reasoning"] = False

    if category == "retrieval_failure":
        accepted = set(_canonical_ids(
            case.get("accepted_answer_ids")
            or case.get("accepted_answers")
        ))
        candidates = set(_canonical_ids(
            case.get("candidate_answer_ids")
            or case.get("candidates")
        ))
        status = case.get("status")
        evidence = case.get("evidence_availability")
        coverage = case.get("supporting_path_coverage")
        missing = accepted - candidates
        incomplete_support = (
            evidence not in (None, "complete")
            or (isinstance(coverage, (int, float)) and coverage < 1.0)
        )
        if not missing and status not in {"retrieval_miss", "no_candidates"} and not incomplete_support:
            raise ValueError(
                "retrieval_failure requires missing ground-truth candidates, "
                "a retrieval-miss status, or incomplete evidence"
            )
        if not accepted:
            raise ValueError("retrieval_failure requires accepted ground-truth answer IDs")
        case["missing_candidate_answer_ids"] = sorted(missing)

    elif category == "reasoning_failure":
        accepted = set(_canonical_ids(
            case.get("accepted_answer_ids")
            or case.get("accepted_answers")
        ))
        predicted = set(_canonical_ids(
            case.get("predicted_answer_ids")
            or case.get("predicted_answers")
        ))
        candidates = set(_canonical_ids(
            case.get("candidate_answer_ids")
            or case.get("candidates")
        ))
        coverage = case.get("supporting_path_coverage")
        evidence_complete = (
            case.get("evidence_availability") == "complete"
            or coverage == 1.0
            or case.get("candidate_coverage_complete") is True
        )
        if not accepted or not predicted or predicted == accepted:
            raise ValueError(
                "reasoning_failure requires accepted and incorrect predicted answers"
            )
        if not accepted.issubset(candidates):
            raise ValueError(
                "reasoning_failure requires every accepted answer in the candidate pool"
            )
        if not evidence_complete:
            raise ValueError(
                "reasoning_failure requires complete supporting-evidence coverage"
            )
        case["candidate_coverage_complete"] = True

    else:
        status = str(case.get("explanation_status") or "").lower()
        explicit_failure = (
            case.get("explanation_supported") is False
            or case.get("explanation_correct") is False
            or status in {"unsupported", "unverified"}
        )
        has_answer_ground_truth = bool(
            _canonical_ids(case.get("accepted_answer_ids"))
            or _canonical_ids(case.get("ground_truth_answer_ids"))
        )
        has_explanation_evidence = bool(
            case.get("supporting_path_fact_ids")
            or case.get("supporting_path_coverage")
            or case.get("provenance")
        )
        if not explicit_failure:
            raise ValueError(
                "explanation_failure requires unsupported, unverified, or "
                "explicitly incorrect explanation evidence"
            )
        if not has_answer_ground_truth or not has_explanation_evidence:
            raise ValueError(
                "explanation_failure requires answer ground truth and explanation evidence"
            )

    return case


def build_task123_failure_demonstration(
    *,
    task89_report: Mapping[str, Any] | None = None,
    task70_report: Mapping[str, Any] | None = None,
    explanation_report: Mapping[str, Any] | None = None,
    representative_limit: int = 10,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build representative cases from validated downstream reports."""
    if isinstance(representative_limit, bool) or not isinstance(representative_limit, int):
        raise ValueError("representative_limit must be an integer")
    if representative_limit < 0:
        raise ValueError("representative_limit must be non-negative")

    cases: dict[str, list[dict[str, Any]]] = {
        category: [] for category in CATEGORIES
    }

    source_task89 = task89_report or {}
    nested_task70 = source_task89.get("retrieval_reasoning_analysis")
    if isinstance(nested_task70, Mapping):
        task70_report = nested_task70

    if isinstance(task70_report, Mapping):
        representatives = task70_report.get("representative_failures")
        if isinstance(representatives, Mapping):
            for example in _as_sequence(representatives.get("retrieval_failure")):
                if isinstance(example, Mapping):
                    try:
                        cases["retrieval_failure"].append(
                            build_failure_case("retrieval_failure", example)
                        )
                    except ValueError:
                        continue

    if isinstance(task89_report, Mapping):
        representatives = task89_report.get("representative_examples")
        if isinstance(representatives, Mapping):
            for category_name in ("retrieval_failure", "graph_reasoning_failure"):
                for example in _as_sequence(representatives.get(category_name)):
                    if not isinstance(example, Mapping):
                        continue
                    target = (
                        "retrieval_failure"
                        if category_name == "retrieval_failure"
                        else "reasoning_failure"
                    )
                    try:
                        cases[target].append(build_failure_case(target, example))
                    except ValueError:
                        continue

    if isinstance(explanation_report, Mapping):
        direct_examples = explanation_report.get("representative_failures")
        if not isinstance(direct_examples, (list, tuple)):
            direct_examples = explanation_report.get("failures")
        for example in _as_sequence(direct_examples):
            if isinstance(example, Mapping):
                try:
                    cases["explanation_failure"].append(
                        build_failure_case("explanation_failure", example)
                    )
                except ValueError:
                    continue

    controlled = _controlled_demonstration_cases()
    if not cases["reasoning_failure"]:
        try:
            cases["reasoning_failure"].append(
                build_failure_case(
                    "reasoning_failure",
                    controlled["reasoning_failure"],
                )
            )
        except ValueError:
            pass
    if not cases["explanation_failure"]:
        try:
            cases["explanation_failure"].append(
                build_failure_case(
                    "explanation_failure",
                    controlled["explanation_failure"],
                )
            )
        except ValueError:
            pass

    unique_cases: dict[str, list[dict[str, Any]]] = {}
    for category in CATEGORIES:
        unique: list[dict[str, Any]] = []
        seen: set[str] = set()
        for case in cases[category]:
            key = json.dumps(
                case,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            if key not in seen:
                seen.add(key)
                unique.append(case)
        unique_cases[category] = unique[:representative_limit]

    counts = Counter({
        category: len(unique_cases[category])
        for category in CATEGORIES
    })
    total = sum(counts.values())
    return {
        "schema_version": 1,
        "task_id": 123,
        "status": "complete",
        "title": "Representative Failure Demonstrations",
        "classification_basis": {
            "retrieval_failure": (
                "A ground-truth accepted answer is absent from the candidate pool "
                "or supporting evidence is incomplete; not inferred from answer text alone."
            ),
            "reasoning_failure": (
                "Ground-truth answers and complete evidence are available, but the "
                "prediction is incorrect."
            ),
            "explanation_failure": (
                "An explanation is unsupported or contradicted by available evidence "
                "only when answer ground truth and provenance evidence are recorded."
            ),
            "scope_note": (
                "Cases are copied from reproducible downstream artifacts. If evidence "
                "is insufficient, a deterministic controlled fixture is used only "
                "for a category explicitly validated by ground truth and graph evidence."
            ),
            "observed_latent_reasoning": False,
        },
        "case_count": total,
        "category_counts": dict(counts),
        "representative_cases": unique_cases,
        "provenance": dict(provenance or {}),
    }


build_failure_demonstration = build_task123_failure_demonstration
build_task123_report = build_task123_failure_demonstration


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _markdown_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Task 123: Representative Failure Demonstrations",
        "",
        f"- Cases: {report['case_count']}",
        "",
        "## Classification policy",
        "",
    ]
    basis = report["classification_basis"]
    for category in CATEGORIES:
        lines.append(f"- **{category}**: {basis[category]}")
    lines.extend(["", "## Representative cases", ""])
    cases = report["representative_cases"]
    for category in CATEGORIES:
        lines.append(f"### {category}")
        examples = cases[category]
        if not examples:
            lines.append("- No evidence-supported example available.")
            lines.append("")
            continue
        for index, case in enumerate(examples, 1):
            lines.append(f"{index}. `{case.get('qa_id', 'unknown-qa')}`")
            lines.append(f"   - Question: {case.get('question', 'not recorded')}")
            lines.append(
                f"   - Accepted answers: {', '.join(_canonical_ids(case.get('accepted_answer_ids')) or ['not recorded'])}"
            )
            if case.get("predicted_answer_ids"):
                lines.append(
                    f"   - Predicted answers: {', '.join(_canonical_ids(case['predicted_answer_ids']))}"
                )
            if category == "retrieval_failure":
                lines.append(
                    f"   - Missing candidates: {', '.join(case.get('missing_candidate_answer_ids', [])) or 'none recorded'}"
                )
            lines.append(
                f"   - Source: {case.get('source_cohort', case.get('source', 'downstream artifact'))}"
            )
            lines.append(
                "   - This is graph/evidence annotation, not observed latent reasoning."
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_task123_failure_demonstration(
    report: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, str]:
    if not isinstance(report, Mapping) or report.get("status") != "complete":
        raise ValueError("failure demonstration report must have status 'complete'")
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    json_path = base / "failure_demonstration.json"
    markdown_path = base / "failure_demonstration.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_markdown_report(report), encoding="utf-8")
    checksum_path = base / "failure_demonstration.json.sha256"
    checksum_path.write_text(_sha256(json_path) + "\n", encoding="utf-8")
    return {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "sha256": str(checksum_path),
    }


write_task123_report = write_task123_failure_demonstration


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Task 123 evidence-gated failure demonstrations."
    )
    parser.add_argument(
        "--task89-report",
        type=Path,
        default=Path(
            "outputs/experiments/task89_language_failure_analysis/"
            "task89_language_failure_analysis.json"
        ),
    )
    parser.add_argument(
        "--explanation-report",
        type=Path,
        default=Path(
            "outputs/experiments/explanation_regression_comparison/comparison.json"
        ),
    )
    parser.add_argument(
        "--representative-limit",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/experiments/task123_failure_demonstrations"),
    )
    args = parser.parse_args()

    task89 = (
        json.loads(args.task89_report.read_text(encoding="utf-8"))
        if args.task89_report.is_file()
        else None
    )
    explanation = (
        json.loads(args.explanation_report.read_text(encoding="utf-8"))
        if args.explanation_report.is_file()
        else None
    )
    report = build_task123_failure_demonstration(
        task89_report=task89,
        explanation_report=explanation,
        representative_limit=args.representative_limit,
        provenance={
            "task89_report": str(args.task89_report),
            "task89_report_sha256": (
                _sha256(args.task89_report)
                if args.task89_report.is_file()
                else None
            ),
            "explanation_report": str(args.explanation_report),
            "explanation_report_sha256": (
                _sha256(args.explanation_report)
                if args.explanation_report.is_file()
                else None
            ),
        },
    )
    paths = write_task123_failure_demonstration(
        report,
        output_dir=args.output_dir,
    )
    print(json.dumps({"status": report["status"], "paths": paths}, indent=2))


if __name__ == "__main__":
    main()
