"""Export auditable examples of temporal explanation outcomes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.explanation_benchmark import load_explanation_graph
from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_utils import fact_signature
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.explanation_targets import _render_path
from src.retrieval.temporal_filter import filter_facts_by_temporal_constraint


def _read(path: Path, checksums: dict[str, str], key: str) -> Any:
    payload = path.read_bytes()
    checksums[key] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def build_explanation_case_studies(
    facts_path: str | Path,
    questions_path: str | Path,
    comparison_path: str | Path,
    *,
    alignment_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select and verify representative generated paths and their references."""
    facts_file = Path(facts_path)
    comparison_file = Path(comparison_path)
    checksums = {"facts": hashlib.sha256(facts_file.read_bytes()).hexdigest()}
    questions = _read(Path(questions_path), checksums, "test")
    comparison = _read(comparison_file, checksums, "comparison")
    if comparison.get("status") != "complete" or any(
        comparison.get("input_sha256", {}).get(key) != checksums[key]
        for key in ("facts", "test")
    ):
        raise ValueError("comparison is incomplete or its graph/QA inputs have changed")
    artifacts = comparison["artifacts"]
    answers = _read(comparison_file.parent / artifacts["after_predictions"], checksums, "answers")
    rows = _read(comparison_file.parent / artifacts["after_explanations"], checksums, "predictions")
    compute_answer_metrics(questions, answers)
    answer_by_id = {row["qa_id"]: row for row in answers}
    qa_by_id = {row["qa_id"]: row for row in questions}
    by_id = {row["qa_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(qa_by_id):
        raise ValueError("explanation predictions must cover the test QA IDs exactly")
    graph = load_explanation_graph(facts_file)
    fact_index = {fact_signature(fact): fact for fact in graph.facts}

    def edge_details(claim: dict[str, Any], qa: dict[str, Any]) -> dict[str, Any]:
        fact = fact_index.get(fact_signature(claim))
        if fact is not None and claim.get("fact_id", fact["fact_id"]) != fact["fact_id"]:
            fact = None
        return {
            "claim": claim,
            "matched_graph_fact": fact,
            "within_temporal_constraint": bool(
                filter_facts_by_temporal_constraint([claim], qa["temporal_constraint"])
            ),
        }

    ordered = sorted(rows, key=lambda row: (-row["evaluation"]["supported_edge_count"], row["qa_id"]))
    selection = {}
    success = next((row for row in ordered if row["evaluation"]["supporting_path_valid"]), None)
    if success:
        selection[success["qa_id"]] = "valid_generated_path"
    if alignment_path is not None:
        alignment = _read(Path(alignment_path), checksums, "alignment")
        if any(
            alignment["input_sha256"].get(key) != checksums[key]
            for key in ("facts", "test", "comparison", "predictions")
        ):
            raise ValueError("alignment trace does not match the comparison inputs")
        for case in alignment["cases"]:
            if case["kind"] == "invalid_generated_path":
                selection.setdefault(case["qa_id"], "alignment_failure")

    categories = (
        ("unsupported_edge", lambda row: "unsupported_edge" in row["evaluation"]["path_failure_reasons"]),
        ("temporal_violation", lambda row: "temporal_violation" in row["evaluation"]["path_failure_reasons"]),
        ("invalid_path_format", lambda row: row["generation_status"] == "invalid_path_format"),
        ("missing_eos", lambda row: row["generation_status"] == "missing_eos"),
    )
    for label, matches in categories:
        example = next((row for row in ordered if row["qa_id"] not in selection and matches(row)), None)
        if example is not None:
            selection[example["qa_id"]] = label
    if not selection:
        selection[ordered[0]["qa_id"]] = "invalid_generated_path"

    selected_questions = [qa_by_id[qa_id] for qa_id in selection]
    outputs = [by_id[qa_id] for qa_id in selection]
    scores = evaluate_explanations(graph, selected_questions, outputs)["per_explanation"]
    cases = []
    for output, qa, score in zip(outputs, selected_questions, scores, strict=True):
        qa_id = qa["qa_id"]
        accepted = normalize_answer_ids(qa["accepted_answer_ids"])
        if score != output["evaluation"] or output["answer_id"] != accepted[0]:
            raise ValueError(f"stored evaluation disagrees with recomputation for {qa_id!r}")
        oracle = graph_path_sanity_baseline(graph, qa)
        witness = next(
            (path["fact_ids"] for path in oracle["witness_paths"] if path["answer_id"] == accepted[0]),
            None,
        )
        if witness is None:
            raise ValueError(f"no graph-supported reference for {qa_id!r}")
        path = [graph.get_fact(fact_id) for fact_id in witness]
        predicted = normalize_answer_ids(answer_by_id[qa_id]["predicted_answer_ids"], allow_empty=True)
        cases.append({
            "selection": selection[qa_id],
            "qa_id": qa_id,
            "question": qa["question"],
            "seed_entity_ids": qa["seed_entity_ids"],
            "relation_sequence": qa["relation_sequence"],
            "temporal_constraint": qa["temporal_constraint"],
            "answer": {
                "accepted_ids": list(accepted),
                "predicted_ids": list(predicted),
                "exact_match": accepted == predicted,
                "explanation_target_id": accepted[0],
            },
            "verified_graph_reference": {
                "text": _render_path(path),
                "supporting_path": path,
            },
            "generated_explanation": {
                "status": output["generation_status"],
                "text": output["generated_text"],
                "edge_evidence": [edge_details(claim, qa) for claim in output["supporting_path"]],
                "metrics": score,
            },
        })

    references = [
        {
            "qa_id": case["qa_id"],
            "answer_id": case["answer"]["explanation_target_id"],
            "supporting_path": case["verified_graph_reference"]["supporting_path"],
        }
        for case in cases
    ]
    reference_scores = evaluate_explanations(graph, selected_questions, references)["per_explanation"]
    for case, metrics in zip(cases, reference_scores, strict=True):
        if not metrics["supporting_path_valid"]:
            raise ValueError(f"reference path failed verification for {case['qa_id']!r}")
        case["verified_graph_reference"]["metrics"] = metrics

    return {
        "schema_version": 1,
        "report": "task106_explanation_case_studies",
        "seed": comparison["seed"],
        "input_sha256": checksums,
        "total_test_questions": len(questions),
        "valid_generated_path_count": sum(row["evaluation"]["supporting_path_valid"] for row in rows),
        "generation_status_counts": dict(Counter(row["generation_status"] for row in rows)),
        "path_failure_reason_counts": dict(Counter(
            reason for row in rows for reason in row["evaluation"]["path_failure_reasons"]
        )),
        "selection_policy": (
            "Include a valid generation when available, the alignment failure when supplied, "
            "and distinct examples for edge support, temporal validity, path format, and decoding termination."
        ),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Task 106 explanation case studies.")
    for flag in ("facts", "questions", "comparison", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--alignment", type=Path)
    args = parser.parse_args()
    report = build_explanation_case_studies(
        args.facts, args.questions, args.comparison, alignment_path=args.alignment,
    )
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
