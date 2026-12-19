"""Compare identical temporal QA queries on gold and extracted graphs."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import fact_signature
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources
from src.ingestion.preprocess import preprocess_facts


def _witness_evidence(
    prediction: Mapping[str, Any],
    facts_by_id: Mapping[str, Mapping[str, Any]],
    evidence_by_fact_id: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    witnesses = []
    for path in prediction.get("witness_paths", []):
        steps = []
        for fact_id in path.get("fact_ids", []):
            step = {
                "fact_id": fact_id,
                "graph_fact": facts_by_id.get(fact_id),
            }
            if evidence_by_fact_id is not None:
                step["extraction_records"] = evidence_by_fact_id.get(fact_id, [])
            steps.append(step)
        witnesses.append({"answer_id": path["answer_id"], "steps": steps})
    return witnesses


def _evaluate_gold_reference_explanations(
    questions: list[Mapping[str, Any]],
    pairs: list[dict[str, Any]],
    gold_graph: Any,
    extracted: Any,
) -> dict[str, Any]:
    reference_queries = []
    reference_explanations = []
    reference_metadata: dict[str, dict[str, Any]] = {}
    extracted_facts_by_signature = {
        fact_signature(fact): fact for fact in extracted.graph.facts
    }

    for question, pair in zip(questions, pairs, strict=True):
        accepted_ids = normalize_answer_ids(
            question["accepted_answer_ids"], field="accepted_answer_ids"
        )
        witnesses = {
            path["answer_id"]: path["fact_ids"]
            for path in pair["gold"]["witness_paths"]
        }
        for answer_index, answer_id in enumerate(accepted_ids):
            fact_ids = witnesses.get(answer_id)
            if fact_ids is None:
                raise ValueError(
                    f"gold graph has no explanation witness for {pair['qa_id']!r} "
                    f"answer {answer_id!r}"
                )
            path = []
            path_details = []
            for fact_id in fact_ids:
                fact = gold_graph.get_fact(fact_id)
                if fact is None:
                    raise ValueError(
                        f"gold explanation references missing fact {fact_id!r}"
                    )
                path.append({
                    field: fact[field]
                    for field in (
                        "subject_id",
                        "relation_id",
                        "object_id",
                        "timestamp",
                    )
                })
                extracted_fact = extracted_facts_by_signature.get(
                    fact_signature(fact)
                )
                path_details.append({
                    "gold_fact": fact,
                    "extracted_graph_fact": extracted_fact,
                    "extraction_records": (
                        extracted.evidence_by_fact_id.get(
                            extracted_fact["fact_id"], []
                        )
                        if extracted_fact is not None
                        else []
                    ),
                })

            reference_id = f"{pair['qa_id']}::gold-reference::{answer_index}"
            reference_queries.append({
                "qa_id": reference_id,
                "question": question["question"],
                "seed_entity_ids": question["seed_entity_ids"],
                "relation_sequence": question["relation_sequence"],
                "temporal_constraint": question["temporal_constraint"],
            })
            reference_explanations.append({
                "qa_id": reference_id,
                "answer_id": answer_id,
                "supporting_path": path,
            })
            reference_metadata[reference_id] = {
                "qa_id": pair["qa_id"],
                "answer_id": answer_id,
                "gold_reference_path": path_details,
            }

    gold_evaluation = evaluate_explanations(
        gold_graph, reference_queries, reference_explanations
    )
    extracted_evaluation = evaluate_explanations(
        extracted.graph, reference_queries, reference_explanations
    )

    def summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in evaluation.items()
            if key != "per_explanation"
        }

    gold_by_reference = {
        record["qa_id"]: record for record in gold_evaluation["per_explanation"]
    }
    extracted_by_reference = {
        record["qa_id"]: record
        for record in extracted_evaluation["per_explanation"]
    }
    per_answer = []
    for reference_id, metadata in reference_metadata.items():
        per_answer.append({
            **metadata,
            "gold_graph_evaluation": gold_by_reference[reference_id],
            "extracted_graph_evaluation": extracted_by_reference[reference_id],
        })

    metric_fields = (
        "factual_edge_support",
        "temporal_consistency",
        "supporting_path_validity",
    )
    gold_summary = summary(gold_evaluation)
    extracted_summary = summary(extracted_evaluation)
    return {
        "status": "evaluated",
        "method": "gold-reference structured witness paths evaluated against each graph",
        "scope_note": (
            "Measures graph support, temporal consistency, and path validity of "
            "deterministic gold-reference paths; it does not score generated "
            "natural-language explanations."
        ),
        "gold_graph": gold_summary,
        "extracted_graph": extracted_summary,
        "delta": {
            field: extracted_summary[field] - gold_summary[field]
            for field in metric_fields
        },
        "per_answer": per_answer,
    }


def _task132_comparison(
    questions: list[Mapping[str, Any]],
    pairs: list[dict[str, Any]],
    gold_graph: Any,
    extracted: Any,
    explanation_evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    gold_facts = {fact_signature(fact) for fact in gold_graph.facts}
    extracted_facts = {fact_signature(fact) for fact in extracted.graph.facts}
    shared_facts = gold_facts & extracted_facts
    gold_answer_count = gold_covered_answer_count = 0
    extracted_covered_answer_count = 0
    for question, pair in zip(questions, pairs, strict=True):
        accepted = set(normalize_answer_ids(
            question["accepted_answer_ids"], field="accepted_answer_ids"
        ))
        gold_predicted = set(pair["gold"]["predicted_answer_ids"])
        extracted_predicted = set(pair["extracted"]["predicted_answer_ids"])
        gold_answer_count += len(accepted)
        gold_covered_answer_count += len(accepted & gold_predicted)
        extracted_covered_answer_count += len(accepted & extracted_predicted)

    gold_fact_count = len(gold_facts)
    extracted_fact_count = len(extracted_facts)
    precision = len(shared_facts) / extracted_fact_count if extracted_fact_count else 0.0
    recall = len(shared_facts) / gold_fact_count if gold_fact_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    extracted_facts_by_id = {fact["fact_id"]: fact for fact in extracted.graph.facts}
    evidence_by_fact_id = extracted.evidence_by_fact_id
    gold_facts_by_id = {fact["fact_id"]: fact for fact in gold_graph.facts}
    explanations_by_qa: dict[str, list[dict[str, Any]]] = {}
    for explanation in explanation_evaluation["per_answer"]:
        explanations_by_qa.setdefault(explanation["qa_id"], []).append(explanation)

    def example(pair: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "qa_id": pair["qa_id"],
            "question": pair["question"],
            "seed_entity_ids": pair["seed_entity_ids"],
            "relation_sequence": pair["relation_sequence"],
            "temporal_constraint": pair["temporal_constraint"],
            "outcome": pair["outcome"],
            "missing_answer_ids": pair["missing_answer_ids"],
            "spurious_answer_ids": pair["spurious_answer_ids"],
            "gold_answer_ids": pair["gold"]["predicted_answer_ids"],
            "extracted_answer_ids": pair["extracted"]["predicted_answer_ids"],
            "gold_witnesses": _witness_evidence(
                pair["gold"], gold_facts_by_id
            ),
            "extracted_witnesses": _witness_evidence(
                pair["extracted"], extracted_facts_by_id, evidence_by_fact_id
            ),
            "explanation_comparisons": explanations_by_qa.get(pair["qa_id"], []),
        }

    success = next((pair for pair in pairs if pair["outcome"] == "exact_match"), None)
    failure = next(
        (
            pair for pair in pairs
            if pair["outcome"] != "exact_match"
            and pair["extracted"]["predicted_answer_ids"]
        ),
        next((pair for pair in pairs if pair["outcome"] != "exact_match"), None),
    )
    return {
        "schema_version": 1,
        "task_id": 132,
        "status": "complete",
        "metrics": {
            "answer": {
                "gold_exact_match_accuracy": 1.0,
                "extracted_exact_match_accuracy": (
                    sum(pair["outcome"] == "exact_match" for pair in pairs) / len(pairs)
                ),
                "exact_match_accuracy_drop": (
                    1.0
                    - sum(pair["outcome"] == "exact_match" for pair in pairs) / len(pairs)
                ),
            },
            "retrieval": {
                "gold_graph_covered_gold_answers": gold_covered_answer_count,
                "extracted_graph_covered_gold_answers": extracted_covered_answer_count,
                "total_gold_answers": gold_answer_count,
                "gold_graph_answer_coverage": (
                    gold_covered_answer_count / gold_answer_count
                    if gold_answer_count else 0.0
                ),
                "extracted_graph_answer_coverage": (
                    extracted_covered_answer_count / gold_answer_count
                    if gold_answer_count else 0.0
                ),
                "scope": "Accepted-answer coverage from deterministic graph traversal; retrieval and reasoning are not independently measured.",
            },
            "graph_coverage": {
                "shared_gold_facts": len(shared_facts),
                "gold_fact_count": gold_fact_count,
                "extracted_fact_count": extracted_fact_count,
                "gold_fact_recall": recall,
                "extracted_fact_precision": precision,
                "fact_f1": f1,
            },
            "explanation": {
                **explanation_evaluation,
            },
        },
        "stage_attribution": [
            {
                "stage": "extraction",
                "status": "measured",
                "evidence": "Direct fact-signature coverage between the gold and extracted graphs.",
            },
            {
                "stage": "retrieval_and_reasoning",
                "status": "not_separately_measured",
                "evidence": "The same deterministic graph traversal is applied to both graphs; this report cannot isolate retrieval from reasoning.",
            },
            {
                "stage": "explanation_evidence",
                "status": "measured",
                "evidence": "Gold-reference structured witness paths are scored against both graphs; this measures graph evidence support, not generated language.",
            },
            {
                "stage": "natural_language_explanation_generation",
                "status": "not_evaluated",
                "evidence": "This paired graph QA run does not generate natural-language explanations.",
            },
        ],
        "representative_examples": {
            "success": example(success) if success is not None else None,
            "failure": example(failure) if failure is not None else None,
        },
        "provenance": {
            "extraction_failure_counts": dict(Counter(
                f"{failure['stage']}:{failure['reason']}" for failure in extracted.failures
            )),
            "example_witnesses_include_extracted_fact_and_source_records": True,
        },
    }


def _answer_outcome(
    prediction: Mapping[str, Any], expected: set[str]
) -> tuple[str, list[str], list[str]]:
    actual = set(prediction["predicted_answer_ids"])
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if not missing and not extra:
        category = "exact_match"
    elif missing and extra:
        category = "missing_and_spurious_answers"
    elif extra:
        category = "spurious_answers"
    elif actual:
        category = "partial_answer_set"
    elif prediction["missing_entity_ids"]:
        category = "missing_seed_no_answer"
    else:
        category = "no_reachable_answer"
    return category, missing, extra


def run_extracted_graph_qa(
    manifest_path: str | Path, *, output_dir: str | Path
) -> dict[str, Any]:
    """Execute the paired graph-path comparison and save reproducible artifacts."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("expected extracted graph QA manifest schema_version 1")

    gold_path = path.parent / manifest["gold_facts"]
    questions_path = path.parent / manifest["questions"]
    gold_facts = json.loads(gold_path.read_text(encoding="utf-8"))
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    sources = [
        ExtractionSource(
            path.parent / item["path"],
            source_type=item.get("source_type"),
            anchor_date=item.get("anchor_date"),
        )
        for item in manifest["graph_sources"]
    ]
    inputs = {path, gold_path, questions_path, *(Path(source.path) for source in sources)}
    gold_graph = build_temporal_graph(preprocess_facts(gold_facts))
    gold_predictions = [graph_path_sanity_baseline(gold_graph, qa) for qa in questions]
    gold_metrics = compute_answer_metrics(questions, gold_predictions)
    if gold_metrics["exact_match_accuracy"] != 1.0:
        raise ValueError("gold graph does not reproduce all declared QA labels")

    extracted = build_graph_from_sources(sources, catalog=manifest["entity_catalog"])
    extracted_predictions = [
        graph_path_sanity_baseline(extracted.graph, qa) for qa in questions
    ]
    extracted_metrics = compute_answer_metrics(questions, extracted_predictions)
    pairs = []
    category_counts: Counter[str] = Counter()
    for qa, gold, prediction in zip(
        questions, gold_predictions, extracted_predictions, strict=True
    ):
        expected = set(normalize_answer_ids(qa["accepted_answer_ids"], field="accepted_answer_ids"))
        category, missing, extra = _answer_outcome(prediction, expected)
        category_counts[category] += 1
        pairs.append({
            "qa_id": gold["qa_id"],
            "question": qa["question"],
            "seed_entity_ids": qa["seed_entity_ids"],
            "relation_sequence": qa["relation_sequence"],
            "temporal_constraint": qa["temporal_constraint"],
            "gold": gold,
            "extracted": prediction,
            "outcome": category,
            "missing_answer_ids": missing,
            "spurious_answer_ids": extra,
        })

    artifacts = {
        "paired_predictions": "paired_predictions.json",
        "graph_evidence": "graph_evidence.json",
    }
    explanation_evaluation = _evaluate_gold_reference_explanations(
        questions, pairs, gold_graph, extracted
    )
    task132 = _task132_comparison(
        questions, pairs, gold_graph, extracted, explanation_evaluation
    )
    input_hashes = {}
    manifest_root = path.parent.resolve()
    for file in sorted(inputs):
        try:
            key = file.resolve().relative_to(manifest_root).as_posix()
        except ValueError:
            key = file.resolve().as_posix()
        input_hashes[key] = hashlib.sha256(file.read_bytes()).hexdigest()

    paired_payload = json.dumps(pairs, indent=2, sort_keys=True) + "\n"
    evidence_payload = json.dumps({
        "gold_facts": gold_graph.facts,
        "extracted_facts": extracted.graph.facts,
        "evidence_by_fact_id": extracted.evidence_by_fact_id,
        "extraction_failures": extracted.failures,
    }, indent=2, sort_keys=True) + "\n"
    report = {
        "schema_version": 1,
        "report": "task98_extracted_graph_qa",
        "method": "deterministic graph traversal with the same queries and cutoffs",
        "input_sha256": input_hashes,
        "gold_metrics": gold_metrics,
        "extracted_metrics": extracted_metrics,
        "exact_match_accuracy_drop": (
            gold_metrics["exact_match_accuracy"] - extracted_metrics["exact_match_accuracy"]
        ),
        "outcome_counts": dict(category_counts),
        "extraction_failure_counts": dict(Counter(
            f"{failure['stage']}:{failure['reason']}" for failure in extracted.failures
        )),
        "fact_counts": {"gold": gold_graph.fact_count, "extracted": extracted.graph.fact_count},
        "artifacts": artifacts,
        "task132_comparison": task132,
        "artifact_sha256": {
            artifacts["paired_predictions"]: hashlib.sha256(
                paired_payload.encode("utf-8")
            ).hexdigest(),
            artifacts["graph_evidence"]: hashlib.sha256(
                evidence_payload.encode("utf-8")
            ).hexdigest(),
        },
    }
    destination = Path(output_dir)
    for name, payload in (
        (artifacts["paired_predictions"], paired_payload),
        (artifacts["graph_evidence"], evidence_payload),
    ):
        _atomic_write(destination / name, payload)
    report_payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    _atomic_write(destination / "report.json", report_payload)
    _atomic_write(
        destination / "report.json.sha256",
        hashlib.sha256(report_payload.encode("utf-8")).hexdigest() + "\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Task 98 paired temporal QA evaluation.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_extracted_graph_qa(args.manifest, output_dir=args.output_dir)
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
