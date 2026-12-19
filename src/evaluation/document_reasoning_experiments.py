"""Development-only multi-hop, distractor, and source-retrieval diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

from src.evaluation.metrics import compute_answer_metrics
from src.evaluation.oracle_candidate_experiment import (
    build_oracle_evidence,
    evaluate_oracle_candidates,
)
from src.evaluation.task137_runner import (
    _evaluate_extracted_development_graphs,
    _evaluate_task137_learned_checkpoint,
)
from src.training.train_document_oracle import load_document_oracle


def build_two_hop_questions(qa_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Derive unique, unambiguous two-hop paths from same-document reference facts."""
    by_document: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    for qa in qa_records:
        evidence, _ = build_oracle_evidence(qa)
        for fact in evidence["facts"]:
            by_document[qa["document_id"]].add((
                fact["subject_id"], fact["relation_id"], fact["object_id"], fact["timestamp"],
            ))
    questions = []
    seen = set()
    for document_id, fact_set in sorted(by_document.items()):
        facts = sorted(fact_set)
        for source, first_relation, middle, first_date in facts:
            for subject, second_relation, target, second_date in facts:
                if subject != middle or target in (source, middle):
                    continue
                if any(a == source and b == target for a, _, b, _ in facts):
                    continue
                targets = {
                    end for start, rel, intermediate, _ in facts
                    if start == source and rel == first_relation
                    for second_start, rel2, end, _ in facts
                    if second_start == intermediate and rel2 == second_relation
                }
                key = (document_id, source, first_relation, second_relation)
                if targets != {target} or key in seen:
                    continue
                seen.add(key)
                question = (
                    f"Starting from {source}, follow {first_relation} and then "
                    f"{second_relation}. Which entity is reached?"
                )
                questions.append({
                    "qa_id": f"two_hop_{len(questions) + 1:04d}",
                    "document_id": document_id,
                    "plain_text": {"question": question},
                    "srq": {
                        "seed_entity": source,
                        "relation_path": [first_relation, second_relation],
                        "answer": [target],
                    },
                    "reference_graph_facts": [
                        {"subject": source, "predicate": first_relation,
                         "object": middle, "timestamp": first_date},
                        {"subject": middle, "predicate": second_relation,
                         "object": target, "timestamp": second_date},
                    ],
                })
    if not questions:
        raise ValueError("no unambiguous two-hop paths found")
    return questions


def add_synthetic_foil(questions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Add a disconnected synthetic path sharing both relations."""
    result = []
    for question in questions:
        facts = [dict(fact) for fact in question["reference_graph_facts"]]
        source = f"synthetic_foil_source_{question['qa_id']}"
        middle = f"synthetic_foil_middle_{question['qa_id']}"
        target = f"synthetic_foil_target_{question['qa_id']}"
        relations = question["srq"]["relation_path"]
        facts.extend([
            {"subject": source, "predicate": relations[0], "object": middle,
             "timestamp": facts[0]["timestamp"]},
            {"subject": middle, "predicate": relations[1], "object": target,
             "timestamp": facts[-1]["timestamp"]},
        ])
        result.append({**question, "reference_graph_facts": facts})
    return result


def counterfactual_foil_questions(
    foil_questions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Ask the same two-hop query from the other seed without changing evidence."""
    result = []
    for question in foil_questions:
        seed = f"synthetic_foil_source_{question['qa_id']}"
        target = f"synthetic_foil_target_{question['qa_id']}"
        relations = question["srq"]["relation_path"]
        result.append({
            **question,
            "qa_id": f"counterfactual_{question['qa_id']}",
            "plain_text": {
                "question": f"Starting from {seed}, follow {relations[0]} and then "
                            f"{relations[1]}. Which entity is reached?",
            },
            "srq": {
                "seed_entity": seed, "relation_path": relations, "answer": [target],
            },
        })
    return result


def last_relation_baseline(questions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = []
    predictions = []
    for qa in questions:
        evidence, answers = build_oracle_evidence(qa)
        relation = evidence["query_context"]["relation_sequence"][-1]
        objects = sorted({
            fact["object_id"] for fact in evidence["facts"]
            if fact["relation_id"] == relation
        })
        labels.append({"qa_id": qa["qa_id"], "accepted_answer_ids": answers})
        predictions.append({
            "qa_id": qa["qa_id"], "status": "ok", "predicted_answer_ids": objects,
        })
    return compute_answer_metrics(labels, predictions)


def select_relation_distractors(
    qa_records: Sequence[Mapping[str, Any]], *, limit: int = 4,
) -> dict[str, list[str]]:
    """Select other annotated objects with a matching relation, same document first."""
    if type(limit) is not int or limit < 1:
        raise ValueError("distractor limit must be a positive integer")
    sources = []
    for qa in qa_records:
        evidence, _ = build_oracle_evidence(qa)
        sources.extend(
            (qa["document_id"], fact["relation_id"], fact["object_id"])
            for fact in evidence["facts"]
        )
    selected = {}
    for qa in qa_records:
        evidence, answers = build_oracle_evidence(qa)
        excluded = {item.casefold() for item in evidence["candidate_answer_ids"] + answers}
        relations = set(evidence["query_context"]["relation_sequence"])
        choices = sorted({
            (doc != qa["document_id"], obj.casefold(), obj)
            for doc, relation, obj in sources
            if relation in relations and obj.casefold() not in excluded
        })
        distractors = []
        seen = set(excluded)
        for _, _, obj in choices:
            if obj.casefold() not in seen:
                distractors.append(obj)
                seen.add(obj.casefold())
            if len(distractors) == limit:
                break
        if distractors:
            selected[qa["qa_id"]] = distractors
    return selected


def evaluate_source_retrieval(
    root: Path,
    qa_records: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    runtime: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the established source-extraction and constrained retrieval benchmark."""
    spec_path = root / "outputs" / "task137" / "compatibility_benchmark_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    retrieval_path = root / "configs" / "retrieval_config.yaml"
    retrieval_config = yaml.safe_load(retrieval_path.read_text(encoding="utf-8"))
    runtime.retrieval_settings = {
        key: retrieval_config[key] for key in ("strategy", "max_hops", "max_nodes", "max_edges")
    }
    normalized, _, extraction, _, _, extracted = _evaluate_extracted_development_graphs(
        qa_records, documents, spec["thresholds"],
    )
    learned, predictions, _, _, _, _ = _evaluate_task137_learned_checkpoint(
        qa_records, documents, normalized, extracted, spec, runtime, runtime.provenance or {},
    )
    return {
        "scope": "Development source-extracted graphs and constrained retrieval; no oracle facts supplied.",
        "retrieval_settings": dict(runtime.retrieval_settings),
        "retrieval_config_sha256": hashlib.sha256(retrieval_path.read_bytes()).hexdigest(),
        "metrics": learned["metrics"],
        "answer_metrics": learned["answer_metrics"],
        "passage_retrieval_fallback": learned["passage_retrieval_fallback"],
        "source_extraction": extraction,
        "limitations": (
            "Task 137 retrieval_recall measures the fraction of questions with at "
            "least one matching reference fact, not complete multi-fact recall. "
            "The passage fallback is a separate retrieval/extractive path, not SELR reasoning."
        ),
    }, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output_dir or root / "outputs" / "experiments" / "document_reasoning").resolve()
    development = root / "data" / "raw" / "data_collection" / "development"
    qa_path = development / "development_qa.json"
    documents_path = development / "development_collection.json"
    qa_records = json.loads(qa_path.read_text(encoding="utf-8"))
    documents = json.loads(documents_path.read_text(encoding="utf-8"))
    if not qa_records or any(qa.get("collection") != "development" for qa in qa_records):
        raise ValueError("only development QA records may be evaluated")
    torch.set_num_threads(2)
    checkpoint = root / "outputs" / "experiments" / "document_oracle" / "document_oracle.pt"
    runtime = load_document_oracle(checkpoint)

    two_hop = build_two_hop_questions(qa_records)
    clean_report, clean_rows = evaluate_oracle_candidates(two_hop, runtime)
    clean_report["protocol"] = (
        "Two annotated path facts from the same document, without a direct "
        "seed-to-answer fact. Generated questions and subject/object candidates; "
        "no retrieval."
    )
    clean_report["last_relation_baseline_metrics"] = last_relation_baseline(two_hop)
    foil_questions = add_synthetic_foil(two_hop)
    foil_report, foil_rows = evaluate_oracle_candidates(foil_questions, runtime)
    foil_report["protocol"] = (
        "Same annotated path plus a disconnected, fabricated two-edge foil path; "
        "all fact endpoints are candidates. No retrieval."
    )
    foil_report["last_relation_baseline_metrics"] = last_relation_baseline(foil_questions)
    counterfactual_questions = counterfactual_foil_questions(foil_questions)
    counterfactual_report, counterfactual_rows = evaluate_oracle_candidates(
        counterfactual_questions, runtime,
    )
    counterfactual_report["protocol"] = (
        "The same annotated and synthetic facts as the foil condition, with the "
        "question seed and gold answer switched to the synthetic path. No retrieval."
    )
    counterfactual_report["last_relation_baseline_metrics"] = last_relation_baseline(
        counterfactual_questions,
    )
    pair_count = len(foil_rows)
    paired_exact = sum(
        set(original["prediction"]["predicted_answer_ids"]) == set(original["accepted_answer_ids"])
        and set(counterfactual["prediction"]["predicted_answer_ids"]) == set(counterfactual["accepted_answer_ids"])
        for original, counterfactual in zip(foil_rows, counterfactual_rows, strict=True)
    )
    unchanged_predictions = sum(
        set(original["prediction"]["predicted_answer_ids"])
        == set(counterfactual["prediction"]["predicted_answer_ids"])
        for original, counterfactual in zip(foil_rows, counterfactual_rows, strict=True)
    )

    distractors = select_relation_distractors(qa_records)
    if not distractors:
        raise ValueError("no relation-matched distractors found")
    eligible = [qa for qa in qa_records if qa["qa_id"] in distractors]
    original_report, original_rows = evaluate_oracle_candidates(eligible, runtime)
    distractor_report, distractor_rows = evaluate_oracle_candidates(
        eligible, runtime, additional_candidates=distractors,
    )
    retrieval_report, retrieval_rows = evaluate_source_retrieval(root, qa_records, documents, runtime)
    report = {
        "schema_version": 1,
        "scope": "development-only diagnostic; sealed holdout not read",
        "checkpoint": runtime.provenance,
        "input_sha256": {
            "development_qa": hashlib.sha256(qa_path.read_bytes()).hexdigest(),
            "development_documents": hashlib.sha256(documents_path.read_bytes()).hexdigest(),
        },
        "experiment_a": {
            "protocol": (
                "Two same-document annotated edges with no direct seed-to-answer edge. "
                "Questions and answers are graph-derived; the final edge still contains "
                "the answer. The synthetic-foil variant adds a disconnected, fabricated "
                "two-edge path with the same relations. Counterfactual questions switch "
                "the seed and answer while preserving all facts; synthetic facts are not "
                "real-world claims."
            ),
            "clean": clean_report,
            "synthetic_foil": foil_report,
            "counterfactual_foil_seed": counterfactual_report,
            "paired_both_exact_count": paired_exact,
            "paired_unchanged_prediction_count": unchanged_predictions,
            "paired_question_count": pair_count,
        },
        "experiment_b": {
            "protocol": (
                "Up to four other annotated objects sharing a query relation, same-document "
                "first; candidates are isolated nodes, not retrieved evidence. Exact gold "
                "labels and existing candidates are excluded. Relation matching is only a "
                "plausibility proxy, not human verification; aliases may remain."
            ),
            "eligible_question_count": len(eligible),
            "excluded_no_matching_distractor_count": len(qa_records) - len(eligible),
            "injected_candidate_count": sum(map(len, distractors.values())),
            "matched_original": original_report,
            "with_distractors": distractor_report,
        },
        "experiment_c": retrieval_report,
    }
    output.mkdir(parents=True, exist_ok=True)
    payloads = {
        "report.json": report,
        "two_hop_questions.json": two_hop,
        "two_hop_clean_predictions.json": clean_rows,
        "two_hop_foil_predictions.json": foil_rows,
        "two_hop_foil_questions.json": foil_questions,
        "counterfactual_questions.json": counterfactual_questions,
        "counterfactual_predictions.json": counterfactual_rows,
        "distractor_candidates.json": distractors,
        "distractor_original_predictions.json": original_rows,
        "distractor_predictions.json": distractor_rows,
        "retrieval_predictions.json": retrieval_rows,
    }
    for name, payload in payloads.items():
        (output / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    print(json.dumps({
        "two_hop_count": len(two_hop),
        "two_hop_f1": clean_report["answer_f1"],
        "two_hop_foil_f1": foil_report["answer_f1"],
        "distractor_count": len(eligible),
        "distractor_f1": distractor_report["answer_f1"],
        "retrieval_metrics": retrieval_report["metrics"],
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
