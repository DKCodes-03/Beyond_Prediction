"""Compare identical temporal QA queries on gold and extracted graphs."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_builder import build_temporal_graph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources
from src.ingestion.preprocess import preprocess_facts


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
    report = {
        "schema_version": 1,
        "report": "task98_extracted_graph_qa",
        "method": "deterministic graph traversal with the same queries and cutoffs",
        "input_sha256": {
            file.as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(inputs)
        },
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
    }
    destination = Path(output_dir)
    for name, payload in (
        (artifacts["paired_predictions"], pairs),
        (artifacts["graph_evidence"], {
            "gold_facts": gold_graph.facts,
            "extracted_facts": extracted.graph.facts,
            "evidence_by_fact_id": extracted.evidence_by_fact_id,
            "extraction_failures": extracted.failures,
        }),
        ("report.json", report),
    ):
        _atomic_write(destination / name, json.dumps(payload, indent=2, sort_keys=True) + "\n")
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
