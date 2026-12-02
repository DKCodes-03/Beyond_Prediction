"""Evaluate one-at-a-time ablations of the source-to-answer pipeline."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import build_graph_from_extraction_records
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.pipeline import SELRInference, answer_temporal_queries, load_selr_inference


def run_pipeline_ablations(
    records: list[dict[str, Any]], questions: list[dict[str, Any]], runtime: SELRInference,
) -> dict[str, Any]:
    """Keep labels and parameters fixed while intervening at one stage at a time."""
    clean = build_graph_from_extraction_records(records)
    if not clean.graph.fact_count:
        raise ValueError("ablations require at least one clean graph fact")
    oracle = [graph_path_sanity_baseline(clean.graph, qa) for qa in questions]
    if compute_answer_metrics(questions, oracle)["exact_match_accuracy"] != 1.0:
        raise ValueError("clean graph traversal must reproduce the fixed gold labels")
    if runtime.retrieval_settings.get("max_edges", 256) <= 1:
        raise ValueError("retrieval ablation requires a clean edge budget above one")
    if runtime.model.explanation_decoder is None or runtime.explanation_vocabulary is None:
        raise ValueError("ablation baseline requires an enabled explanation decoder")

    removed = min(clean.graph.facts, key=lambda fact: (fact["timestamp"], fact["fact_id"]))
    retained = [
        record for fact_id, evidence in clean.evidence_by_fact_id.items()
        if fact_id != removed["fact_id"] for record in evidence
    ]
    dropped = build_graph_from_extraction_records(retained).graph
    limited = replace(runtime, retrieval_settings={**runtime.retrieval_settings, "max_edges": 1})
    conditions = (
        ("baseline", clean.graph, runtime, True, True, {}),
        ("extraction", dropped, runtime, True, True, {
            "removed_fact_id": removed["fact_id"],
            "removed_extraction_records": len(clean.evidence_by_fact_id[removed["fact_id"]]),
        }),
        ("retrieval", clean.graph, limited, True, True, {"max_edges": 1}),
        ("selr", clean.graph, runtime, True, False, {"recurrent_reasoner": "bypassed"}),
        ("explanation", clean.graph, runtime, False, True, {"generation": "disabled"}),
    )

    results = {}
    for name, graph, inference, explain, reason, intervention in conditions:
        rows = answer_temporal_queries(graph, questions, inference, explain=explain, use_reasoner=reason)
        answers = compute_answer_metrics(questions, [row["prediction"] for row in rows])
        explanation_metrics = evaluate_explanations(clean.graph, questions, [
            {
                "qa_id": row["qa_id"],
                "answer_id": normalize_answer_ids(qa["accepted_answer_ids"])[0],
                "supporting_path": row["explanation"].get("supporting_path", []),
            }
            for qa, row in zip(questions, rows, strict=True)
        ])
        baseline = results.get("baseline")
        reference_rows = baseline["predictions"] if baseline else rows
        probability_changes = []
        for before, after in zip(reference_rows, rows, strict=True):
            original_scores = {
                score["answer_id"]: score["score"] for score in before["prediction"]["answer_scores"]
            }
            probability_changes.extend(
                abs(score["score"] - original_scores[score["answer_id"]])
                for score in after["prediction"]["answer_scores"]
                if score["answer_id"] in original_scores
            )
        results[name] = {
            "intervention": intervention,
            "graph_fact_count": graph.fact_count,
            "answers": answers,
            "explanations_on_clean_graph": explanation_metrics,
            "generation_status_counts": dict(Counter(row["explanation"]["status"] for row in rows)),
            "changed_answer_sets": sum(
                set(before["prediction"]["predicted_answer_ids"]) != set(after["prediction"]["predicted_answer_ids"])
                for before, after in zip(reference_rows, rows, strict=True)
            ),
            "changed_explanation_texts": sum(
                before["explanation"].get("text") != after["explanation"].get("text")
                for before, after in zip(reference_rows, rows, strict=True)
            ),
            "max_shared_candidate_probability_change": max(probability_changes, default=None),
            "answer_exact_match_delta": answers["exact_match_accuracy"] - (
                baseline["answers"]["exact_match_accuracy"] if baseline else answers["exact_match_accuracy"]
            ),
            "predictions": rows,
        }
    return {
        "schema_version": 1, "report": "task113_pipeline_ablations",
        "model_provenance": runtime.provenance, "question_count": len(questions),
        "protocol": {
            "extraction": "Remove all extraction records for the earliest clean fact.",
            "retrieval": "Set the retrieved edge budget to one.",
            "selr": "Pass bottleneck states directly to both heads, bypassing the recurrent reasoner without retraining.",
            "explanation": "Skip explanation generation and retain normal answer inference.",
            "explanation_scoring": "First sorted gold answer, scored on the clean graph.",
        },
        "conditions": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 113 single-stage ablations.")
    for flag in ("ingestion-config", "questions", "comparison", "training-facts", "training-questions", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    inputs = {
        "ingestion_config": args.ingestion_config, "questions": args.questions,
        "comparison": args.comparison, "training_facts": args.training_facts,
        "training_questions": args.training_questions,
    }
    ingestion = run_ingestion_config(args.ingestion_config)
    if ingestion["completed_stage"] != "graph":
        parser.error("ablations require a completed ingestion graph")
    runtime = load_selr_inference(
        args.comparison, args.training_facts, args.training_questions,
        model_config_path=Path("configs/model_config.yaml"),
        retrieval_config_path=Path("configs/retrieval_config.yaml"),
    )
    inputs.update({f"source:{source['path']}": Path(source["path"]) for source in ingestion["sources"]})
    protected = {*inputs.values(), Path(runtime.provenance["checkpoint_path"]), Path(runtime.provenance["vocabulary_path"])}
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("output must differ from input paths")
    report = run_pipeline_ablations(
        ingestion["extraction_records"], json.loads(args.questions.read_text(encoding="utf-8")), runtime,
    )
    report["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in inputs.items()
    }
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
