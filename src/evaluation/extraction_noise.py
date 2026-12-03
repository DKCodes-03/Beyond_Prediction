"""Evaluate fixed QA under deterministic extraction-record perturbations."""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.metrics import compute_answer_metrics, normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_utils import fact_signature
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import build_graph_from_extraction_records
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.pipeline import SELRInference, answer_temporal_queries, load_selr_inference


def _evaluate(graph, gold_graph, questions, runtime):
    rows = answer_temporal_queries(graph, questions, runtime, explain=True)
    oracle = [graph_path_sanity_baseline(graph, qa) for qa in questions]
    model_paths = []
    oracle_paths = []
    for qa, row, control in zip(questions, rows, oracle, strict=True):
        target = normalize_answer_ids(qa["accepted_answer_ids"])[0]
        model_paths.append({
            "qa_id": row["qa_id"], "answer_id": target,
            "supporting_path": row["explanation"].get("supporting_path", []),
        })
        witness = next(
            (path["fact_ids"] for path in control["witness_paths"] if path["answer_id"] == target),
            [],
        )
        oracle_paths.append({
            "qa_id": control["qa_id"], "answer_id": target,
            "supporting_path": [graph.get_fact(fact_id) for fact_id in witness],
        })
    return {
        "selr": {
            "answers": compute_answer_metrics(questions, [row["prediction"] for row in rows]),
            "explanations_on_clean_graph": evaluate_explanations(gold_graph, questions, model_paths),
            "generation_status_counts": dict(Counter(row["explanation"]["status"] for row in rows)),
            "predictions": rows,
        },
        "graph_path_control": {
            "answers": compute_answer_metrics(questions, oracle),
            "explanations_on_clean_graph": evaluate_explanations(gold_graph, questions, oracle_paths),
            "predictions": oracle,
        },
    }


def run_extraction_noise(
    records: list[dict[str, Any]], questions: list[dict[str, Any]], runtime: SELRInference,
    *, levels: tuple[float, ...], seed: int, delay_days: int = 7,
) -> dict[str, Any]:
    """Perturb nested groups of duplicate records and score against fixed clean labels."""
    if not levels or any(not 0 <= level <= 1 for level in levels):
        raise ValueError("noise levels must be between zero and one")
    if type(delay_days) is not int or delay_days < 1:
        raise ValueError("delay_days must be a positive integer")
    clean = build_graph_from_extraction_records(records)
    if not clean.graph.fact_count:
        raise ValueError("extraction noise requires at least one graph fact")
    facts = {fact["fact_id"]: fact for fact in clean.graph.facts}
    ids_by_signature = {fact_signature(fact): fact_id for fact_id, fact in facts.items()}
    record_ids = [
        ids_by_signature[(
            record["subject"]["entity_id"], record["relation"]["relation_id"],
            record["object"]["entity_id"], record["timestamp"]["date"],
        )]
        for record in records
    ]
    order = sorted(facts)
    random.Random(seed).shuffle(order)
    baseline = _evaluate(clean.graph, clean.graph, questions, runtime)
    if baseline["graph_path_control"]["answers"]["exact_match_accuracy"] != 1.0:
        raise ValueError("clean graph traversal must reproduce the fixed gold labels")

    conditions = {}
    for mode in ("drop_fact", "delay_date"):
        conditions[mode] = []
        for level in sorted({0.0, *levels}):
            selected = order[:int(level * len(order))]
            edits = set(selected)
            shifted_dates = {
                fact_id: (date.fromisoformat(facts[fact_id]["timestamp"]) + timedelta(days=delay_days)).isoformat()
                for fact_id in selected
            } if mode == "delay_date" else {}
            changed = []
            for record, fact_id in zip(records, record_ids, strict=True):
                if fact_id not in edits:
                    changed.append(record)
                elif mode == "delay_date":
                    new_date = shifted_dates[fact_id]
                    changed.append({
                        **record, "timestamp": {"text": new_date, "date": new_date, "kind": "explicit"},
                    })
            graph = build_graph_from_extraction_records(changed).graph if selected else clean.graph
            scores = _evaluate(graph, clean.graph, questions, runtime) if selected else baseline
            conditions[mode].append({
                "requested_fraction": level,
                "actual_fraction": len(selected) / len(order),
                "affected_clean_fact_ids": selected,
                "shifted_dates": shifted_dates,
                "affected_extraction_records": sum(fact_id in edits for fact_id in record_ids),
                "graph_fact_count": graph.fact_count,
                **{
                    name: {
                        **result,
                        "answer_exact_match_drop": baseline[name]["answers"]["exact_match_accuracy"]
                        - result["answers"]["exact_match_accuracy"],
                        "valid_path_rate_drop": baseline[name]["explanations_on_clean_graph"]["supporting_path_validity"]
                        - result["explanations_on_clean_graph"]["supporting_path_validity"],
                    }
                    for name, result in scores.items()
                },
            })
    return {
        "schema_version": 1, "report": "task111_extraction_noise",
        "selection_seed": seed, "delay_days": delay_days, "clean_fact_count": len(facts),
        "question_count": len(questions), "model_provenance": runtime.provenance,
        "explanation_target_policy": "First sorted accepted answer, scored on the clean graph.",
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Task 111 extraction noise effects.")
    for flag in ("ingestion-config", "questions", "comparison", "training-facts", "training-questions", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--levels", type=float, nargs="+", default=(0.25, 0.5, 0.75, 1.0))
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--delay-days", type=int, default=7)
    args = parser.parse_args()
    paths = {
        "ingestion_config": args.ingestion_config, "questions": args.questions,
        "comparison": args.comparison, "training_facts": args.training_facts,
        "training_questions": args.training_questions,
    }
    ingestion = run_ingestion_config(args.ingestion_config)
    if ingestion["completed_stage"] != "graph":
        parser.error("noise evaluation requires a completed ingestion graph")
    runtime = load_selr_inference(
        args.comparison, args.training_facts, args.training_questions,
        model_config_path=Path("configs/model_config.yaml"),
        retrieval_config_path=Path("configs/retrieval_config.yaml"),
    )
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    report = run_extraction_noise(
        ingestion["extraction_records"], questions, runtime,
        levels=tuple(args.levels), seed=args.seed, delay_days=args.delay_days,
    )
    paths.update({f"source:{source['path']}": Path(source["path"]) for source in ingestion["sources"]})
    protected = {*paths.values(), Path(runtime.provenance["checkpoint_path"]), Path(runtime.provenance["vocabulary_path"])}
    if args.output.resolve() in {path.resolve() for path in protected}:
        parser.error("output must differ from input paths")
    report["input_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
    }
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
