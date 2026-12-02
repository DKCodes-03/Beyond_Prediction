"""Build and validate versioned temporal explanation references."""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.metrics import normalize_answer_ids
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.explanation_targets import _render_path
from src.ingestion.preprocess import preprocess_facts


_BENCHMARK = "task99_temporal_explanation_references"
_SCHEMA_VERSION = 1


def _content_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _index_questions(qa_records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    indexed = {}
    for qa in qa_records:
        qa_id = canonical_id(qa.get("qa_id"), "qa_id")
        if qa_id in indexed:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        indexed[qa_id] = qa
    if not indexed:
        raise ValueError("the explanation benchmark requires at least one QA record")
    return indexed


def build_explanation_benchmark(
    graph: TemporalGraph, qa_records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Generate one deterministic evidence path for each labeled QA/answer pair."""
    indexed = _index_questions(qa_records)
    facts = graph.facts
    facts_by_id = {fact["fact_id"]: fact for fact in facts}
    records = []
    for qa_id, qa in sorted(indexed.items()):
        expected = normalize_answer_ids(qa.get("accepted_answer_ids"))
        oracle = graph_path_sanity_baseline(graph, qa)
        if tuple(oracle["predicted_answer_ids"]) != expected:
            raise ValueError(f"QA {qa_id!r} labels differ from graph-reachable answers")
        for witness in oracle["witness_paths"]:
            supporting_path = [dict(facts_by_id[fact_id]) for fact_id in witness["fact_ids"]]
            records.append({
                "qa_id": qa_id,
                "answer_id": witness["answer_id"],
                "target_text": _render_path(supporting_path),
                "supporting_path": supporting_path,
            })
    return {
        "schema_version": _SCHEMA_VERSION,
        "benchmark": _BENCHMARK,
        "graph_facts_sha256": _content_hash(facts),
        "qa_records_sha256": _content_hash(qa_records),
        "references": records,
    }


def validate_explanation_benchmark(
    graph: TemporalGraph,
    qa_records: Sequence[Mapping[str, Any]],
    benchmark: Mapping[str, Any],
) -> dict[str, int]:
    """Verify input identity, coverage, and each fact-backed temporal path."""
    if (
        type(benchmark.get("schema_version")) is not int
        or benchmark["schema_version"] != _SCHEMA_VERSION
        or benchmark.get("benchmark") != _BENCHMARK
    ):
        raise ValueError("unsupported explanation benchmark version or type")
    if benchmark.get("graph_facts_sha256") != _content_hash(graph.facts):
        raise ValueError("benchmark graph facts checksum mismatch")
    if benchmark.get("qa_records_sha256") != _content_hash(qa_records):
        raise ValueError("benchmark QA records checksum mismatch")

    indexed = _index_questions(qa_records)
    expected = {
        (qa_id, answer_id)
        for qa_id, qa in indexed.items()
        for answer_id in normalize_answer_ids(qa.get("accepted_answer_ids"))
    }
    records = benchmark.get("references")
    if not isinstance(records, list):
        raise ValueError("benchmark references must be a list")

    seen = set()
    queries = []
    explanations = []
    ordered_keys = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"reference {index} must be an object")
        pair = (record.get("qa_id"), record.get("answer_id"))
        if not all(isinstance(value, str) for value in pair) or pair not in expected:
            raise ValueError(f"unexpected benchmark reference {pair!r}")
        if pair in seen:
            raise ValueError(f"duplicate benchmark reference {pair!r}")
        seen.add(pair)
        ordered_keys.append(pair)
        path = record.get("supporting_path")
        if not isinstance(path, list) or not path:
            raise ValueError(f"reference {pair!r} requires a nonempty supporting path")
        for fact in path:
            if (
                not isinstance(fact, Mapping)
                or not isinstance(fact.get("fact_id"), str)
                or not fact["fact_id"].strip()
                or graph.get_fact(fact["fact_id"]) != fact
            ):
                raise ValueError(f"reference {pair!r} has an invalid fact or source link")
        if record.get("target_text") != _render_path(path):
            raise ValueError(f"reference {pair!r} text disagrees with its path")

        # The evaluator accepts one explanation per QA ID. Give each QA/answer
        # pair a temporary ID while preserving the underlying query constraints.
        row_id = str(index)
        queries.append({**indexed[pair[0]], "qa_id": row_id})
        explanations.append({**record, "qa_id": row_id})
    if seen != expected:
        raise ValueError(f"missing benchmark references: {sorted(expected - seen)!r}")

    metrics = evaluate_explanations(graph, queries, explanations)
    for pair, result in zip(ordered_keys, metrics["per_explanation"], strict=True):
        if not result["supporting_path_valid"]:
            raise ValueError(f"reference {pair!r} has invalid path: {result['path_failure_reasons']}")
    return {
        "qa_count": len(indexed),
        "reference_count": len(records),
        "verified_edge_count": metrics["supported_edge_count"],
    }


def load_explanation_graph(path: str | Path) -> TemporalGraph:
    """Load canonical graph facts or preprocess a structured fact array."""
    facts = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(facts, list) or not facts or any(
        not isinstance(fact, dict) for fact in facts
    ):
        raise ValueError("facts must be a non-empty JSON array of objects")
    if all("fact_id" not in fact for fact in facts):
        facts = preprocess_facts(facts)
    return build_temporal_graph(facts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or validate Task 99 explanation references.")
    parser.add_argument("action", choices=("build", "validate"))
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    graph = load_explanation_graph(args.facts)
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.action == "build":
        benchmark = build_explanation_benchmark(graph, questions)
    else:
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    summary = validate_explanation_benchmark(graph, questions, benchmark)
    if args.action == "build":
        _atomic_write(args.benchmark, json.dumps(benchmark, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
