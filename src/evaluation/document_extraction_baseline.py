"""Measure development QA-support coverage, not exhaustive event extraction quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.evaluation.task137_runner import (
    _entity_catalog,
    _evaluate_extracted_development_graphs,
    _resolve_labels,
)
from src.graph.graph_utils import canonical_id, normalize_date
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import ExtractedGraph


def validate_partitions(training: list[dict[str, Any]], development: list[dict[str, Any]]) -> None:
    """Reject exact document identity, URL or content overlap across partitions."""
    for records, partition in ((training, "training"), (development, "development")):
        if not records or any(record.get("partition") != partition for record in records):
            raise ValueError(f"expected nonempty {partition} documents")
        for field in ("document_id", "source_uri", "sha256_raw_text"):
            values = [record.get(field) for record in records]
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{partition} documents require {field}")
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate {field} in {partition}")
    for field in ("document_id", "source_uri", "sha256_raw_text"):
        if {record[field] for record in training} & {record[field] for record in development}:
            raise ValueError(f"training/development overlap in {field}")


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["reference_facts"] for row in rows)
    matched = sum(row["matched_dated_facts"] for row in rows)
    undated = sum(row["matched_undated_relations"] for row in rows)
    return {
        "document_count": len(rows),
        "reference_facts": total,
        "matched_dated_facts": matched,
        "reference_fact_recall": matched / total if total else None,
        "matched_undated_relations": undated,
        "undated_relation_recall": undated / total if total else None,
    }


def score_reference_coverage(
    documents: list[dict[str, Any]],
    qa_records: list[dict[str, Any]],
    extracted: dict[str, ExtractedGraph],
) -> dict[str, Any]:
    """Score unique QA-support facts per document using existing entity matching."""
    by_document: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
    docs = {doc["document_id"]: doc for doc in documents}
    if len(docs) != len(documents) or set(extracted) != set(docs):
        raise ValueError("documents and extracted graphs must have unique, matching IDs")
    if not qa_records:
        raise ValueError("development QA must not be empty")
    seen_qa: set[str] = set()
    for qa in qa_records:
        doc_id, qa_id = qa["document_id"], qa["qa_id"]
        if qa.get("collection") != "development" or doc_id not in docs or qa_id in seen_qa:
            raise ValueError(f"invalid or duplicate development QA: {qa_id}")
        seen_qa.add(qa_id)
        references = qa["reference_graph_facts"]
        if not references:
            raise ValueError(f"{qa_id} has no reference facts")
        catalog = _entity_catalog(extracted[doc_id])
        for fact in references:
            subject = _resolve_labels(
                [fact["subject"]], role="subject", document_id=doc_id,
                qa_id=qa_id, catalog=catalog,
            )[0]["entity_id"]
            obj = _resolve_labels(
                [fact["object"]], role="object", document_id=doc_id,
                qa_id=qa_id, catalog=catalog,
            )[0]["entity_id"]
            relation = fact.get("predicate", fact.get("relation"))
            by_document[doc_id].add((
                subject, canonical_id(relation, "relation_id"), obj,
                normalize_date(fact["timestamp"], "timestamp"),
            ))

    rows = []
    for doc_id, doc in sorted(docs.items()):
        graph = extracted[doc_id]
        predicted = {
            (fact["subject_id"], fact["relation_id"], fact["object_id"], fact["timestamp"])
            for fact in graph.graph.facts
        }
        triples = {fact[:3] for fact in predicted}
        references = by_document[doc_id]
        time_kinds = Counter(
            evidence["timestamp"]["kind"]
            for records in graph.evidence_by_fact_id.values()
            for evidence in records
        )
        matched_dated = len(references & predicted)
        matched_undated = sum(fact[:3] in triples for fact in references)
        rows.append({
            "document_id": doc_id,
            "collection_id": doc["collection_id"],
            "source_type": "extracted_text",
            "source_host": urlsplit(doc["source_uri"]).hostname,
            "reference_facts": len(references),
            "matched_dated_facts": matched_dated,
            "reference_fact_recall": matched_dated / len(references) if references else None,
            "matched_undated_relations": matched_undated,
            "undated_relation_recall": matched_undated / len(references) if references else None,
            "reference_endpoints_present": sum(
                subject in graph.graph.entity_ids and obj in graph.graph.entity_ids
                for subject, _, obj, _ in references
            ),
            "extracted_graph_facts": len(predicted),
            "extraction_timestamp_kinds": dict(sorted(time_kinds.items())),
        })

    def groups(key: str) -> dict[str, Any]:
        values = sorted({row[key] or "unknown" for row in rows})
        return {
            value: _summary([row for row in rows if (row[key] or "unknown") == value])
            for value in values
        }

    return {
        "overall": _summary(rows),
        "by_document": rows,
        "by_collection": groups("collection_id"),
        "by_source_type": groups("source_type"),
        "by_source_host": groups("source_host"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        "training_documents": root / "data" / "raw" / "data_collection" / "training" / "training_collection.json",
        "development_documents": root / "data" / "raw" / "data_collection" / "development" / "development_collection.json",
        "development_qa": root / "data" / "raw" / "data_collection" / "development" / "development_qa.json",
        "benchmark_spec": root / "outputs" / "task137" / "compatibility_benchmark_spec.json",
    }
    code_paths = {
        str(Path(directory, name)): root / "src" / directory / name
        for directory, name in (
            ("evaluation", "document_extraction_baseline.py"),
            ("evaluation", "task137_runner.py"),
            ("ingestion", "source_adapters.py"),
            ("ingestion", "relation_extraction.py"),
            ("ingestion", "temporal_extraction.py"),
            ("ingestion", "extracted_graph.py"),
            ("ingestion", "entity_resolution.py"),
        )
    }
    data = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    training = data["training_documents"]
    documents = data["development_documents"]
    questions = data["development_qa"]
    validate_partitions(training, documents)
    normalized, predictions, extraction, _, _, graphs = _evaluate_extracted_development_graphs(
        questions, documents, data["benchmark_spec"]["thresholds"],
    )
    coverage = score_reference_coverage(documents, questions, graphs)
    report = {
        "schema_version": 1,
        "scope": "Development QA-support diagnostic; sealed holdout not read.",
        "limitations": [
            "QA reference facts are selected supporting facts, not exhaustive event annotations. "
            "Recall is limited to these references; precision, F1 and event-tuple recall are not measurable.",
            "Matching requires exact normalized endpoint IDs, relation direction and date; aliases may cause misses.",
            "The reference timestamps may be assertion or publication dates, not verified event dates.",
            "Undated relation coverage ignores timestamps and is not event-date attachment accuracy.",
            "Timestamp kinds count extraction evidence records, including inverse relations, not unique events.",
            "The deterministic graph-path diagnostic is not an end-to-end learned-model evaluation.",
            "Exact source URL and text-hash overlap checks do not exclude near-duplicate leakage.",
        ],
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "code_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in code_paths.items()
        },
        "python_version": platform.python_version(),
        "coverage": coverage,
        "deterministic_graph_path": {
            "question_count": len(predictions),
            "questions_with_any_reference_witness": sum(
                prediction["supporting_path_recall"] == 1 for prediction in predictions
            ),
            "questions_with_missing_seed": sum(row["unseen_entities"] for row in normalized),
            "questions_with_missing_relation": sum(row["unseen_relations"] for row in normalized),
        },
        "extraction_failures_by_stage": extraction["failures_by_stage"],
        "extraction_failures_by_reason": extraction["failures_by_reason"],
    }
    output = args.output or root / "outputs" / "experiments" / "post_extraction_baseline" / "report.json"
    _atomic_write(output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "coverage": coverage["overall"]}, indent=2))


if __name__ == "__main__":
    main()
