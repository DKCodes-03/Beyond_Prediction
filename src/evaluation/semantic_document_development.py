"""Run the experimental semantic graph extractor on development documents only."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import spacy

from src.ingestion.artifact_store import _atomic_write
from src.ingestion.semantic_document_graph import construct_semantic_document_graph


_RELATIONS = (
    "confirmed_person", "confirmed_role", "confirmed_on", "released_product",
    "released_by", "released_as", "reference_date", "briefing_topic",
    "named_officials", "scheduled_for", "watch_online",
)


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def summarize(
    graphs: list[dict[str, Any]], qa: list[dict[str, Any]],
) -> dict[str, Any]:
    """Report exact value overlaps, not correctness or semantic fact recall."""
    values = {
        (graph["document_id"], fact["relation"], _normalized(fact["object"]["value"]))
        for graph in graphs for fact in graph["semantic_facts"]
    }
    counts = {
        relation: {"reference_occurrences": 0, "same_document_value_overlaps": 0}
        for relation in _RELATIONS
    }
    for question in qa:
        for reference in question["reference_graph_facts"]:
            relation = reference.get("predicate", reference.get("relation"))
            if relation not in counts:
                continue
            counts[relation]["reference_occurrences"] += 1
            key = (question["document_id"], relation, _normalized(reference["object"]))
            counts[relation]["same_document_value_overlaps"] += key in values
    return {
        "document_count": len(graphs),
        "documents_with_assertions": sum(bool(g["event_assertions"]) for g in graphs),
        "assertions_by_event_type": dict(Counter(
            assertion["event_type"] for graph in graphs for assertion in graph["event_assertions"]
        )),
        "semantic_facts_by_relation": dict(Counter(
            fact["relation"] for graph in graphs for fact in graph["semantic_facts"]
        )),
        "reference_value_overlap_by_relation": counts,
        "limitations": [
            "Value overlap ignores subject, event identity, timestamp, and entailment; it is not fact accuracy or recall.",
            "Development reference facts are not exhaustive semantic-fact annotations; precision and negative-candidate discrimination are not measured.",
            "This prototype is not integrated into the hybrid runtime or Task 137 gate.",
            "No holdout was accessed. The previously exposed holdout is not suitable for confirmation.",
        ],
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    development = root / "data" / "raw" / "data_collection" / "development"
    document_path = development / "development_collection.json"
    qa_path = development / "development_qa.json"
    document_bytes = document_path.read_bytes()
    documents = json.loads(document_bytes)
    if not documents or any(d.get("partition") != "development" for d in documents):
        raise ValueError("expected only development documents")
    for document in documents:
        actual = hashlib.sha256(document["raw_text"].encode("utf-8")).hexdigest()
        if actual != document["sha256_raw_text"]:
            raise ValueError(f"source hash mismatch: {document['document_id']}")
    nlp = spacy.load("en_core_web_sm")
    graphs = [
        construct_semantic_document_graph(d["document_id"], d["raw_text"], nlp)
        for d in documents
    ]
    # QA is read only after graph construction and is never passed to the extractor.
    qa_bytes = qa_path.read_bytes()
    qa = json.loads(qa_bytes)
    document_ids = {d["document_id"] for d in documents}
    if any(q.get("collection") != "development" or q["document_id"] not in document_ids for q in qa):
        raise ValueError("expected only QA for the development documents")
    report = summarize(graphs, qa)
    report.update({
        "schema_version": 1,
        "input_sha256": {
            "development_collection": hashlib.sha256(document_bytes).hexdigest(),
            "development_qa": hashlib.sha256(qa_bytes).hexdigest(),
            "extractor": hashlib.sha256(
                (root / "src" / "ingestion" / "semantic_document_graph.py").read_bytes()
            ).hexdigest(),
        },
        "spacy_version": spacy.__version__,
        "model": nlp.meta["name"],
        "model_version": nlp.meta["version"],
        "task137_status": "blocked",
    })
    output = root / "outputs" / "experiments" / "semantic_document_development"
    _atomic_write(output / "graphs.json", json.dumps(graphs, indent=2, ensure_ascii=False) + "\n")
    _atomic_write(output / "report.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
