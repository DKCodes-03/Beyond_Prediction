"""Build and verify serializable source-to-answer provenance."""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id, fact_signature, normalize_date
from src.ingestion.extracted_graph import build_graph_from_extraction_records
from src.ingestion.ingestion_pipeline import run_ingestion_config
from src.ingestion.source_adapters import resolve_source_type
from src.retrieval.subgraph_retriever import retrieve_subgraph


def _signature(record: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        canonical_id(record["subject"]["entity_id"], "subject_id"),
        canonical_id(record["relation"]["relation_id"], "relation_id"),
        canonical_id(record["object"]["entity_id"], "object_id"),
        normalize_date(record["timestamp"]["date"]),
    )


def build_answer_provenance(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build answer witnesses and join each graph fact to source evidence."""
    ingestion = report["ingestion"]
    if ingestion["completed_stage"] != "graph":
        raise ValueError("provenance requires a completed graph stage")
    records = ingestion["extraction_records"]
    rebuilt = build_graph_from_extraction_records(records)
    graph = rebuilt.graph
    if (
        list(ingestion["facts"]) != list(graph.facts)
        or ingestion["fact_count"] != graph.fact_count
        or ingestion["evidence_by_fact_id"] != rebuilt.evidence_by_fact_id
    ):
        raise ValueError("graph facts or extraction evidence disagree with the extraction records")
    facts_by_id = {fact["fact_id"]: fact for fact in graph.facts}
    facts_by_signature = {fact_signature(fact): fact["fact_id"] for fact in graph.facts}
    configured_sources = defaultdict(list)
    for source in ingestion["sources"]:
        configured_sources[source["path"]].append(source)

    documents = {}
    extraction_links = []
    fact_links = defaultdict(list)
    for index, record in enumerate(records):
        raw = record["provenance"]
        source_path, locator = raw["source_id"], raw["locator"]
        if not all(isinstance(value, str) and value.strip() for value in (source_path, locator)):
            raise ValueError(f"extraction {index} lacks a source path or locator")
        kind = raw["source_type"]
        original = raw.get("original_source_id")
        if kind in ("news", "extracted_text") and (
            not isinstance(original, str) or not original.strip()
        ):
            raise ValueError(f"extraction {index} lacks an original source ID")
        if kind == "news":
            normalize_date(raw.get("publication_date"), "publication_date")
        if not any(
            resolve_source_type(Path(source_path), source.get("source_type")) == kind
            and (kind == "news" or source.get("original_source_id") == original)
            for source in configured_sources[source_path]
        ):
            raise ValueError(f"extraction {index} does not link to a configured input")
        document = {
            "input_path": source_path,
            "source_type": kind,
            **{key: raw[key] for key in ("original_source_id", "publication_date") if key in raw},
        }
        digest = hashlib.sha256(json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        document_id = f"source:{digest}"
        documents[document_id] = document
        fact_id = facts_by_signature[_signature(record)]
        extraction_links.append({
            "extraction_index": index, "source_document_id": document_id, "locator": locator,
        })
        fact_links[fact_id].append(index)

    graph_id = hashlib.sha256(
        json.dumps(graph.facts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    query_links = {}
    for row in report["queries"]:
        qa_id, query = row["qa_id"], row["query"]
        if qa_id in query_links or canonical_id(query["qa_id"], "qa_id") != qa_id:
            raise ValueError(f"mismatched or duplicate query ID {qa_id!r}")
        retrieved = retrieve_subgraph(
            graph, query, graph_id=graph_id,
            settings=row["retrieval"]["settings"], retrieval_mode="constrained",
        )
        fact_ids = [fact["fact_id"] for fact in retrieved["facts"]]
        expected_retrieval = {
            "graph_id": graph_id,
            "status": retrieved["retrieval_status"],
            "settings": retrieved["retrieval_settings"],
            "candidate_answer_ids": retrieved["candidate_answer_ids"],
            "retrieved_fact_ids": fact_ids,
            "missing_entity_ids": retrieved["missing_entity_ids"],
            "limits_applied": retrieved["limits_applied"],
        }
        if row["retrieval"] != expected_retrieval:
            raise ValueError(f"stored retrieval disagrees with graph or query for {qa_id!r}")

        prediction = row["prediction"]
        answers = prediction["predicted_answer_ids"]
        candidates = retrieved["candidate_answer_ids"]
        if (
            prediction["qa_id"] != qa_id
            or len(set(answers)) != len(answers)
            or not set(answers) <= set(candidates)
            or (prediction["status"] == "ok") != bool(answers)
        ):
            raise ValueError(f"invalid answer-to-candidate links for {qa_id!r}")
        restricted_graph = build_temporal_graph(facts_by_id[fact_id] for fact_id in fact_ids)
        result = graph_path_sanity_baseline(restricted_graph, query)
        witnesses = {path["answer_id"]: path["fact_ids"] for path in result["witness_paths"]}
        if not set(answers) <= set(witnesses):
            raise ValueError(f"missing retrieved witness for a predicted answer to {qa_id!r}")

        signatures = {fact_signature(facts_by_id[fact_id]): fact_id for fact_id in fact_ids}
        claims = []
        for index, claim in enumerate(row["explanation"].get("supporting_path", [])):
            matched = signatures.get(fact_signature(claim))
            if "fact_id" in claim and claim["fact_id"] != matched:
                matched = None
            claims.append({"claim_index": index, "matched_fact_id": matched})
        query_links[qa_id] = {
            "answer_witnesses": [
                {"answer_id": answer_id, "supporting_fact_ids": witnesses[answer_id]}
                for answer_id in answers
            ],
            "explanation_claim_links": claims,
        }

    return {
        "schema_version": 1,
        "answer_evidence_policy": "One deterministic path per answer within its retrieved subgraph.",
        "source_documents": documents,
        "extraction_links": extraction_links,
        "fact_extraction_indices": dict(fact_links),
        "query_links": query_links,
    }


def validate_answer_provenance(
    report: Mapping[str, Any], *, ingestion_config: str | Path | None = None
) -> dict[str, int]:
    """Recompute links from a saved run, optionally replaying its original inputs."""
    expected = build_answer_provenance(report)
    if report.get("provenance") != expected:
        raise ValueError("stored provenance does not match verified source-to-answer links")
    if ingestion_config is not None:
        current = run_ingestion_config(ingestion_config)
        stored = report["ingestion"]
        for field in ("config_sha256", "sources", "extraction_records", "failures"):
            if current[field] != stored[field]:
                raise ValueError(f"source replay disagrees with stored ingestion field {field!r}")
    return {
        "queries": len(expected["query_links"]),
        "answer_witnesses": sum(
            len(item["answer_witnesses"]) for item in expected["query_links"].values()
        ),
        "graph_facts": len(expected["fact_extraction_indices"]),
        "extraction_records": len(expected["extraction_links"]),
        "source_documents": len(expected["source_documents"]),
    }


def build_provenance_drilldown(
    report: Mapping[str, Any], *, qa_id: str | None = None
) -> dict[str, Any]:
    """Resolve answer witnesses into facts, extraction records, and source documents."""
    validate_answer_provenance(report)
    provenance = report["provenance"]
    query_links = provenance["query_links"]
    selected_ids = [qa_id] if qa_id is not None else list(query_links)
    for selected_id in selected_ids:
        if selected_id not in query_links:
            raise ValueError(f"unknown provenance query ID {selected_id!r}")

    facts_by_id = {fact["fact_id"]: fact for fact in report["ingestion"]["facts"]}
    records = report["ingestion"]["extraction_records"]
    source_documents = provenance["source_documents"]
    extraction_links = provenance["extraction_links"]
    queries = []
    for selected_id in selected_ids:
        query_row = next(
            (row for row in report["queries"] if row["qa_id"] == selected_id),
            None,
        )
        if query_row is None:
            raise ValueError(f"provenance query ID {selected_id!r} is missing")
        answers = []
        for witness in query_links[selected_id]["answer_witnesses"]:
            chains = []
            for fact_id in witness["supporting_fact_ids"]:
                fact = facts_by_id[fact_id]
                extraction_indices = provenance["fact_extraction_indices"].get(fact_id, [])
                extraction_chains = []
                for extraction_index in extraction_indices:
                    if extraction_index < 0 or extraction_index >= len(records):
                        raise ValueError(
                            f"extraction index {extraction_index} is outside its source chain"
                        )
                    record = records[extraction_index]
                    link = extraction_links[extraction_index]
                    document_id = link["source_document_id"]
                    if document_id not in source_documents:
                        raise ValueError(
                            f"source document {document_id!r} is missing from provenance"
                        )
                    extraction_chains.append({
                        "extraction_index": extraction_index,
                        "extraction_record": record,
                        "locator": link["locator"],
                        "source_document_id": document_id,
                        "source_document": source_documents[document_id],
                        "confidence": record.get("confidence"),
                        "provenance_chain": [
                            "answer",
                            "supporting_fact",
                            "extraction_record",
                            "source_document",
                        ],
                    })
                chains.append({
                    "fact_id": fact_id,
                    "graph_fact": fact,
                    "extraction_chains": extraction_chains,
                })
            answers.append({
                "answer_id": witness["answer_id"],
                "supporting_path": chains,
            })
        queries.append({
            "qa_id": selected_id,
            "question": query_row["query"],
            "predicted_answer_ids": query_row["prediction"]["predicted_answer_ids"],
            "answers": answers,
            "explanation_claim_links":
                query_links[selected_id]["explanation_claim_links"],
        })
    return {
        "schema_version": 1,
        "answer_evidence_policy": provenance["answer_evidence_policy"],
        "queries": queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Task 110 source-to-answer provenance.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ingestion-config", type=Path, help="Replay the local source files")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(validate_answer_provenance(report, ingestion_config=args.ingestion_config), sort_keys=True))


if __name__ == "__main__":
    main()
