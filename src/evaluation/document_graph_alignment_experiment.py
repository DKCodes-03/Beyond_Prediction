"""Audit development graph alignment and relation-free retrieval (E6-B/C/D)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.document_dependency_ablations import MODEL, load_parser
from src.evaluation.document_gold_v2_experiments import validate_v2
from src.evaluation.document_integrated_trigger_experiment import build_dependency_graphs
from src.evaluation.task137_runner import (
    _entity_catalog,
    _evaluate_extracted_development_graphs,
    _resolve_labels,
)
from src.graph.graph_utils import canonical_id, normalize_date
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.entity_resolution import resolve_entity_mentions
from src.ingestion.extracted_graph import ExtractedGraph
from src.retrieval.subgraph_retriever import retrieve_subgraph
from src.retrieval.temporal_filter import filter_facts_by_temporal_constraint


def compare_fact(reference: dict[str, Any], fact: dict[str, str]) -> dict[str, Any]:
    subject_match = reference["subject_id"] == fact["subject_id"]
    object_match = reference["object_id"] == fact["object_id"]
    reversed_endpoints = (
        reference["subject_id"] == fact["object_id"]
        and reference["object_id"] == fact["subject_id"]
    )
    direction = (
        "same" if subject_match and object_match
        else "reversed" if reversed_endpoints
        else "partial" if subject_match or object_match
        or reference["subject_id"] == fact["object_id"]
        or reference["object_id"] == fact["subject_id"]
        else "unmatched"
    )
    relation_match = reference["relation_id"] == fact["relation_id"]
    timestamp_match = reference["timestamp"] == fact["timestamp"]
    return {
        "fact_id": fact["fact_id"],
        "subject_id_match": subject_match,
        "object_id_match": object_match,
        "relation_id_match": relation_match,
        "timestamp_match": timestamp_match,
        "direction": direction,
        "exact_match": direction == "same" and relation_match and timestamp_match,
    }


def unconstrained_bfs(
    graph: TemporalGraph, query: dict[str, Any], settings: dict[str, Any],
) -> dict[str, Any]:
    """Keep the production BFS budgets and time filter, but ignore relation IDs."""
    seeds = tuple(sorted(seed for seed in query["seed_entity_ids"] if seed in graph.entity_ids))
    missing = sorted(set(query["seed_entity_ids"]) - set(seeds))
    if len(seeds) > settings["max_nodes"]:
        raise ValueError("max_nodes must be at least the number of present seeds")
    visited = set(seeds)
    frontier = seeds
    selected: dict[str, dict[str, str]] = {}
    candidates_by_hop = []
    limits_applied = False
    for _ in range(settings["max_hops"]):
        next_frontier: set[str] = set()
        for entity in frontier:
            for fact in filter_facts_by_temporal_constraint(
                graph.outgoing_facts(entity), query["temporal_constraint"]
            ):
                target = fact["object_id"]
                if target not in visited and len(visited) >= settings["max_nodes"]:
                    limits_applied = True
                    continue
                if fact["fact_id"] not in selected and len(selected) >= settings["max_edges"]:
                    limits_applied = True
                    continue
                selected[fact["fact_id"]] = dict(fact)
                visited.add(target)
                next_frontier.add(target)
        frontier = tuple(sorted(next_frontier))
        candidates_by_hop.append(list(frontier))
    depth = len(query["relation_sequence"])
    return {
        "candidate_ids_at_query_depth": candidates_by_hop[depth - 1],
        "candidate_ids_any_hop": sorted({item for hop in candidates_by_hop for item in hop}),
        "candidates_by_hop": candidates_by_hop,
        "retrieved_fact_ids": sorted(selected),
        "missing_entity_ids": missing,
        "limits_applied": limits_applied,
    }


def _reference_facts(qa: dict[str, Any], extracted: ExtractedGraph) -> list[dict[str, Any]]:
    mentions = [
        {
            "text": reference[role].strip(),
            "role": role,
            "provenance": {
                "source_id": qa["document_id"],
                "source_type": "extracted_text",
                "locator": f"reference-label:{qa['qa_id']}",
            },
        }
        for reference in qa["reference_graph_facts"]
        for role in ("subject", "object")
    ]
    links = resolve_entity_mentions(mentions, catalog=_entity_catalog(extracted))["links"]
    result = []
    for index, reference in enumerate(qa["reference_graph_facts"]):
        result.append({
            "subject": reference["subject"],
            "subject_id": links[2 * index]["entity_id"],
            "subject_link_status": links[2 * index]["status"],
            "relation_id": canonical_id(reference.get("predicate", reference.get("relation")), "relation_id"),
            "object": reference["object"],
            "object_id": links[2 * index + 1]["entity_id"],
            "object_link_status": links[2 * index + 1]["status"],
            "timestamp": normalize_date(reference["timestamp"], "timestamp"),
            "timestamp_basis": reference.get("timestamp_basis"),
        })
    return result


def _graph_facts(extracted: ExtractedGraph) -> list[dict[str, Any]]:
    result = []
    for fact in extracted.graph.facts:
        evidence = extracted.evidence_by_fact_id[fact["fact_id"]]
        result.append({
            **{key: fact[key] for key in ("fact_id", "subject_id", "relation_id", "object_id", "timestamp")},
            "evidence": [{
                "subject": item["subject"]["text"],
                "relation": item["relation"]["text"],
                "object": item["object"]["text"],
                "locator": item["provenance"]["locator"],
                "excerpt": item["provenance"].get("excerpt"),
            } for item in evidence],
        })
    return result


def audit_variant(
    qa: list[dict[str, Any]], documents: list[dict[str, Any]],
    graphs: dict[str, ExtractedGraph], settings: dict[str, Any],
) -> dict[str, Any]:
    doc_by_id = {document["document_id"]: document for document in documents}
    facts_by_doc = {doc_id: _graph_facts(extracted) for doc_id, extracted in graphs.items()}
    reference_relations: set[str] = set()
    query_relations: set[str] = set()
    generated_relations = {fact["relation_id"] for facts in facts_by_doc.values() for fact in facts}
    pairs: Counter[tuple[str, str]] = Counter()
    partial_pairs: Counter[tuple[str, str]] = Counter()
    rows = []
    counts: Counter[str] = Counter()
    for item in qa:
        doc_id, qa_id = item["document_id"], item["qa_id"]
        extracted = graphs[doc_id]
        catalog = _entity_catalog(extracted)
        seed_link = _resolve_labels([item["srq"]["seed_entity"]], role="subject",
                                    document_id=doc_id, qa_id=qa_id, catalog=catalog)[0]
        answers = _resolve_labels(item["srq"]["answer"], role="object",
                                  document_id=doc_id, qa_id=qa_id, catalog=catalog)
        accepted = {link["entity_id"] for link in answers}
        query = {
            "qa_id": qa_id,
            "question": item["plain_text"]["question"],
            "seed_entity_ids": [seed_link["entity_id"]],
            "relation_sequence": item["srq"]["relation_path"],
            "temporal_constraint": {"operator": "on_or_before", "cutoff_date": doc_by_id[doc_id]["publication_date"]},
        }
        constrained = retrieve_subgraph(extracted.graph, query, graph_id=doc_id, settings=settings)
        relaxed = unconstrained_bfs(extracted.graph, query, settings)
        query_relations.update(canonical_id(value, "relation_id") for value in query["relation_sequence"])
        first_relation = canonical_id(query["relation_sequence"][0], "relation_id")
        counts["first_query_relation_in_document_graph"] += first_relation in extracted.graph.relation_ids
        counts["seed_has_first_relation_edge"] += bool(
            extracted.graph.outgoing_facts(seed_link["entity_id"], first_relation)
        )
        refs = _reference_facts(item, extracted)
        for reference in refs:
            reference_relations.add(reference["relation_id"])
            comparisons = [compare_fact(reference, fact) for fact in facts_by_doc[doc_id]]
            reference["comparisons"] = comparisons
            reference["related_extracted_facts"] = [
                {"comparison": comparison, "fact": fact}
                for comparison, fact in zip(comparisons, facts_by_doc[doc_id], strict=True)
                if comparison["direction"] != "unmatched" or comparison["relation_id_match"]
            ]
            counts["reference_facts"] += 1
            counts["exact_reference_matches"] += any(c["exact_match"] for c in comparisons)
            counts["same_direction_endpoint_matches"] += any(c["direction"] == "same" for c in comparisons)
            counts["reversed_endpoint_matches"] += any(c["direction"] == "reversed" for c in comparisons)
            for comparison, fact in zip(comparisons, facts_by_doc[doc_id], strict=True):
                if comparison["direction"] == "same":
                    pairs[(reference["relation_id"], fact["relation_id"])] += 1
                elif comparison["direction"] == "partial":
                    partial_pairs[(reference["relation_id"], fact["relation_id"])] += 1
        depth_candidates = set(relaxed["candidate_ids_at_query_depth"])
        any_candidates = set(relaxed["candidate_ids_any_hop"])
        constrained_candidates = set(constrained["candidate_answer_ids"])
        counts["questions"] += 1
        counts["seed_present"] += not relaxed["missing_entity_ids"]
        counts["constrained_with_candidates"] += bool(constrained_candidates)
        counts["relaxed_at_query_depth_with_candidates"] += bool(depth_candidates)
        counts["relaxed_any_hop_with_candidates"] += bool(any_candidates)
        counts["relaxed_at_query_depth_with_gold_candidate"] += bool(accepted & depth_candidates)
        counts["relaxed_any_hop_with_gold_candidate"] += bool(accepted & any_candidates)
        counts["constrained_with_gold_candidate"] += bool(accepted & constrained_candidates)
        counts["relaxed_limits_applied"] += relaxed["limits_applied"]
        rows.append({
            "qa_id": qa_id, "document_id": doc_id,
            "question": query["question"], "seed_text": item["srq"]["seed_entity"],
            "seed_entity_id": seed_link["entity_id"], "seed_link_status": seed_link["status"],
            "relation_path": query["relation_sequence"],
            "accepted_answers": [{"text": link["text"], "entity_id": link["entity_id"]} for link in answers],
            "reference_facts": refs,
            "constrained": {
                "status": constrained["retrieval_status"],
                "candidate_ids": constrained["candidate_answer_ids"],
                "retrieved_fact_ids": [fact["fact_id"] for fact in constrained["facts"]],
                "limits_applied": constrained["limits_applied"],
            },
            "unconstrained": relaxed,
            "gold_candidates_at_query_depth": sorted(accepted & depth_candidates),
            "gold_candidates_any_hop": sorted(accepted & any_candidates),
        })
    overlap = reference_relations & generated_relations
    return {
        "summary": dict(sorted(counts.items())),
        "relation_vocabulary": {
            "reference_relation_ids": sorted(reference_relations),
            "query_path_relation_ids": sorted(query_relations),
            "generated_relation_ids": sorted(generated_relations),
            "overlap_ids": sorted(overlap),
            "relation_id_overlap": len(overlap) / len(reference_relations) if reference_relations else None,
            "query_path_overlap_ids": sorted(query_relations & generated_relations),
            "query_path_relation_id_overlap": len(query_relations & generated_relations) / len(query_relations) if query_relations else None,
            "generated_vocabulary_fraction_in_reference": len(overlap) / len(generated_relations) if generated_relations else None,
            "same_direction_endpoint_pairs": [
                {"reference_relation": reference, "generated_relation": generated, "reference_fact_comparisons": count}
                for (reference, generated), count in sorted(pairs.items())
            ],
            "partial_endpoint_cooccurrences": [
                {"reference_relation": reference, "generated_relation": generated, "reference_fact_comparisons": count}
                for (reference, generated), count in sorted(partial_pairs.items())
            ],
        },
        "graphs": facts_by_doc,
        "questions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    collection = root / "data" / "raw" / "data_collection"
    paths = {
        "gold": root / "data" / "annotations" / "document_event_gold_v2.json",
        "training": collection / "training" / "training_collection.json",
        "development": collection / "development" / "development_collection.json",
        "qa": collection / "development" / "development_qa.json",
        "spec": root / "outputs" / "task137" / "compatibility_benchmark_spec.json",
        "retrieval": root / "configs" / "retrieval_config.yaml",
    }
    data = {key: json.loads(paths[key].read_text(encoding="utf-8"))
            for key in ("gold", "training", "development", "qa", "spec")}
    warnings = validate_v2(data["gold"], data["training"], data["development"])
    ids = {doc["document_id"] for doc in data["gold"]["documents"]}
    documents = [doc for doc in data["development"] if doc["document_id"] in ids]
    qa = [item for item in data["qa"] if item["document_id"] in ids]
    if not qa or any(item.get("collection") != "development" for item in qa):
        raise ValueError("expected development questions for the annotated documents")
    settings = yaml.safe_load(paths["retrieval"].read_text(encoding="utf-8"))
    settings = {key: settings[key] for key in ("strategy", "max_hops", "max_nodes", "max_edges")}
    _, _, _, _, _, baseline_graphs = _evaluate_extracted_development_graphs(
        qa, documents, data["spec"]["thresholds"],
    )
    nlp = load_parser()
    improved_graphs = build_dependency_graphs(documents, nlp)
    report = {
        "schema_version": 1,
        "benchmark_id": data["gold"]["benchmark_id"],
        "scope": "E6-A annotated development documents and QA only; no holdout data read.",
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "code_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                root / "src" / "evaluation" / "document_integrated_trigger_experiment.py",
                root / "src" / "evaluation" / "document_dependency_ablations.py",
                root / "src" / "evaluation" / "document_trigger_followup.py",
                root / "src" / "evaluation" / "task137_runner.py",
                root / "src" / "ingestion" / "extracted_graph.py",
                root / "src" / "ingestion" / "source_adapters.py",
                root / "src" / "retrieval" / "subgraph_retriever.py",
            )
        },
        "python_version": platform.python_version(),
        "parser": {"name": MODEL, "version": nlp.meta["version"], "spacy_version": importlib.metadata.version("spacy")},
        "retrieval_settings": settings,
        "validation_warnings": warnings,
        "protocol": {
            "alignment": "Every reference fact is compared with every extracted graph fact in the same document. IDs use the E6-A entity resolver; direction is relative to reference endpoints.",
            "relation_id_overlap": "Distinct reference-fact relation IDs also occurring anywhere in the extracted graphs, divided by distinct reference-fact relation IDs. This is lexical overlap, not semantic equivalence or per-document coverage.",
            "relation_pairs": "Reference/generated pairs are reported only where both directed endpoint IDs match; timestamp need not match. These are associations, not validated semantic mappings; repeated references count repeatedly.",
            "partial_endpoint_cooccurrences": "Reference/generated relations with at least one shared endpoint, but not both directed endpoints. These are weak co-occurrences, not inferred mappings; unrelated facts can share an endpoint.",
            "retrieval": "Production constrained BFS versus experimental outgoing BFS without relation filtering, with the same resolved seeds, date cutoff and node/edge budgets. Query-depth candidates use the original relation-path length; any-hop candidates union all depths up to max_hops.",
            "limitations": "Candidates can be irrelevant, missing seeds do not prove normalization failure, and matching IDs do not establish semantic correctness. Inverse edges are included. No model or passage fallback is run.",
        },
        "baseline": audit_variant(qa, documents, baseline_graphs, settings),
        "dependency_nominal_filtered": audit_variant(qa, documents, improved_graphs, settings),
    }
    output = args.output_dir or root / "outputs" / "experiments" / "document_graph_alignment"
    _atomic_write(output / "report.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({key: report[key]["summary"] for key in ("baseline", "dependency_nominal_filtered")}, indent=2))


if __name__ == "__main__":
    main()
