"""Aggregate entity, relation and retrieval-independent fact alignment audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.document_graph_alignment_experiment import compare_fact
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.entity_resolution import _normalized_name


VARIANTS = ("baseline", "dependency_nominal_filtered")
ENTITY_CLASSES = ("EXACT MATCH", "CANONICALIZATION MATCH", "PARTIAL MATCH", "NO MATCH")
FACT_CLASSES = {
    (True, True, True): "Exact Match",
    (False, True, False): "Relation Match Only",
    (True, False, False): "Entity Match Only",
    (False, False, True): "Timestamp Match Only",
    (True, True, False): "Entity and Relation Match",
    (True, False, True): "Entity and Timestamp Match",
    (False, True, True): "Relation and Timestamp Match",
    (False, False, False): "No Match",
}


def _entity_labels(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aliases: dict[str, set[str]] = defaultdict(set)
    for fact in facts:
        for evidence in fact["evidence"]:
            for role in ("subject", "object"):
                aliases[fact[f"{role}_id"]].add(evidence[role])
    return [{"entity_id": entity_id, "labels": sorted(names)} for entity_id, names in sorted(aliases.items())]


def _partial_match(left: str, right: str) -> bool:
    left_tokens = re.findall(r"\w+", _normalized_name(left))
    right_tokens = re.findall(r"\w+", _normalized_name(right))
    if not left_tokens or not right_tokens:
        return False
    shorter, longer = sorted((left_tokens, right_tokens), key=len)
    if len(shorter) == len(longer) or (len(shorter) == 1 and len(shorter[0]) < 4):
        return False
    return any(longer[index:index + len(shorter)] == shorter for index in range(len(longer) - len(shorter) + 1))


def classify_seed(seed: str, entities: list[dict[str, Any]]) -> dict[str, Any]:
    matches = []
    for entity in entities:
        for label in entity["labels"]:
            if seed == label:
                category = ENTITY_CLASSES[0]
            elif _normalized_name(seed) == _normalized_name(label):
                category = ENTITY_CLASSES[1]
            elif _partial_match(seed, label):
                category = ENTITY_CLASSES[2]
            else:
                continue
            matches.append({"entity_id": entity["entity_id"], "graph_label": label, "class": category})
    matches.sort(key=lambda item: (ENTITY_CLASSES.index(item["class"]), item["entity_id"], item["graph_label"]))
    return {"classification": matches[0]["class"] if matches else ENTITY_CLASSES[3], "matching_labels": matches}


def classify_reference(reference: dict[str, Any], graph_facts: list[dict[str, Any]]) -> dict[str, Any]:
    facts_by_id = {fact["fact_id"]: fact for fact in graph_facts}
    if len(facts_by_id) != len(graph_facts):
        raise ValueError("graph has duplicate fact IDs")
    comparisons = reference["comparisons"]
    if len(comparisons) != len(facts_by_id) or {c["fact_id"] for c in comparisons} != set(facts_by_id):
        raise ValueError("reference comparisons do not cover the document graph exactly")
    witnesses: dict[str, list[str]] = defaultdict(list)
    axes: set[str] = set()
    one_endpoint = False
    reversed_endpoints = False
    best_score = 0
    for comparison in comparisons:
        fact = facts_by_id[comparison["fact_id"]]
        if comparison != compare_fact(reference, fact):
            raise ValueError(f"inconsistent comparison for fact {fact['fact_id']}")
        entity = comparison["direction"] == "same"
        relation = comparison["relation_id_match"]
        timestamp = comparison["timestamp_match"]
        mask = (entity, relation, timestamp)
        name = FACT_CLASSES[mask]
        if any(mask):
            witnesses[name].append(fact["fact_id"])
            best_score = max(best_score, sum(mask))
        axes.update(axis for axis, match in zip(("entity", "relation", "timestamp"), mask, strict=True) if match)
        one_endpoint |= comparison["direction"] in ("same", "partial", "reversed")
        reversed_endpoints |= comparison["direction"] == "reversed"
    best = sorted(name for mask, name in FACT_CLASSES.items() if sum(mask) == best_score and name in witnesses)
    if not best:
        best = ["No Match"]
    return {
        "classification": best[0] if len(best) == 1 else "Multiple Best Match Types",
        "best_match_classes": best,
        "observed_match_classes": sorted(witnesses),
        "witness_fact_ids_by_class": {name: sorted(ids) for name, ids in sorted(witnesses.items())},
        "dimension_match_exists": {axis: axis in axes for axis in ("entity", "relation", "timestamp")},
        "any_endpoint_match_any_direction": one_endpoint,
        "reversed_endpoint_pair_exists": reversed_endpoints,
        "graph_fact_count": len(graph_facts),
    }


def audit_variant(variant: dict[str, Any]) -> dict[str, Any]:
    graphs = variant["graphs"]
    entity_inventory = {doc_id: _entity_labels(facts) for doc_id, facts in graphs.items()}
    relations_by_doc = {
        doc_id: sorted({fact["relation_id"] for fact in facts})
        for doc_id, facts in graphs.items()
    }
    entity_counts: Counter[str] = Counter({name: 0 for name in ENTITY_CLASSES})
    fact_counts: Counter[str] = Counter({name: 0 for name in (*FACT_CLASSES.values(), "Multiple Best Match Types")})
    observed_counts: Counter[str] = Counter({name: 0 for name in FACT_CLASSES.values() if name != "No Match"})
    dimension_counts: Counter[str] = Counter()
    reference_relation_counts: Counter[str] = Counter()
    reference_relation_in_document_counts: Counter[str] = Counter()
    entity_rows, relation_rows, fact_rows = [], [], []
    for question in variant["questions"]:
        doc_id = question["document_id"]
        graph_facts = graphs[doc_id]
        entity_match = classify_seed(question["seed_text"], entity_inventory[doc_id])
        entity_counts[entity_match["classification"]] += 1
        entity_rows.append({
            "qa_id": question["qa_id"], "document_id": doc_id,
            "question": question["question"], "benchmark_seed": question["seed_text"],
            "resolved_seed_id": question["seed_entity_id"],
            "resolved_seed_in_graph": question["seed_entity_id"] in {entity["entity_id"] for entity in entity_inventory[doc_id]},
            **entity_match,
        })
        relation_rows.append({
            "qa_id": question["qa_id"], "document_id": doc_id,
            "benchmark_relation_path": question["relation_path"],
            "document_graph_relation_ids": relations_by_doc[doc_id],
            "path_relation_in_document_graph": [
                {"relation_id": relation, "present": relation in relations_by_doc[doc_id]}
                for relation in question["relation_path"]
            ],
        })
        for index, reference in enumerate(question["reference_facts"]):
            relation = reference["relation_id"]
            reference_relation_counts[relation] += 1
            reference_relation_in_document_counts[relation] += relation in relations_by_doc[doc_id]
            classification = classify_reference(reference, graph_facts)
            fact_counts[classification["classification"]] += 1
            observed_counts.update(classification["observed_match_classes"])
            dimension_counts.update(axis for axis, matches in classification["dimension_match_exists"].items() if matches)
            dimension_counts["any_endpoint_any_direction"] += classification["any_endpoint_match_any_direction"]
            dimension_counts["reversed_endpoint_pair"] += classification["reversed_endpoint_pair_exists"]
            fact_rows.append({
                "qa_id": question["qa_id"], "document_id": doc_id, "reference_index": index,
                "reference_fact": {key: reference[key] for key in (
                    "subject", "subject_id", "relation_id", "object", "object_id", "timestamp", "timestamp_basis",
                )},
                **classification,
            })
    vocabulary = variant["relation_vocabulary"]
    return {
        "entity_alignment": {
            "counts": dict(entity_counts),
            "document_graph_entities": entity_inventory,
            "questions": entity_rows,
        },
        "relation_alignment": {
            "reference_relation_ids": vocabulary["reference_relation_ids"],
            "generated_relation_ids": vocabulary["generated_relation_ids"],
            "overlap_ids": vocabulary["overlap_ids"],
            "relation_id_overlap": vocabulary["relation_id_overlap"],
            "document_graph_relation_ids": relations_by_doc,
            "reference_relation_occurrences": [
                {"relation_id": relation, "reference_facts": count,
                 "reference_facts_with_relation_in_same_document_graph": reference_relation_in_document_counts[relation]}
                for relation, count in sorted(reference_relation_counts.items())
            ],
            "same_direction_endpoint_pairs": vocabulary["same_direction_endpoint_pairs"],
            "partial_endpoint_cooccurrences": vocabulary["partial_endpoint_cooccurrences"],
            "questions": relation_rows,
        },
        "fact_alignment": {
            "reference_fact_count": len(fact_rows),
            "best_class_counts": dict(fact_counts),
            "observed_class_counts": dict(observed_counts),
            "dimension_match_counts": {axis: dimension_counts[axis] for axis in (
                "entity", "relation", "timestamp", "any_endpoint_any_direction", "reversed_endpoint_pair",
            )},
            "references": fact_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--input", type=Path, default=root / "outputs" / "experiments" / "document_graph_alignment" / "report.json")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "experiments" / "document_alignment_followup")
    args = parser.parse_args()
    source_bytes = args.input.read_bytes()
    source = json.loads(source_bytes)
    if source["schema_version"] != 1:
        raise ValueError("unsupported source report schema_version")
    report = {
        "schema_version": 1,
        "benchmark_id": source["benchmark_id"],
        "scope": source["scope"],
        "source_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_input_sha256": source["input_sha256"],
        "source_code_sha256": source["code_sha256"],
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": {
            "entity_alignment": "Per question, compare the seed against every endpoint label in its own document graph. Exact is literal equality; canonicalization is NFKC, casefold and whitespace normalization used by the resolver; partial is a contiguous whole-token subsequence, excluding one-token strings shorter than four characters and keeping underscores within tokens. Classes use exact > canonicalization > partial > none. Partial matches are unverified candidates, not links.",
            "relation_alignment": "Compare relation IDs literally, globally and within each question's document graph. Inverse relations are included. Shared vocabulary or single-endpoint co-occurrence does not imply semantic equivalence.",
            "fact_alignment": "Each reference occurrence is compared independently with every graph fact in the same document, without retrieval. Entity match requires both endpoint IDs in the same direction. A match class describes which of entity pair, relation ID, and timestamp match on one graph fact; No Match includes empty graphs. Best classes maximize the number of matching dimensions, retaining all ties. Observed class counts overlap across references; best class counts are exclusive.",
            "limitations": "Timestamp-only matches can be unrelated events, especially when extraction uses publication-date fallback. Labels, relation IDs and dates are not semantic event alignment. Repeated reference facts across questions count repeatedly. No holdout data, retrieval or model inference is used.",
        },
        **{name: audit_variant(source[name]) for name in VARIANTS},
    }
    _atomic_write(args.output_dir / "report.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({name: {
        "entity_alignment": report[name]["entity_alignment"]["counts"],
        "relation_id_overlap": report[name]["relation_alignment"]["relation_id_overlap"],
        "fact_best_class_counts": report[name]["fact_alignment"]["best_class_counts"],
        "fact_dimension_match_counts": report[name]["fact_alignment"]["dimension_match_counts"],
    } for name in VARIANTS}, indent=2))


if __name__ == "__main__":
    main()
