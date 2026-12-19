"""Development-only E7-E10 entity and relation compatibility experiments."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml

from src.evaluation.document_alignment_followup import _entity_labels, classify_seed
from src.evaluation.document_dependency_ablations import load_parser
from src.evaluation.document_gold_v2_experiments import validate_v2
from src.evaluation.document_graph_alignment_experiment import _graph_facts, _reference_facts
from src.evaluation.document_integrated_trigger_experiment import build_dependency_graphs, evaluate_variant
from src.evaluation.task137_runner import _entity_catalog, _resolve_labels
from src.graph.graph_utils import canonical_id
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.entity_resolution import _normalized_name
from src.ingestion.extracted_graph import ExtractedGraph, build_graph_from_extraction_records
from src.retrieval.temporal_filter import filter_facts_by_temporal_constraint
from src.training.train_document_oracle import load_document_oracle


# The only approved merge is restricted to this document and organization.
ALIASES = {
    "dev_gov_01": {"the u.s. census bureau": "U.S. Census Bureau"},
}
NORMALIZED_RELATIONS = {
    "includeed": "included",
    "provideed": "provided",
    "releaseed": "released",
    "sended": "sent",
}
# These preserve the assertion and reverse both endpoints, not its event time.
INVERSE_PROJECTIONS = {"released": "released_by", "captured": "captured_by"}

PARTIAL_REVIEW = {
    ("Lunar limb Earth image", "Earth"): ("invalid merge", "An image is not the depicted celestial body."),
    ("NASA Moon landing update", "NASA"): ("invalid merge", "An update is not an organization."),
    ("Artemis II lunar limb Earth image", "Earth"): ("invalid merge", "An image is not the depicted celestial body."),
    ("NASA update", "NASA"): ("invalid merge", "An update is not an organization."),
    ("lunar limb Earth image", "Earth"): ("invalid merge", "An image is not the depicted celestial body."),
    ("U.S. Census Bureau", "Census Bureau"): ("context-dependent canonicalization", "The short name needs disambiguation; it is not approved globally."),
    ("U.S. Census Bureau", "The U.S. Census Bureau"): ("valid canonicalization", "The definite article does not change the organization."),
    ("Jared Isaacman", "NASA Administrator Jared Isaacman\n\nNASA Associate Administrator Amit Kshatriya\n\nJeremy Parsons"): ("invalid merge", "A list of people is not one person."),
    ("resident population estimates", "population estimates"): ("context-dependent canonicalization", "The extracted mention refers to future releases; equivalence to the benchmark product is not established."),
    ("population estimates product", "population estimates"): ("context-dependent canonicalization", "A product and a generic estimates mention require source-specific disambiguation."),
    ("12th Archivist of the United States", "12th Archivist"): ("context-dependent canonicalization", "The abbreviated title needs contextual role and identity verification."),
    ("Bradford P. Wilson confirmation", "Wilson"): ("invalid merge", "A confirmation event is not a person."),
    ("Bradford P. Wilson confirmation", "Bradford P. Wilson"): ("invalid merge", "A confirmation event is not a person."),
}

RELATION_REVIEW = {
    "affiliated_agency": ("not currently representable", "No extracted affiliation role."),
    "briefing_topic": ("not currently representable", "No extracted briefing topic role."),
    "captured_by": ("directly extractable", "Directed inverse capture relation is extracted."),
    "captured_by_mission": ("not currently representable", "A crew or image mention does not identify a mission role."),
    "captured_on": ("not currently representable", "Requires an explicitly extracted event date as an entity."),
    "confirmed_on": ("not currently representable", "Requires an explicitly extracted confirmation date."),
    "confirmed_person": ("not currently representable", "Requires event/office and person roles."),
    "confirmed_role": ("not currently representable", "Requires a confirmed office role, not just a confirmation verb."),
    "demographic_variables": ("not currently representable", "Requires typed demographic variable arguments."),
    "depicts": ("not currently representable", "Requires an image depiction role."),
    "featured_program": ("not currently representable", "Requires a document-to-program role."),
    "geographic_scope": ("not currently representable", "Requires a geographic scope role."),
    "leads_agency": ("not currently representable", "Requires a leadership role."),
    "named_officials": ("not currently representable", "Requires list segmentation and official roles."),
    "population_type": ("not currently representable", "Requires a population-type role."),
    "produced_by": ("not currently representable", "Release does not establish production."),
    "reference_date": ("not currently representable", "Requires a data reference date, not a document anchor."),
    "released": ("directly extractable", "The directed release relation is extracted."),
    "released_as": ("not currently representable", "Requires an explicit product-format role."),
    "released_by": ("derivable through semantic projection", "Reverse a directed release assertion; preserve its timestamp."),
    "released_on": ("not currently representable", "Requires an explicit release date as an entity."),
    "scheduled_for": ("not currently representable", "Requires a scheduled event date."),
    "source_institution": ("not currently representable", "Release alone does not establish source institution."),
    "source_type": ("not currently representable", "Requires document-type metadata as a typed relation."),
    "watch_online": ("not currently representable", "Requires a typed event-to-URL role."),
}


def canonical_label(document_id: str, text: str) -> str:
    return ALIASES.get(document_id, {}).get(_normalized_name(text), text)


def _generated_id(document_id: str, text: str) -> str:
    return _resolve_labels([canonical_label(document_id, text)], role="subject",
                           document_id=document_id, qa_id="compatibility", catalog={})[0]["entity_id"]


def transform_qa(qa: list[dict[str, Any]], enabled: bool) -> list[dict[str, Any]]:
    result = copy.deepcopy(qa)
    if enabled:
        for item in result:
            doc = item["document_id"]
            srq = item["srq"]
            srq["seed_entity"] = canonical_label(doc, srq["seed_entity"])
            srq["answer"] = [canonical_label(doc, answer) for answer in srq["answer"]]
            for ref in item["reference_graph_facts"]:
                for role in ("subject", "object"):
                    ref[role] = canonical_label(doc, ref[role])
    return result


def normalize_relation(relation: str) -> str:
    inverse = relation.endswith("_by")
    base = relation[:-3] if inverse else relation
    return NORMALIZED_RELATIONS.get(base, base) + ("_by" if inverse else "")


def transform_graph(extracted: ExtractedGraph, document_id: str, *, entity: bool, relation: bool) -> ExtractedGraph:
    records = []
    for evidence in extracted.evidence_by_fact_id.values():
        for original in evidence:
            record = copy.deepcopy(original)
            if entity:
                for role in ("subject", "object"):
                    label = record[role]["text"]
                    if canonical_label(document_id, label) != label:
                        record[role]["entity_id"] = _generated_id(document_id, label)
            if relation:
                record["relation"]["relation_id"] = normalize_relation(record["relation"]["relation_id"])
            records.append(record)
    if relation:
        signatures = {
            (r["subject"]["entity_id"], r["relation"]["relation_id"], r["object"]["entity_id"], r["timestamp"]["date"])
            for r in records
        }
        for record in list(records):
            inverse = INVERSE_PROJECTIONS.get(record["relation"]["relation_id"])
            if inverse is None:
                continue
            signature = (record["object"]["entity_id"], inverse, record["subject"]["entity_id"], record["timestamp"]["date"])
            if signature in signatures:
                continue
            projected = copy.deepcopy(record)
            projected["subject"], projected["object"] = projected["object"], projected["subject"]
            projected["relation"]["relation_id"] = inverse
            projected["relation"]["text"] += " by"
            projected["projection"] = "directed_inverse"
            records.append(projected)
            signatures.add(signature)
    return build_graph_from_extraction_records(records, failures=extracted.failures)


def review_partial_matches(report: dict[str, Any]) -> list[dict[str, Any]]:
    reviews = []
    for variant in ("baseline", "dependency_nominal_filtered"):
        for question in report[variant]["entity_alignment"]["questions"]:
            if question["classification"] != "PARTIAL MATCH":
                continue
            for match in question["matching_labels"]:
                if match["class"] != "PARTIAL MATCH":
                    continue
                key = (question["benchmark_seed"], match["graph_label"])
                if key not in PARTIAL_REVIEW:
                    raise ValueError(f"unreviewed partial entity match: {key!r}")
                classification, rationale = PARTIAL_REVIEW[key]
                reviews.append({"variant": variant, "qa_id": question["qa_id"], "seed": key[0],
                                "graph_label": key[1], "classification": classification, "rationale": rationale,
                                "approved": canonical_label(question["document_id"], key[1]) == key[0]})
    return reviews


def alignment_metrics(qa: list[dict[str, Any]], original_qa: list[dict[str, Any]],
                      documents: list[dict[str, Any]], graphs: dict[str, ExtractedGraph]) -> dict[str, Any]:
    docs = {doc["document_id"]: doc for doc in documents}
    reference_relations, graph_relations = set(), set()
    counts: Counter[str] = Counter()
    details = []
    for item, original in zip(qa, original_qa, strict=True):
        doc_id = item["document_id"]
        extracted = graphs[doc_id]
        facts = _graph_facts(extracted)
        graph_relations.update(f["relation_id"] for f in facts)
        labels = _entity_labels(facts)
        original_match = classify_seed(original["srq"]["seed_entity"], labels)
        seed = _resolve_labels([item["srq"]["seed_entity"]], role="subject", document_id=doc_id,
                               qa_id=item["qa_id"], catalog=_entity_catalog(extracted))[0]["entity_id"]
        counts["literal_exact_seed"] += original_match["classification"] == "EXACT MATCH"
        counts["normalized_seed"] += original_match["classification"] == "CANONICALIZATION MATCH"
        counts["approved_canonical_seed"] += (
            original_match["classification"] not in ("EXACT MATCH", "CANONICALIZATION MATCH")
            and seed in extracted.graph.entity_ids
            and canonical_label(doc_id, original["srq"]["seed_entity"]) != original["srq"]["seed_entity"]
        ) or (
            original_match["classification"] == "PARTIAL MATCH"
            and any(canonical_label(doc_id, m["graph_label"]) == original["srq"]["seed_entity"]
                    for m in original_match["matching_labels"])
            and seed in extracted.graph.entity_ids
        )
        counts["seed_in_graph"] += seed in extracted.graph.entity_ids
        relation_id = canonical_id(item["srq"]["relation_path"][0], "relation_id")
        outgoing = extracted.graph.outgoing_facts(seed, relation_id)
        counts["seed_first_edge"] += bool(filter_facts_by_temporal_constraint(
            outgoing, {"operator": "on_or_before", "cutoff_date": docs[doc_id]["publication_date"]}))
        for ref in _reference_facts(item, extracted):
            reference_relations.add(ref["relation_id"])
            directed = [f for f in facts if f["subject_id"] == ref["subject_id"] and f["object_id"] == ref["object_id"]]
            same_relation = [f for f in directed if f["relation_id"] == ref["relation_id"]]
            same_date = [f for f in same_relation if f["timestamp"] == ref["timestamp"]]
            event_date = "explicit event date" in (ref["timestamp_basis"] or "").casefold()
            strict = [f for f in same_date if event_date and any(
                record["timestamp"]["kind"] != "document_anchor"
                for record in extracted.evidence_by_fact_id[f["fact_id"]])]
            timestamp_only = [f for f in facts if f["timestamp"] == ref["timestamp"]
                              and not (f["subject_id"] == ref["subject_id"] and f["object_id"] == ref["object_id"])
                              and f["relation_id"] != ref["relation_id"]]
            counts["references"] += 1
            counts["references_with_explicit_event_date"] += event_date
            counts["directed_endpoint_reference"] += bool(directed)
            counts["directed_relation_reference"] += bool(same_relation)
            counts["assertion_date_signature"] += bool(same_date)
            counts["strict_event_fact"] += bool(strict)
            counts["timestamp_only_reference"] += bool(timestamp_only)
            counts["aligned_endpoint_pairs"] += len(directed)
            counts["aligned_endpoint_relation_pairs"] += len(same_relation)
            category = RELATION_REVIEW[ref["relation_id"]][0]
            counts[f"{category}_references"] += 1
            counts[f"{category}_relation_present_in_document"] += ref["relation_id"] in {
                fact["relation_id"] for fact in facts
            }
            details.append({"qa_id": item["qa_id"], "relation": ref["relation_id"],
                            "directed_relation_fact_ids": [f["fact_id"] for f in same_relation],
                            "strict_event_fact_ids": [f["fact_id"] for f in strict],
                            "timestamp_only_count": len(timestamp_only)})
    n = len(qa)
    total = counts["references"]
    return {
        "counts": dict(counts), "question_count": n,
        "exact_entity_match_rate": counts["literal_exact_seed"] / n,
        "canonicalization_match_rate": (counts["normalized_seed"] + counts["approved_canonical_seed"]) / n,
        "seed_in_graph_rate": counts["seed_in_graph"] / n,
        "seed_to_first_edge_coverage": counts["seed_first_edge"] / n,
        "relation_id_overlap": len(reference_relations & graph_relations) / len(reference_relations),
        "overlap_ids": sorted(reference_relations & graph_relations),
        "directed_relation_match_recall": counts["directed_relation_reference"] / total,
        "endpoint_conditional_relation_agreement": (
            counts["aligned_endpoint_relation_pairs"] / counts["aligned_endpoint_pairs"]
            if counts["aligned_endpoint_pairs"] else None),
        "relation_match_precision": None,
        "strict_event_fact_recall": counts["strict_event_fact"] / total,
        "strict_explicit_event_fact_recall": (
            counts["strict_event_fact"] / counts["references_with_explicit_event_date"]
            if counts["references_with_explicit_event_date"] else None),
        "assertion_date_signature_recall": counts["assertion_date_signature"] / total,
        "relation_inventory_coverage_by_class": {
            category: {
                "reference_occurrences": counts[f"{category}_references"],
                "occurrences_with_relation_in_document": counts[f"{category}_relation_present_in_document"],
                "rate": (counts[f"{category}_relation_present_in_document"] / counts[f"{category}_references"]
                         if counts[f"{category}_references"] else None),
            }
            for category in ("directly extractable", "derivable through semantic projection", "not currently representable")
        },
        "reference_details": details,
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
        "checkpoint": root / "outputs" / "experiments" / "document_oracle" / "document_oracle.pt",
        "audit": root / "outputs" / "experiments" / "document_alignment_followup" / "report.json",
        "graph_audit": root / "outputs" / "experiments" / "document_graph_alignment" / "report.json",
    }
    data = {key: json.loads(paths[key].read_text(encoding="utf-8"))
            for key in ("gold", "training", "development", "qa", "spec", "audit")}
    warnings = validate_v2(data["gold"], data["training"], data["development"])
    ids = {doc["document_id"] for doc in data["gold"]["documents"]}
    documents = [doc for doc in data["development"] if doc["document_id"] in ids]
    qa = [item for item in data["qa"] if item["document_id"] in ids]
    if not qa or any(item.get("collection") != "development" for item in qa):
        raise ValueError("expected only annotated development questions")
    partial_review = review_partial_matches(data["audit"])
    if hashlib.sha256(paths["graph_audit"].read_bytes()).hexdigest() != data["audit"]["source_report_sha256"]:
        raise ValueError("the graph audit does not match the reviewed alignment report")
    for name in ("gold", "training", "development", "qa", "spec", "retrieval"):
        if hashlib.sha256(paths[name].read_bytes()).hexdigest() != data["audit"]["source_input_sha256"][name]:
            raise ValueError(f"prior audit input is stale: {name}")
    for name, digest in data["audit"]["source_code_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"prior audit code is stale: {name}")
    reference_relations = {canonical_id(ref.get("predicate", ref.get("relation")), "relation_id")
                           for item in qa for ref in item["reference_graph_facts"]}
    if set(RELATION_REVIEW) != reference_relations:
        raise ValueError(f"relation review mismatch: {set(RELATION_REVIEW) ^ reference_relations}")
    runtime = load_document_oracle(paths["checkpoint"])
    config = yaml.safe_load(paths["retrieval"].read_text(encoding="utf-8"))
    runtime.retrieval_settings = {key: config[key] for key in ("strategy", "max_hops", "max_nodes", "max_edges")}
    torch.set_num_threads(2)
    nlp = load_parser()
    graphs = build_dependency_graphs(documents, nlp)
    graph_audit = json.loads(paths["graph_audit"].read_text(encoding="utf-8"))
    prior_graphs = graph_audit["dependency_nominal_filtered"]["graphs"]
    for doc_id, graph in graphs.items():
        signature = lambda fact: tuple(fact[key] for key in ("subject_id", "relation_id", "object_id", "timestamp"))
        if {signature(fact) for fact in graph.graph.facts} != {signature(fact) for fact in prior_graphs[doc_id]}:
            raise ValueError(f"rebuilt baseline differs from prior audit: {doc_id}")
    variants = {}
    for name, entity, relation in (("A_baseline", False, False), ("B_relation", False, True),
                                   ("C_entity", True, False), ("D_combined", True, True)):
        variant_qa = transform_qa(qa, entity)
        variant_graphs = {doc_id: transform_graph(graph, doc_id, entity=entity, relation=relation)
                          for doc_id, graph in graphs.items()}
        alignment = alignment_metrics(variant_qa, qa, documents, variant_graphs)
        result, predictions = evaluate_variant(variant_qa, documents, data["spec"], runtime, variant_graphs)
        candidate_count = sum(len(row["candidate_answer_ids"]) for row in predictions)
        questions_by_id = {item["qa_id"]: item for item in variant_qa}
        false_count = 0
        for row in predictions:
            item = questions_by_id[row["qa_id"]]
            doc_id = item["document_id"]
            links = _resolve_labels(item["srq"]["answer"], role="object", document_id=doc_id,
                                    qa_id=item["qa_id"], catalog=_entity_catalog(variant_graphs[doc_id]))
            false_count += len(set(row["candidate_answer_ids"]) - {link["entity_id"] for link in links})
        variants[name] = {
            "alignment": alignment,
            "learned_pipeline": result,
            "false_candidate_rate": false_count / candidate_count if candidate_count else None,
            "candidate_count": candidate_count,
            "projected_fact_count": sum(
                any(record.get("projection") == "directed_inverse" for record in evidence)
                for graph in variant_graphs.values() for evidence in graph.evidence_by_fact_id.values()
            ),
            "predictions": predictions,
        }
    code_hashes = dict(data["audit"]["source_code_sha256"])
    module_paths = {Path(module.__file__).resolve() for module in list(sys.modules.values())
                    if module is not None and getattr(module, "__file__", None)
                    and Path(module.__file__).suffix == ".py"}
    module_paths.add(Path(__file__).resolve())
    for path in sorted(module_paths):
        if not path.is_relative_to(root / "src"):
            continue
        if "holdout" in path.name.casefold():
            raise ValueError("holdout module was loaded during development experiments")
        code_hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    input_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    lock = {
        "schema_version": 1,
        "status": "locked_for_development_reproduction_not_holdout_approval",
        "implementation_path": "Retain the previously selected hybrid architecture; do not activate experimental entity/relation mappings in production.",
        "reason": "Conservative entity grounding did not establish sufficient graph-only development compatibility for production activation.",
        "holdout_condition": "Existing holdout is contaminated; designate an independent replacement and verify the full lock before any access. Development gates are not met; confirmatory evaluation remains blocked.",
        "aliases": ALIASES, "relation_normalization": NORMALIZED_RELATIONS,
        "inverse_projections": INVERSE_PROJECTIONS, "retrieval_settings": runtime.retrieval_settings,
        "benchmark_thresholds": data["spec"]["thresholds"],
        "input_sha256": input_hashes, "code_sha256": code_hashes,
        "parser": {"name": nlp.meta["name"], "version": nlp.meta["version"]},
        "torch_version": str(torch.__version__),
    }
    report = {
        "schema_version": 1, "benchmark_id": data["gold"]["benchmark_id"],
        "scope": "Development-only E7-E10; replacement holdout not designated or accessed.",
        "prior_holdout_contamination": "Existing governance source exposed holdout QA during protocol inspection; do not use that holdout for confirmatory evaluation.",
        "validation_warnings": warnings,
        "input_sha256": input_hashes,
        "code_sha256": code_hashes,
        "experiment_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "retrieval_settings": runtime.retrieval_settings,
        "partial_match_review": partial_review,
        "relation_review": [{"relation": relation, "classification": RELATION_REVIEW[relation][0],
                             "rationale": RELATION_REVIEW[relation][1]} for relation in sorted(reference_relations)],
        "rules": {"document_scoped_aliases": ALIASES, "relation_normalization": NORMALIZED_RELATIONS,
                  "inverse_projections": INVERSE_PROJECTIONS},
        "limitations": [
            "Entity and relation reviews are development-derived and not independent precision labels.",
            "Relation precision and invalid-merge population rate require independent exhaustive adjudication; both are not estimable here.",
            "Strict event fact recall requires directed endpoints, relation and a matching explicit event date; publication anchors are not event facts.",
            "Assertion-date signatures and timestamp-only counts are diagnostics, not verified event fact matches.",
            "The existing learned pipeline's supporting-path recall uses literal dated signatures and can include publication anchors.",
            "Projection preserves extracted assertions, which can still be erroneous; inverse relation IDs alone do not verify source truth.",
        ],
        "invalid_merge_rate": None,
        "variants": variants,
    }
    output = args.output_dir or root / "outputs" / "experiments" / "document_compatibility_followup"
    lock_path = output / "lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
        raise ValueError("existing experiment lock differs; use a new output directory for a new development experiment")
    _atomic_write(lock_path, json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _atomic_write(output / "report.json", json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({name: {"alignment": value["alignment"]["counts"], "metrics": value["learned_pipeline"]["metrics"],
                             "false_candidate_rate": value["false_candidate_rate"]}
                      for name, value in variants.items()}, indent=2))


if __name__ == "__main__":
    main()
