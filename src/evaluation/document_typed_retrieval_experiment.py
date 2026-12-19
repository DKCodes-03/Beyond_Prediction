"""E21: compare graph retrieval with typed event-node traversal."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.evaluation.document_graph_alignment_experiment import _reference_facts
from src.evaluation.document_semantic_experiments import (
    OUTPUT, ROOT, _date, _e14_inputs, _norm, _read, _write, load_development,
)
from src.evaluation.document_semantic_followup import _graphs_and_predictions
from src.evaluation.task137_runner import _entity_catalog, _resolve_labels
from src.graph.graph_utils import fact_signature


_PATHS = {
    "release_event": (
        ("released_by", "released_product", "released"),
        ("released_product", "released_by", "released_by"),
    ),
    "confirmation_event": (
        ("confirmed_person", "confirmed_role", "confirmed_role"),
        ("confirmed_role", "confirmed_person", "confirmed_person"),
        ("confirmed_person", "confirmed_on", "confirmed_on"),
        ("confirmed_role", "confirmed_on", "confirmed_on"),
    ),
}
_PARENTHETICAL = re.compile(
    r"\b(?P<name>[A-Z][A-Za-z&.-]*(?:\s+(?:[A-Z][A-Za-z&.-]*|of|the|and|for)){1,7})"
    r"\s*\((?P<acronym>[A-Z]{2,8})\)"
)


def source_aliases(text: str) -> dict[str, set[str]]:
    """Use only unambiguous explicitly parenthesized initialisms from the source."""
    aliases: dict[str, set[str]] = defaultdict(set)
    for match in _PARENTHETICAL.finditer(text):
        name, acronym = match.group("name"), match.group("acronym")
        initials = "".join(word[0].upper() for word in name.split()
                           if word.casefold() not in {"of", "the", "and", "for"})
        if initials != acronym:
            continue
        left, right = _norm(name), _norm(acronym)
        aliases[left].add(right)
        aliases[right].add(left)
    return {key: values for key, values in aliases.items()
            if len(values) == 1 and all(len(aliases[value]) == 1 for value in values)}


def _entity_id(text: str, document_id: str, catalog: dict[str, list[str]]) -> str | None:
    return _resolve_labels([text], role="object", document_id=document_id,
                           qa_id="e21-source-entity", catalog=catalog)[0]["entity_id"]


def typed_facts(semantic: dict[str, Any], document: dict[str, Any], graph: Any) -> list[dict[str, Any]]:
    """Traverse explicitly typed co-arguments of dated completed event nodes."""
    if semantic["source_sha256"] != document["sha256_raw_text"]:
        raise ValueError(f"{document['document_id']}: semantic source mismatch")
    catalog = _entity_catalog(graph)
    facts = []
    for assertion in semantic["event_assertions"]:
        if assertion["status"] != "completed" or assertion["polarity"] != "affirmed":
            continue
        evidence = assertion["evidence"]
        if document["raw_text"][evidence["start"]:evidence["end"]] != evidence["text"]:
            raise ValueError(f"{document['document_id']}: event evidence mismatch")
        roles: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for fact in semantic["semantic_facts"]:
            if fact["subject_id"] != assertion["event_id"]:
                continue
            span = fact["provenance"]["evidence"]
            if (fact["provenance"]["assertion_id"] != assertion["assertion_id"]
                    or not evidence["start"] <= span["start"] < span["end"] <= evidence["end"]
                    or document["raw_text"][span["start"]:span["end"]] != span["text"]
                    or fact["object"]["value"] != span["text"]):
                raise ValueError(f"{document['document_id']}: invalid role evidence")
            roles[fact["relation"]].append(fact)
        dates = roles["confirmed_on"]
        if len(dates) != 1 or not (timestamp := _date(dates[0]["object"]["value"])):
            continue
        for subject_role, object_role, relation in _PATHS.get(assertion["event_type"], ()):
            for subject in roles[subject_role]:
                for obj in roles[object_role]:
                    subject_text, object_text = subject["object"]["value"], obj["object"]["value"]
                    if obj["object"]["type"] == "date":
                        object_text = _date(object_text)
                        if object_text is None:
                            raise ValueError("invalid event date")
                    subject_id = _entity_id(subject_text, document["document_id"], catalog)
                    object_id = _entity_id(object_text, document["document_id"], catalog)
                    if subject_id is None or object_id is None:
                        continue
                    facts.append({
                        "subject": subject_text, "subject_id": subject_id,
                        "relation_id": relation, "object": object_text, "object_id": object_id,
                        "timestamp": timestamp, "event_id": assertion["event_id"],
                        "subject_role": subject_role, "object_role": object_role,
                        "evidence": evidence,
                    })
    return facts


def repaired_release_facts(
    predictions: list[dict[str, Any]], document: dict[str, Any], graph: Any,
) -> list[dict[str, Any]]:
    """Project E20 source-backed release roles with an explicitly resolved event time."""
    catalog = _entity_catalog(graph)
    facts = []
    for row in predictions:
        if (row["document_id"] != document["document_id"] or row["relation"] != "release"
                or row["status"] != "completed" or row["polarity"] != "positive"):
            continue
        evidence = row["evidence"]
        text = document["raw_text"]
        if text[evidence["start"]:evidence["end"]] != evidence["text"]:
            raise ValueError(f"{document['document_id']}: E20 event evidence mismatch")
        times = [item for item in row["times"] if item["role"] == "event_time"]
        if len(times) != 1:
            continue
        time = times[0]
        if (time.get("source") != "publication_date_resolved_today"
                or time["value"] != document["publication_date"]
                or not evidence["start"] <= time["start"] < time["end"] <= evidence["end"]
                or text[time["start"]:time["end"]].casefold() != "today"):
            continue
        roles = {role: [item for item in row["roles"] if item["role"] == role]
                 for role in ("subject", "object")}
        if len(roles["subject"]) != 1 or len(roles["object"]) != 1:
            continue
        values = {}
        for role, expected_type in (("subject", "organization"), ("object", "artifact")):
            span = roles[role][0]
            if (span["type"] != expected_type
                    or not evidence["start"] <= span["start"] < span["end"] <= evidence["end"]):
                raise ValueError(f"{document['document_id']}: invalid E20 role span")
            value = text[span["start"]:span["end"]]
            entity_id = _entity_id(value, document["document_id"], catalog)
            if entity_id is None:
                break
            values[role] = (value, entity_id)
        if len(values) != 2:
            continue
        agent, product = values["subject"], values["object"]
        for subject, obj, relation, subject_role, object_role in (
            (agent, product, "released", "released_by", "released_product"),
            (product, agent, "released_by", "released_product", "released_by"),
        ):
            facts.append({
                "subject": subject[0], "subject_id": subject[1], "relation_id": relation,
                "object": obj[0], "object_id": obj[1], "timestamp": time["value"],
                "event_id": f"e20:{document['document_id']}:{row['trigger_start']}",
                "subject_role": subject_role, "object_role": object_role, "evidence": evidence,
            })
    return facts


def traverse(
    seed: str, relation_path: list[str], cutoff: str, facts: list[dict[str, Any]],
    aliases: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Return matching directed logical facts, never inventing question aliases."""
    if len(relation_path) != 1:
        return []
    normalized = _norm(seed)
    linked = {normalized} | (aliases or {}).get(normalized, set())
    return [{**fact, "seed_link_method": "exact" if _norm(fact["subject"]) == normalized
             else "source_parenthetical_initialism"}
            for fact in facts if _norm(fact["subject"]) in linked
            and fact["relation_id"] == relation_path[0] and fact["timestamp"] <= cutoff]


def run_e21() -> None:
    documents, qa, _, hashes = load_development()
    graphs, _, baseline, _ = _graphs_and_predictions(documents, qa, hashes)
    semantic, _ = _e14_inputs(hashes)
    e20, e20_hash = _read(OUTPUT / "e20_report.json")
    if (e20.get("experiment") != "E20" or e20.get("input_sha256") != hashes
            or e20.get("runner_sha256") != hashlib.sha256(
                (ROOT / "src" / "evaluation" / "document_semantic_validation_repair.py").read_bytes()
            ).hexdigest()
            or e20.get("scorer_sha256") != hashlib.sha256(
                (ROOT / "src" / "evaluation" / "document_semantic_followup.py").read_bytes()
            ).hexdigest()
            or e20.get("e17_report_sha256") != hashlib.sha256((OUTPUT / "e17_report.json").read_bytes()).hexdigest()):
        raise ValueError("E20 inputs changed; rerun E20 before E21")
    documents_by_id = {doc["document_id"]: doc for doc in documents}
    typed = {item["document_id"]: typed_facts(item, documents_by_id[item["document_id"]],
                                               graphs[item["document_id"]]) for item in semantic}
    for document in documents:
        doc_id = document["document_id"]
        typed[doc_id].extend(repaired_release_facts(e20["predictions"]["tuple_repair"], document, graphs[doc_id]))
    aliases = {doc["document_id"]: source_aliases(doc["raw_text"]) for doc in documents}
    baseline_by_id = {row["qa_id"]: row for row in baseline}
    variants: dict[str, list[dict[str, Any]]] = {
        "current_graph_retrieval": [], "typed_event_traversal": [], "typed_with_source_entity_linking": [],
    }
    for question in qa:
        doc_id, qa_id = question["document_id"], question["qa_id"]
        graph, doc, row = graphs[doc_id], documents_by_id[doc_id], baseline_by_id[qa_id]
        catalog = _entity_catalog(graph)
        expected = {x["entity_id"] for x in _resolve_labels(
            question["srq"]["answer"], role="object", document_id=doc_id, qa_id=qa_id, catalog=catalog
        ) if x["entity_id"] is not None}
        references = {fact_signature(f) for f in _reference_facts(question, graph)}
        baseline_facts = [f for f in graph.graph.facts if f["fact_id"] in row["retrieved_fact_ids"]]
        for name, linking in (
            ("current_graph_retrieval", None), ("typed_event_traversal", {}),
            ("typed_with_source_entity_linking", aliases[doc_id]),
        ):
            extra = [] if linking is None else traverse(
                question["srq"]["seed_entity"], question["srq"]["relation_path"],
                doc["publication_date"], typed[doc_id], linking,
            )
            signatures = {fact_signature(f) for f in baseline_facts + extra}
            candidates = set(row["candidate_answer_ids"]) | {f["object_id"] for f in extra}
            answers = set(row["predicted_answer_ids"]) | {f["object_id"] for f in extra}
            overlap = len(expected & answers)
            f1 = 2 * overlap / (len(expected) + len(answers)) if expected or answers else 1.0
            variants[name].append({
                "qa_id": qa_id, "references": len(references),
                "retrieved_reference_facts": len(references & signatures),
                "retrieved_logical_facts": len(signatures),
                "gold_answers": len(expected), "candidate_hits": len(expected & candidates),
                "answer_f1": f1, "typed_paths": extra,
                "candidate_answer_ids": sorted(candidates), "predicted_answer_ids": sorted(answers),
            })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        total_ref = sum(row["references"] for row in rows)
        hits = sum(row["retrieved_reference_facts"] for row in rows)
        retrieved = sum(row["retrieved_logical_facts"] for row in rows)
        gold = sum(row["gold_answers"] for row in rows)
        candidate_hits = sum(row["candidate_hits"] for row in rows)
        return {
            "exact_fact_recall": hits / total_ref if total_ref else None,
            "reference_facts": total_ref, "retrieved_reference_facts": hits,
            "candidate_recall": candidate_hits / gold if gold else None,
            "candidate_hits": candidate_hits, "gold_answers": gold,
            "retrieval_precision": hits / retrieved if retrieved else None,
            "retrieved_logical_facts": retrieved,
            "answer_f1": sum(row["answer_f1"] for row in rows) / len(rows) if rows else None,
        }

    report = {
        "experiment": "E21", "schema_version": 1, "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_predictions_sha256": hashlib.sha256((OUTPUT / "e16_semantic_predictions.json").read_bytes()).hexdigest(),
        "e20_report_sha256": e20_hash,
        "source_aliases": {doc_id: {key: sorted(values) for key, values in mapping.items()}
                           for doc_id, mapping in aliases.items() if mapping},
        "variants": {name: summarize(rows) for name, rows in variants.items()},
        "predictions": variants, "holdout_accessed": False, "task137_status": "blocked",
        "limitations": [
            "Typed variants union logical co-argument paths and their answers with the E16 graph retrieval and learned answers; no learned model is rerun.",
            "Completed affirmed E14 events require explicit confirmation dates. E20 releases require an explicit 'today' cue resolved against the publication date; planned or negative events are not projected as completed facts.",
            "Logical typed paths are compared as directed subject, relation, object and event date; each counts once rather than counting both underlying role edges.",
            "Retrieval precision is reference-match precision, not factual precision: per-question reference facts may not be exhaustive.",
            "Entity linking uses only uniquely paired source-explicit parenthetical initialisms; no QA-derived aliases are created.",
            "One-hop typed traversal is a development prototype, not a general QA or compatibility result.",
        ],
    }
    _write("e21_report.json", report)
    print(json.dumps(report["variants"], indent=2))


if __name__ == "__main__":
    run_e21()
