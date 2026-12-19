"""Development-only experiments E14-E16 for semantic event graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from src.evaluation.document_dependency_ablations import load_parser
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.semantic_document_graph import construct_semantic_document_graph


ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT = ROOT / "data" / "raw" / "data_collection" / "development"
OUTPUT = ROOT / "outputs" / "experiments" / "semantic_event_study"


def _read(path: Path) -> tuple[Any, str]:
    content = path.read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def _write(name: str, data: Any) -> None:
    _atomic_write(OUTPUT / name, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_development() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    documents, doc_hash = _read(DEVELOPMENT / "development_collection.json")
    qa, qa_hash = _read(DEVELOPMENT / "development_qa.json")
    gold, gold_hash = _read(ROOT / "data" / "annotations" / "document_event_gold_v2.json")
    if not documents or any(d.get("partition") != "development" for d in documents):
        raise ValueError("expected only development documents")
    ids = {d["document_id"] for d in documents}
    if len(ids) != len(documents) or any(
        q.get("collection") != "development" or q.get("document_id") not in ids for q in qa
    ):
        raise ValueError("invalid development documents or QA")
    if gold.get("partition") != "development" or gold.get("annotation_status") != "reviewed":
        raise ValueError("expected reviewed development event annotations")
    for doc in documents:
        if hashlib.sha256(doc["raw_text"].encode("utf-8")).hexdigest() != doc["sha256_raw_text"]:
            raise ValueError(f"{doc['document_id']}: source hash mismatch")
    source = {doc["document_id"]: doc for doc in documents}
    for item in gold["documents"]:
        doc = source[item["document_id"]]
        if item["raw_text_sha256"] != doc["sha256_raw_text"]:
            raise ValueError(f"{item['document_id']}: annotation hash mismatch")
        for event in item["events"]:
            trigger = event["trigger"]
            if doc["raw_text"][trigger["start"]:trigger["end"]] != trigger["surface"]:
                raise ValueError(f"{event['id']}: trigger offset mismatch")
    return documents, qa, gold, {
        "documents": doc_hash, "qa": qa_hash, "event_gold": gold_hash,
        "semantic_extractor": hashlib.sha256(
            (ROOT / "src" / "ingestion" / "semantic_document_graph.py").read_bytes()
        ).hexdigest(),
    }


def coverage(
    documents: list[dict[str, Any]], gold: dict[str, Any], graphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify reviewed event mentions, not all events in the collection."""
    graph_by_id = {graph["document_id"]: graph for graph in graphs}
    schemas = {"release": "release_event", "vote_to_confirm": "confirmation_event"}
    rows = []
    for item in gold["documents"]:
        graph = graph_by_id[item["document_id"]]
        for event in item["events"]:
            trigger = event["trigger"]
            diagnostics = [
                row for row in graph["diagnostics"]
                if row["start"] <= trigger["start"] and trigger["end"] <= row["end"]
            ]
            if len(diagnostics) != 1:
                raise ValueError(f"{event['id']}: expected exactly one containing sentence")
            trace = diagnostics[0]
            schema = schemas.get(event["relation"])
            if schema is None:
                outcome = "unsupported_event_schemas"
            elif event["status"] != "completed" or event["polarity"] != "positive":
                outcome = "failed_semantic_validation"
            elif trace["outcome"] == "emitted" and any(
                assertion["event_id"] == trace["event_id"]
                and assertion["event_type"] == schema
                and assertion["evidence"]["start"] <= trigger["start"]
                and trigger["end"] <= assertion["evidence"]["end"]
                for assertion in graph["event_assertions"]
            ):
                outcome = "captured"
            else:
                outcome = trace["outcome"] if trace["outcome"] != "emitted" else "missing_event_detection"
            rows.append({
                "document_id": item["document_id"], "event_id": event["id"],
                "gold_relation": event["relation"], "status": event["status"],
                "polarity": event["polarity"], "trigger": trigger,
                "classification": outcome, "extractor_trace": trace,
            })
    counts = Counter(row["classification"] for row in rows)
    return {
        "document_count": len(documents),
        "documents_with_assertions": sum(bool(graph["event_assertions"]) for graph in graphs),
        "annotated_documents": len(gold["documents"]),
        "annotated_event_count": len(rows),
        "classification_counts": {
            key: counts[key] for key in (
                "captured", "missing_event_detection", "missing_typed_arguments",
                "unsupported_event_schemas", "failed_semantic_validation",
            )
        },
        "events": rows,
        "documents": [{
            "document_id": graph["document_id"],
            "assertion_count": len(graph["event_assertions"]),
            "has_event_annotation": any(x["document_id"] == graph["document_id"] for x in gold["documents"]),
        } for graph in graphs],
        "limitations": [
            "Classifications cover the reviewed event inventory in three development documents only; annotations are not exhaustive outside designated regions.",
            "The other 15 documents have no event-level gold in this study; absence of an assertion does not identify a cause.",
            "The existing extractor abstains on planned and negative events; their classification is an intentional semantic-validation restriction.",
            "A pattern miss is classified as missing event detection; it does not prove that the source lacks typed arguments.",
            "The event gold status is reviewed; its independent reviewer identity and complete semantic-role coverage are not established by this file.",
        ],
    }


def candidate_coverage(
    documents: list[dict[str, Any]], graphs: list[dict[str, Any]], nlp: Any,
) -> dict[str, Any]:
    """Classify unverified trigger candidates across all development documents."""
    from src.evaluation.document_trigger_followup import discover_triggers

    graph_by_id = {graph["document_id"]: graph for graph in graphs}
    counts: Counter[str] = Counter()
    details = []
    for document in documents:
        graph = graph_by_id[document["document_id"]]
        parsed = nlp(document["raw_text"])
        triggers = discover_triggers(parsed, nominal=True)
        triggers.update(
            (token.idx, token.idx + len(token)) for token in parsed
            if token.pos_ in {"NOUN", "PROPN"} and token.lemma_.casefold() == "briefing"
        )
        for start, end in sorted(triggers):
            span = parsed.char_span(start, end, alignment_mode="strict")
            if span is None:
                raise ValueError(f"{document['document_id']}: trigger token alignment failure")
            token = span.root
            lemma = token.lemma_.casefold()
            schema = {
                "release": "release_event", "confirm": "confirmation_event",
                "confirmation": "confirmation_event", "briefing": "briefing_event",
            }.get(lemma)
            if lemma == "vote" and any(child.lemma_.casefold() == "confirm" for child in token.children):
                schema = "confirmation_event"
            containing = [row for row in graph["diagnostics"] if row["start"] <= start < end <= row["end"]]
            if len(containing) != 1:
                raise ValueError(f"{document['document_id']}: trigger outside diagnostic sentences")
            trace = containing[0]
            if schema is None:
                outcome = "unsupported_event_schemas"
            elif trace["outcome"] == "emitted" and any(
                item["event_id"] == trace["event_id"] and item["event_type"] == schema
                and item["evidence"]["start"] <= start < end <= item["evidence"]["end"]
                for item in graph["event_assertions"]
            ):
                outcome = "captured"
            elif trace["outcome"] == "emitted":
                outcome = "missing_event_detection"
            else:
                outcome = trace["outcome"]
            counts[outcome] += 1
            details.append({
                "document_id": document["document_id"], "trigger": {"start": start, "end": end, "text": span.text},
                "lemma": lemma, "schema": schema, "classification": outcome, "extractor_trace": trace,
            })
    return {
        "candidate_count": len(details),
        "classification_counts": {
            key: counts[key] for key in (
                "captured", "missing_event_detection", "missing_typed_arguments",
                "unsupported_event_schemas", "failed_semantic_validation",
            )
        },
        "by_document": {
            doc["document_id"]: dict(Counter(row["classification"] for row in details if row["document_id"] == doc["document_id"]))
            for doc in documents
        },
        "candidates": details,
        "limitations": [
            "Candidates are parser-proposed triggers, not independently verified events; nominal mentions and duplicate or nested triggers may be included.",
            "Schema assignment is a limited lexical diagnostic and does not infer a production semantic fact or establish recall.",
            "The containing sentence's extractor trace can reflect an unrelated mention or another trigger in that sentence.",
        ],
    }


def run_e14() -> None:
    documents, _, gold, hashes = load_development()
    nlp = load_parser()
    graphs = [
        construct_semantic_document_graph(d["document_id"], d["raw_text"], nlp, include_diagnostics=True)
        for d in documents
    ]
    report = coverage(documents, gold, graphs)
    report["unverified_trigger_candidate_audit"] = candidate_coverage(documents, graphs, nlp)
    report.update({"schema_version": 1, "experiment": "E14", "input_sha256": hashes,
                   "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "parser": {"name": nlp.meta["name"], "version": nlp.meta["version"]},
                   "holdout_accessed": False, "task137_status": "blocked"})
    _write("e14_graphs.json", graphs)
    report["graphs_sha256"] = hashlib.sha256((OUTPUT / "e14_graphs.json").read_bytes()).hexdigest()
    _write("e14_report.json", report)
    print(json.dumps({key: report[key] for key in
                      ("document_count", "documents_with_assertions", "annotated_documents",
                       "annotated_event_count", "classification_counts")}, indent=2))


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def _date(value: str) -> str | None:
    for form in ("%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, form).date().isoformat()
        except ValueError:
            continue
    return None


def _source_span(span: dict[str, Any], document: dict[str, Any]) -> bool:
    start, end = span.get("start"), span.get("end")
    text = document["raw_text"]
    return (
        span.get("document_id") == document["document_id"]
        and type(start) is int and type(end) is int and 0 <= start < end <= len(text)
        and text[start:end] == span.get("text")
    )


def _reviewed_passage_contains(
    question: dict[str, Any], assertion: dict[str, Any], document: dict[str, Any],
) -> bool:
    evidence = assertion["evidence"]
    return any(
        passage.get("document_id") == document["document_id"]
        and any(
            paragraph["paragraph_id"] == passage.get("paragraph_id")
            and paragraph["char_start"] == passage.get("char_start")
            and paragraph["char_end"] == passage.get("char_end")
            and document["raw_text"][paragraph["char_start"]:paragraph["char_end"]] == paragraph["text"]
            for paragraph in document["paragraphs"]
        )
        and passage["char_start"] <= evidence["start"] < evidence["end"] <= passage["char_end"]
        for passage in question.get("supporting_passages", [])
    )


def correctness(
    documents: list[dict[str, Any]], qa: list[dict[str, Any]], graphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare complete anchored facts with separately reviewed QA references."""
    role_types = {
        "confirmed_person": ("confirmation_event", "person"),
        "confirmed_role": ("confirmation_event", "office"),
        "confirmed_on": ("confirmation_event", "date"),
        "released_product": ("release_event", "product"),
        "released_by": ("release_event", "organization"),
        "released_as": ("release_event", "product_form"),
        "reference_date": ("release_event", "date"),
        "briefing_topic": ("briefing_event", "topic"),
        "named_officials": ("briefing_event", "person"),
        "scheduled_for": ("briefing_event", "date"),
        "watch_online": ("briefing_event", "url"),
    }
    doc_by_id = {doc["document_id"]: doc for doc in documents}
    reviewed = [q for q in qa if q.get("annotation_status") == "reviewed_and_verified"]
    details = []
    for graph in graphs:
        document = doc_by_id[graph["document_id"]]
        assertions = {item["assertion_id"]: item for item in graph["event_assertions"]}
        for fact in graph["semantic_facts"]:
            assertion = assertions.get(fact["provenance"]["assertion_id"])
            evidence = fact["provenance"]["evidence"]
            provenance_valid = bool(
                assertion
                and fact["subject_id"] == assertion["event_id"]
                and _source_span(assertion["evidence"], document)
                and _source_span(evidence, document)
                and assertion["evidence"]["start"] <= evidence["start"]
                and evidence["end"] <= assertion["evidence"]["end"]
                and evidence["text"] == fact["object"]["value"]
                and graph["source_sha256"] == document["sha256_raw_text"]
            )
            peer_facts = [
                other for other in graph["semantic_facts"]
                if other["subject_id"] == fact["subject_id"]
            ]
            peers = {other["relation"]: other["object"]["value"] for other in peer_facts}
            person, role = peers.get("confirmed_person"), peers.get("confirmed_role")
            product = peers.get("released_product")
            relation = fact["relation"]
            subject_anchor = {
                "confirmed_person": role,
                "confirmed_role": person,
                "confirmed_on": f"{person} confirmation" if person else None,
                "released_by": product,
            }.get(relation)
            event_date = _date(peers["confirmed_on"]) if "confirmed_on" in peers else None
            expected_schema = role_types.get(relation)
            semantic_shape_valid = bool(
                assertion and expected_schema
                and assertion["event_type"] == expected_schema[0]
                and fact["object"]["type"] == expected_schema[1]
                and assertion["polarity"] == "affirmed"
                and assertion["status"] == (
                    "scheduled" if expected_schema[0] == "briefing_event" else "completed"
                )
                and len(peers) == len(peer_facts)
                and ("confirmed_on" not in peers or event_date is not None)
                and all(
                    other["provenance"]["assertion_id"] == assertion["assertion_id"]
                    and _source_span(other["provenance"]["evidence"], document)
                    and assertion["evidence"]["start"] <= other["provenance"]["evidence"]["start"]
                    < other["provenance"]["evidence"]["end"] <= assertion["evidence"]["end"]
                    and other["provenance"]["evidence"]["text"] == other["object"]["value"]
                    and role_types.get(other["relation"]) == (assertion["event_type"], other["object"]["type"])
                    for other in peer_facts
                )
                and (
                    event_date is None or any(
                        attachment["relation"] == "confirmed_on"
                        and attachment["evidence"]["text"] == peers["confirmed_on"]
                        and _source_span(attachment["evidence"], document)
                        and assertion["evidence"]["start"] <= attachment["evidence"]["start"]
                        < attachment["evidence"]["end"] <= assertion["evidence"]["end"]
                        for attachment in assertion["temporal_attachments"]
                    )
                )
            )
            comparisons = []
            if assertion and subject_anchor:
                for question in reviewed:
                    if question["document_id"] != graph["document_id"]:
                        continue
                    if not _reviewed_passage_contains(question, assertion, document):
                        continue
                    for reference in question["reference_graph_facts"]:
                        if reference.get("predicate", reference.get("relation")) != relation:
                            continue
                        if _norm(reference["subject"]) != _norm(subject_anchor):
                            continue
                        # A publication date is not substituted for an event date.
                        if event_date is None or reference["timestamp"] != event_date:
                            continue
                        value = fact["object"]["value"]
                        expected = reference["object"]
                        matches = (
                            _date(value) == _date(expected) and _date(value) is not None
                            if fact["object"]["type"] == "date"
                            else _norm(value) == _norm(expected)
                        )
                        comparisons.append({"qa_id": question["qa_id"], "reference": reference,
                                            "object_matches": matches})
            if not provenance_valid:
                result = "invalid_provenance"
            elif not semantic_shape_valid:
                result = "invalid_semantic_fact"
            elif any(row["object_matches"] for row in comparisons):
                result = "matched_reviewed_complete_fact"
            elif comparisons:
                result = "potential_false_positive_review_required"
            else:
                result = "unverified"
            details.append({
                "document_id": graph["document_id"], "fact": fact,
                "assertion": assertion, "source_offsets_valid": provenance_valid,
                "semantic_shape_valid": semantic_shape_valid,
                "subject_anchor": subject_anchor, "event_date": event_date,
                "result": result, "reviewed_reference_comparisons": comparisons,
            })
    return {
        "semantic_fact_count": len(details),
        "outcomes": dict(Counter(item["result"] for item in details)),
        "facts": details,
        "false_positive_detection_scope": (
            "Flags object disagreements only when a reviewed QA reference has the same anchored subject, "
            "relation, explicit event date and supporting passage. Disagreements need adjudication."
        ),
        "precision": None,
        "recall": None,
        "limitations": [
            "Reviewed QA references use a different subject schema from event nodes; unmatched facts are unverified, not false positives.",
            "The reviewed QA is not an exhaustive semantic-event fact inventory; full precision, recall and false-positive counts are unavailable.",
            "Offset verification proves source linkage, not that a span entails a fact.",
            "Subject-anchor matching is limited to explicit confirmation roles and release products; aliases and implicit dates are not inferred.",
        ],
    }


def _e14_inputs(hashes: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report, _ = _read(OUTPUT / "e14_report.json")
    graphs, graph_hash = _read(OUTPUT / "e14_graphs.json")
    if (report["input_sha256"] != hashes or report["graphs_sha256"] != graph_hash
            or report["runner_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("E14 inputs or generated graphs changed; rerun E14 first")
    return graphs, report


def run_e15() -> None:
    documents, qa, _, hashes = load_development()
    graphs, _ = _e14_inputs(hashes)
    report = correctness(documents, qa, graphs)
    report.update({"schema_version": 1, "experiment": "E15", "input_sha256": hashes,
                   "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "e14_graphs_sha256": hashlib.sha256((OUTPUT / "e14_graphs.json").read_bytes()).hexdigest(),
                   "holdout_accessed": False, "task137_status": "blocked"})
    _write("e15_report.json", report)
    print(json.dumps({key: report[key] for key in ("semantic_fact_count", "outcomes", "precision", "recall")}, indent=2))


def augment_graphs(
    documents: list[dict[str, Any]], graphs: list[dict[str, Any]], baseline: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Add source-backed, explicitly event-dated semantic edges, without QA inputs."""
    from src.ingestion.entity_resolution import resolve_entity_mentions
    from src.ingestion.extracted_graph import build_graph_from_extraction_records

    documents_by_id = {document["document_id"]: document for document in documents}
    output = {}
    counts: Counter[str] = Counter()
    for graph in graphs:
        doc_id = graph["document_id"]
        document = documents_by_id[doc_id]
        original = baseline[doc_id]
        records = [deepcopy(record) for evidence in original.evidence_by_fact_id.values() for record in evidence]
        assertions = {item["event_id"]: item for item in graph["event_assertions"]}
        for fact in graph["semantic_facts"]:
            assertion = assertions[fact["subject_id"]]
            source = assertion["evidence"]
            argument = fact["provenance"]["evidence"]
            if (
                fact["provenance"]["assertion_id"] != assertion["assertion_id"]
                or not _source_span(source, document) or not _source_span(argument, document)
                or not source["start"] <= argument["start"] < argument["end"] <= source["end"]
                or argument["text"] != fact["object"]["value"]
                or graph["source_sha256"] != document["sha256_raw_text"]
            ):
                raise ValueError(f"{doc_id}: invalid semantic assertion provenance")
            dates = [a for a in assertion["temporal_attachments"] if a["relation"] == "confirmed_on"]
            if assertion["status"] != "completed" or assertion["polarity"] != "affirmed" or len(dates) != 1:
                counts["excluded_without_explicit_completed_event_date"] += 1
                continue
            timestamp = _date(dates[0]["evidence"]["text"])
            date_evidence = dates[0]["evidence"]
            if (timestamp is None or not _source_span(date_evidence, document)
                    or not source["start"] <= date_evidence["start"] < date_evidence["end"] <= source["end"]):
                raise ValueError(f"{doc_id}: invalid semantic event time")
            value = fact["object"]["value"]
            if fact["object"]["type"] == "date":
                value = _date(value)
                if value is None:
                    raise ValueError(f"{doc_id}: invalid semantic date argument")
            provenance = {
                "source_id": doc_id, "original_source_id": doc_id,
                "source_name": doc_id, "source_type": "extracted_text",
                "locator": f"semantic:{assertion['assertion_id']}",
                "excerpt": source["text"], "char_start": source["start"],
                "char_end": source["end"], "argument_evidence": argument,
                "derivation_rule": fact["provenance"]["rule"],
            }
            link = resolve_entity_mentions(
                [{"text": value, "role": "object", "provenance": provenance}], catalog={},
            )["links"][0]
            records.append({
                "schema_version": 1,
                "subject": {"text": assertion["event_id"], "entity_id": assertion["event_id"]},
                "relation": {"text": fact["relation"], "relation_id": fact["relation"]},
                "object": {"text": value, "entity_id": link["entity_id"]},
                "timestamp": {"date": timestamp, "kind": "explicit_event_time", "text": dates[0]["evidence"]["text"]},
                "provenance": provenance,
            })
            counts["projected_semantic_facts"] += 1
        output[doc_id] = build_graph_from_extraction_records(records, failures=original.failures)
    if set(output) != set(baseline) or set(output) != set(documents_by_id):
        raise ValueError("baseline, semantic graphs and development documents must match")
    return output, dict(counts)


def exact_fact_recall(
    qa: list[dict[str, Any]], graphs: dict[str, Any], predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    from src.evaluation.document_graph_alignment_experiment import _reference_facts
    from src.graph.graph_utils import fact_signature

    predictions_by_id = {p["qa_id"]: p for p in predictions}
    total = available = retrieved = 0
    for question in qa:
        graph = graphs[question["document_id"]]
        refs = {fact_signature(item) for item in _reference_facts(question, graph)}
        all_facts = {fact_signature(item) for item in graph.graph.facts}
        retrieved_ids = set(predictions_by_id[question["qa_id"]]["retrieved_fact_ids"])
        found = {fact_signature(item) for item in graph.graph.facts if item["fact_id"] in retrieved_ids}
        total += len(refs)
        available += len(refs & all_facts)
        retrieved += len(refs & found)
    return {
        "reference_fact_occurrences": total, "in_graph": available, "retrieved": retrieved,
        "in_graph_recall": available / total if total else None,
        "retrieved_recall": retrieved / total if total else None,
        "matching": "Exact directed subject ID, relation ID, object ID and ISO timestamp per question.",
    }


def hybrid_candidate_recall(
    documents: list[dict[str, Any]], qa: list[dict[str, Any]], labels: list[dict[str, Any]],
    graphs: dict[str, Any], model_predictions: list[dict[str, Any]],
    hybrid_predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    from src.evaluation.task137_runner import (
        _build_development_passage_index, _entity_catalog, _graph_evidence_has_provenance,
    )
    from src.ingestion.entity_resolution import resolve_entity_mentions
    from src.retrieval.passage_answerer import _extract_event_paths, _rank_entity_spans
    from src.retrieval.passage_retriever import retrieve_hybrid_evidence

    index = _build_development_passage_index(documents)
    labels_by_id = {item["qa_id"]: item for item in labels}
    rows_by_id = {item["qa_id"]: item for item in model_predictions}
    hybrid_by_id = {item["qa_id"]: item for item in hybrid_predictions}
    covered = total = fallback_count = 0
    for question in qa:
        qa_id, doc_id = question["qa_id"], question["document_id"]
        row, graph = rows_by_id[qa_id], graphs[doc_id]
        query = question["plain_text"]["question"]
        seed = question["srq"]["seed_entity"]
        evidence = retrieve_hybrid_evidence(
            index, f"{query} {seed}", graph_candidate_ids=row["predicted_answer_ids"],
            graph_fact_ids=row["retrieved_fact_ids"],
            graph_evidence_sufficient=bool(row["predicted_answer_ids"])
            and _graph_evidence_has_provenance(row["retrieved_fact_ids"], graph), limit=5,
        )
        if evidence["fallback_reason"] is None:
            candidates = set(row["candidate_answer_ids"])
        else:
            fallback_count += 1
            passages = evidence["passages"]
            spans = _extract_event_paths(seed, question["srq"]["relation_path"], passages)
            if not spans:
                spans = _rank_entity_spans(query, seed, passages)
            mentions = [{
                "text": item["text"], "role": "object",
                "provenance": {
                    "source_id": item["citations"][0]["document_id"],
                    "source_type": "extracted_text",
                    "locator": item["citations"][0]["locator"],
                },
            } for item in spans]
            candidates = {
                link["entity_id"] for link in resolve_entity_mentions(
                    mentions, catalog=_entity_catalog(graph),
                )["links"] if isinstance(link["entity_id"], str)
            }
        if not set(hybrid_by_id[qa_id]["predicted_answer_ids"]) <= candidates:
            raise ValueError(f"{qa_id}: reconstructed candidates omit an actual hybrid answer")
        gold = set(labels_by_id[qa_id]["accepted_answer_ids"])
        covered += len(gold & candidates)
        total += len(gold)
    return {
        "covered_answers": covered, "gold_answers": total,
        "recall": covered / total if total else None, "passage_fallback_questions": fallback_count,
        "definition": "Graph candidates, or all preselection extractive event-path/entity-span candidates on the passage branch.",
    }


def hybrid_citation_validity(
    documents: list[dict[str, Any]], predictions: list[dict[str, Any]], graphs: dict[str, Any],
) -> dict[str, Any]:
    import re

    from src.evaluation.task137_runner import _passage_citations_are_valid
    from src.ingestion.source_adapters import _SENTENCE_BOUNDARY, _split_paragraphs

    sources = {d["document_id"]: d for d in documents}
    answered = valid = invalid = 0
    for row in predictions:
        if not row["predicted_answer_ids"]:
            continue
        answered += 1
        citations = row["citations"]
        if row["evidence_source"] == "document_passages":
            ok = _passage_citations_are_valid(citations, sources)
        else:
            ok = bool(citations)
            for citation in citations:
                doc_id = citation["document_id"]
                source = sources.get(doc_id)
                graph = graphs.get(doc_id)
                if source is None or graph is None:
                    ok = False
                    continue
                evidence = graph.evidence_by_fact_id.get(citation["fact_id"], [])
                matches = []
                for record in evidence:
                    provenance = record["provenance"]
                    if provenance.get("locator") != citation["locator"] or provenance.get("excerpt") != citation["text"]:
                        continue
                    if provenance["locator"].startswith("semantic:"):
                        start, end = provenance["char_start"], provenance["char_end"]
                        matches.append(source["raw_text"][start:end] == provenance["excerpt"])
                    else:
                        match = re.fullmatch(r"paragraph:(\d+)/sentence:(\d+)(?:/event:\d+)?", provenance["locator"])
                        if match is None:
                            matches.append(False)
                            continue
                        paragraphs = _split_paragraphs(source["raw_text"])
                        p, s = int(match.group(1)), int(match.group(2))
                        if not 1 <= p <= len(paragraphs):
                            matches.append(False)
                            continue
                        sentences = _SENTENCE_BOUNDARY.split(paragraphs[p - 1].strip())
                        matches.append(1 <= s <= len(sentences) and sentences[s - 1] == provenance["excerpt"])
                ok = ok and bool(matches) and all(matches)
        valid += ok
        invalid += not ok
    return {
        "answered_questions": answered, "source_locator_valid": valid, "invalid_or_unverifiable": invalid,
        "rate_among_answered": valid / answered if answered else None,
        "definition": "All cited source offsets or graph paragraph/sentence locators resolve to the recorded text; no entailment adjudication.",
    }


def run_e16() -> None:
    from src.evaluation.task137_runner import (
        _evaluate_extracted_development_graphs, _evaluate_task137_learned_checkpoint,
        _load_task137_learned_runtime,
    )

    documents, qa, _, hashes = load_development()
    semantic_graphs, _ = _e14_inputs(hashes)
    e15, _ = _read(OUTPUT / "e15_report.json")
    graph_hash = hashlib.sha256((OUTPUT / "e14_graphs.json").read_bytes()).hexdigest()
    if (e15["input_sha256"] != hashes or e15["e14_graphs_sha256"] != graph_hash
            or e15["runner_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError("E15 inputs changed; rerun E14 and E15 first")
    spec, spec_hash = _read(ROOT / "outputs" / "task137" / "compatibility_benchmark_spec.json")
    thresholds = spec["thresholds"]
    baseline_labels, _, baseline_extraction, _, _, baseline = _evaluate_extracted_development_graphs(
        qa, documents, thresholds,
    )
    augmented, projection = augment_graphs(documents, semantic_graphs, baseline)
    augmented_labels, _, augmented_extraction, _, _, augmented = _evaluate_extracted_development_graphs(
        qa, documents, thresholds, extracted_by_document=augmented,
    )
    runtime, checkpoint = _load_task137_learned_runtime(ROOT)
    base_report, base_rows, _, _, _, _ = _evaluate_task137_learned_checkpoint(
        qa, documents, baseline_labels, baseline, spec, runtime, checkpoint,
    )
    augmented_report, augmented_rows, _, hybrid_report, hybrid_rows, _ = _evaluate_task137_learned_checkpoint(
        qa, documents, augmented_labels, augmented, spec, runtime, checkpoint,
    )
    base_exact = exact_fact_recall(qa, baseline, base_rows)
    augmented_exact = exact_fact_recall(qa, augmented, augmented_rows)
    hybrid_candidates = hybrid_candidate_recall(
        documents, qa, augmented_labels, augmented, augmented_rows, hybrid_rows,
    )
    hybrid_citations = hybrid_citation_validity(documents, hybrid_rows, augmented)

    def graph_result(report: dict[str, Any], exact: dict[str, Any]) -> dict[str, Any]:
        metrics = report["metrics"]
        return {
            "exact_fact_recall": exact,
            "candidate_recall": metrics["candidate_answer_recall"],
            "answer_f1": metrics["answer_f1"],
            "explanation_support": None,
            "provenance_correctness": None,
            "model_invocations": metrics["model_invocation_count"],
            "limitations": [
                "The answer-only checkpoint does not emit explanations or citations; explanation support and provenance correctness are unavailable.",
            ],
        }

    report = {
        "schema_version": 1, "experiment": "E16", "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "benchmark_spec_sha256": spec_hash, "e14_graphs_sha256": graph_hash,
        "e15_report_sha256": hashlib.sha256((OUTPUT / "e15_report.json").read_bytes()).hexdigest(),
        "checkpoint": checkpoint, "question_count": len(qa),
        "projection": projection,
        "baseline_fact_count": baseline_extraction["fact_count"],
        "augmented_fact_count": augmented_extraction["fact_count"],
        "variants": {
            "existing_event_graph": graph_result(base_report, base_exact),
            "event_graph_plus_semantic_facts": graph_result(augmented_report, augmented_exact),
            "hybrid_augmented_graph_and_passages": {
                "exact_fact_recall": augmented_exact,
                "candidate_recall": hybrid_candidates,
                "answer_f1": hybrid_report["metrics"]["answer_f1"],
                "explanation_support": None,
                "explanation_support_proxy": hybrid_report["metrics"]["explanation_support"],
                "provenance_correctness": None,
                "citation_locator_validity": hybrid_citations,
                "limitations": [
                    "Exact graph-fact recall describes the augmented graph branch; passage evidence is not converted into reference graph facts.",
                    "The explanation-support proxy checks answer mentions and annotated passage IDs; it is not independent entailment or explanation support.",
                    "Citation locator validity checks source identity and offsets, not whether evidence entails the answer.",
                ],
            },
        },
        "limitations": [
            "Development-only exploratory comparison; no holdout or Task 137 gate evaluation.",
            "Only completed semantic assertions with explicitly attached event dates are projected into the dated graph.",
            "Event IDs remain source-derived nodes; no benchmark-question-derived aliases or projections are added to connect different QA subject schemas.",
            "Existing graph facts may use publication-date anchors and inverse edges; they are not independently validated event times.",
            "The same development questions informed earlier design and are not an independent generalization test.",
            "Only two emitted semantic facts matched reviewed QA under E15; other semantic facts remain unverified.",
        ],
        "holdout_accessed": False, "task137_status": "blocked",
    }
    _write("e16_baseline_predictions.json", base_rows)
    _write("e16_semantic_predictions.json", augmented_rows)
    _write("e16_hybrid_predictions.json", hybrid_rows)
    _write("e16_report.json", report)
    print(json.dumps({"projection": projection, "variants": report["variants"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e14", "e15", "e16"))
    args = parser.parse_args()
    if args.experiment == "e14":
        run_e14()
    elif args.experiment == "e15":
        run_e15()
    elif args.experiment == "e16":
        run_e16()


if __name__ == "__main__":
    main()
