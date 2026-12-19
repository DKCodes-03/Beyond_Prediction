"""Development-only follow-up experiments E17-E19.

These are diagnostic prototypes, not changes to the production extractor or
the Task 137 compatibility gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.evaluation.document_semantic_experiments import (
    OUTPUT, ROOT, _date, _e14_inputs, _norm, _read, _write, load_development,
)


def _restored(value: Any, source: str) -> None:
    if isinstance(value, dict):
        if {"start", "end", "text"} <= value.keys():
            value["text"] = source[value["start"]:value["end"]]
        for item in value.values():
            _restored(item, source)
    elif isinstance(value, list):
        for item in value:
            _restored(item, source)


def _punctuation_graph(document: dict[str, Any], nlp: Any) -> dict[str, Any]:
    from src.ingestion.semantic_document_graph import construct_semantic_document_graph

    text = document["raw_text"]
    # Mask possessive apostrophes only; quotation marks and contractions remain
    # subject to the existing conservative rejection guard.
    masked = re.sub(
        r"(?i)\b(?!it\b|he\b|she\b|that\b|what\b|who\b|there\b)(\w+)’(?=s\b)",
        lambda match: match.group(1) + "x", text,
    )
    graph = construct_semantic_document_graph(document["document_id"], masked, nlp, include_diagnostics=True)
    _restored(graph, text)
    for fact in graph["semantic_facts"]:
        fact["object"]["value"] = fact["provenance"]["evidence"]["text"]
    graph["source_sha256"] = document["sha256_raw_text"]
    # Masking changes the extractor's internal event IDs. They remain local to
    # this diagnostic graph and are never projected into a retrieval graph.
    return graph


def _supplement(document: dict[str, Any], nlp: Any, *, negative: bool, completed: bool = False) -> list[dict[str, Any]]:
    """Detect narrow, explicitly modal/negative release mentions without QA."""
    rows = []
    for paragraph in document["paragraphs"]:
        doc = nlp(paragraph["text"])
        base = paragraph["char_start"]
        for token in doc:
            if token.lemma_.casefold() != "release":
                continue
            sentence = token.sent
            sentence_text = sentence.text
            without_possessives = re.sub(
                r"(?i)\b(?!it\b|he\b|she\b|that\b|what\b|who\b|there\b)(\w+)’(?=s\b)",
                lambda match: match.group(1) + "x", sentence_text,
            )
            if re.search(r'["“”‘’]', without_possessives):
                continue
            children = list(token.children)
            if token.pos_ == "VERB":
                is_planned = any(t.lower_ == "will" and t.dep_ == "aux" for t in children)
                is_negative = any(t.dep_ == "neg" or t.lower_ == "no" for t in children)
                if completed and (is_planned or is_negative):
                    continue
                if is_negative and not negative or not is_planned and not is_negative and not completed:
                    continue
                if completed and sentence_text == without_possessives:
                    continue
                if any(t.lower_ in {"may", "might", "could", "would", "if", "allegedly", "reportedly"} for t in sentence):
                    continue
                subjects = [t for t in children if t.dep_ == "nsubj"]
                objects = [t for t in children if t.dep_ in {"dobj", "obj"}]
                if len(subjects) != 1 or len(objects) != 1:
                    continue
                agent = next((e for e in doc.ents if e.label_ == "ORG" and e.start <= subjects[0].i < e.end), None)
                product = next((c for c in doc.noun_chunks if c.root == objects[0]), None)
                if agent is None or product is None:
                    continue
                roles = [
                    {"role": "subject", "type": "organization", "start": base + agent.start_char, "end": base + agent.end_char},
                    {"role": "object", "type": "artifact", "start": base + product.start_char, "end": base + product.end_char},
                ]
                status = "planned" if is_planned else "non_existent" if is_negative else "completed"
                polarity = "negative" if is_negative else "positive"
            elif negative and token.pos_ == "NOUN" and any(t.lower_ == "no" for t in children):
                # The absent agent and product are deliberately not inferred.
                roles = []
                status, polarity = "non_existent", "negative"
            else:
                continue
            rows.append({
                "document_id": document["document_id"], "trigger_start": base + token.idx,
                "trigger_end": base + token.idx + len(token), "relation": "release",
                "status": status, "polarity": polarity, "roles": roles, "times": [],
                "evidence": {"start": base + sentence.start_char, "end": base + sentence.end_char,
                             "text": sentence_text},
                "method": "experimental_dependency_release",
            })
    return rows


def _events(graph: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for assertion in graph["event_assertions"]:
        text = assertion["evidence"]["text"]
        if assertion["event_type"] == "release_event":
            relation, trigger = "release", re.search(r"\breleased\b", text, re.IGNORECASE)
        elif assertion["event_type"] == "confirmation_event" and re.search(r"\bvoted\b.*\bto\s+confirm\b", text, re.IGNORECASE):
            relation, trigger = "vote_to_confirm", re.search(r"\bvoted\b", text, re.IGNORECASE)
        else:
            relation, trigger = None, None
        roles = []
        times = []
        for fact in graph["semantic_facts"]:
            if fact["subject_id"] != assertion["event_id"]:
                continue
            span = fact["provenance"]["evidence"]
            role = {"released_by": "subject", "released_product": "object", "confirmed_person": "object"}.get(fact["relation"])
            if role:
                argument_type = {"product": "artifact"}.get(fact["object"]["type"], fact["object"]["type"])
                roles.append({"role": role, "type": argument_type, "start": span["start"], "end": span["end"]})
            if fact["object"]["type"] == "date":
                times.append({"role": "event_time" if fact["relation"] == "confirmed_on" else "data_reference_time",
                              "value": _date(fact["object"]["value"])})
        row = {
            "document_id": graph["document_id"], "relation": relation,
            "status": assertion["status"],
            "polarity": "positive" if assertion["polarity"] == "affirmed" else "negative",
            "roles": roles, "times": times, "evidence": assertion["evidence"], "method": "existing_extractor",
        }
        if trigger is not None:
            row["trigger_start"] = assertion["evidence"]["start"] + trigger.start()
            row["trigger_end"] = assertion["evidence"]["start"] + trigger.end()
        rows.append(row)
    return rows


def _event_matches(prediction: dict[str, Any], event: dict[str, Any]) -> bool:
    trigger = event["trigger"]
    span = prediction["evidence"]
    return (
        prediction["relation"] == event["relation"]
        and prediction["status"] == event["status"]
        and prediction["polarity"] == event["polarity"]
        and span["start"] <= trigger["start"] < trigger["end"] <= span["end"]
        and "trigger_start" in prediction and "trigger_end" in prediction
        and trigger["start"] <= prediction["trigger_start"] < prediction["trigger_end"] <= trigger["end"]
    )


def _complete_tuple(prediction: dict[str, Any], event: dict[str, Any], gold_doc: dict[str, Any]) -> bool:
    expected_roles = {(p["role"], p["canonical_entity"]["entity_type"], p["mention"]["start"], p["mention"]["end"])
                      for p in event["participants"]}
    actual_roles = {(p["role"], p["type"], p["start"], p["end"]) for p in prediction["roles"]}
    expressions = {t["id"]: t for t in gold_doc["temporal_expressions"]}
    def time_key(role: str, value: Any) -> tuple[str, str]:
        return role, json.dumps(value, sort_keys=True, ensure_ascii=False)

    expected_times = {time_key(t["role"], expressions[t["expression_id"]]["value"]) for t in event["time_attachments"]}
    actual_times = {time_key(t["role"], t["value"]) for t in prediction["times"]}
    return actual_roles == expected_roles and actual_times == expected_times


def _match_events(predictions: list[dict[str, Any]], events: list[dict[str, Any]],
                  document: dict[str, Any], *, complete: bool) -> dict[int, int]:
    """Maximum one-to-one matching, independent of prediction ordering."""
    assigned: dict[int, int] = {}

    def assign(prediction_index: int, seen: set[int]) -> bool:
        prediction = predictions[prediction_index]
        for event_index, event in enumerate(events):
            if event_index in seen or not _event_matches(prediction, event):
                continue
            if complete and not _complete_tuple(prediction, event, document):
                continue
            seen.add(event_index)
            if event_index not in assigned or assign(assigned[event_index], seen):
                assigned[event_index] = prediction_index
                return True
        return False

    for prediction_index in range(len(predictions)):
        assign(prediction_index, set())
    return {prediction_index: event_index for event_index, prediction_index in assigned.items()}


def score_events(predictions: list[dict[str, Any]], gold: dict[str, Any]) -> dict[str, Any]:
    rows = []
    exhaustive = []
    for document in gold["documents"]:
        doc_predictions = [p for p in predictions if p["document_id"] == document["document_id"]]
        events = document["events"]
        mention_matches = _match_events(doc_predictions, events, document, complete=False)
        tuple_matches = _match_events(doc_predictions, events, document, complete=True)
        for event_index, event in enumerate(events):
            rows.append({"document_id": document["document_id"], "gold_event_id": event["id"],
                         "expected_event": event,
                         "matched": event_index in mention_matches.values(),
                         "complete_tuple": event_index in tuple_matches.values()})
        for region in document["annotation_regions"]:
            if region["completeness"] != "exhaustive":
                continue
            gold_events = [e for e in document["events"] if region["start"] <= e["trigger"]["start"] < region["end"]]
            region_predictions = [
                p for p in doc_predictions
                if region["start"] <= p.get("trigger_start", p["evidence"]["start"]) < region["end"]
            ]
            mention_matches = _match_events(region_predictions, gold_events, document, complete=False)
            tuple_matches = _match_events(region_predictions, gold_events, document, complete=True)
            for index, prediction in enumerate(region_predictions):
                exhaustive.append({"prediction": prediction, "matched": index in mention_matches,
                                   "complete_tuple": index in tuple_matches})
    tp = sum(row["matched"] for row in exhaustive)
    fp = len(exhaustive) - tp
    complete = sum(row["complete_tuple"] for row in exhaustive)
    return {
        "reviewed_events": len(rows), "matched_events": sum(r["matched"] for r in rows),
        "event_recall": sum(r["matched"] for r in rows) / len(rows) if rows else None,
        "complete_tuples": sum(r["complete_tuple"] for r in rows),
        "complete_tuple_recall": sum(r["complete_tuple"] for r in rows) / len(rows) if rows else None,
        "exhaustive_region_predictions": len(exhaustive), "semantic_true_positives": complete,
        "semantic_false_positives": len(exhaustive) - complete,
        "semantic_precision": complete / len(exhaustive) if exhaustive else None,
        "false_discovery_rate": (len(exhaustive) - complete) / len(exhaustive) if exhaustive else None,
        "mention_status_polarity_precision": tp / len(exhaustive) if exhaustive else None,
        "mention_status_polarity_true_positives": tp,
        "mention_status_polarity_false_positives": fp,
        "false_positive_rate": None,
        "false_positive_rate_reason": "No independently annotated universe of negative event candidates is available.",
        "event_rows": rows, "exhaustive_predictions": exhaustive,
    }


def run_e17() -> None:
    from src.evaluation.document_dependency_ablations import load_parser

    documents, _, gold, hashes = load_development()
    baseline, _ = _e14_inputs(hashes)
    nlp = load_parser()
    punctuation = [_punctuation_graph(document, nlp) for document in documents]
    base_rows = [p for graph in baseline for p in _events(graph)]
    punct_rows = [p for graph in punctuation for p in _events(graph)]
    for document in documents:
        for prediction in _supplement(document, nlp, negative=False, completed=True):
            if not any(row["document_id"] == prediction["document_id"] and
                       row["evidence"]["start"] <= prediction["trigger_start"] < row["evidence"]["end"]
                       for row in punct_rows):
                punct_rows.append(prediction)
    planned_rows = [p for document in documents for p in _supplement(document, nlp, negative=False)]
    neg_rows = [p for document in documents for p in _supplement(document, nlp, negative=True)]
    variants = {
        "conservative": base_rows,
        "punctuation": punct_rows,
        "punctuation_and_planned": punct_rows + planned_rows,
        "punctuation_planned_and_negation": punct_rows + neg_rows,
    }
    report = {
        "experiment": "E17", "schema_version": 1, "input_sha256": hashes,
        "e14_graphs_sha256": hashlib.sha256((OUTPUT / "e14_graphs.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parser": {"name": nlp.meta["name"], "version": nlp.meta["version"]},
        "variants": {name: score_events(rows, gold) for name, rows in variants.items()},
        "predictions": variants, "holdout_accessed": False, "task137_status": "blocked",
        "limitations": [
            "Event recall matches relation, trigger, status and polarity; it does not establish argument correctness.",
            "Complete tuples and semantic precision require exact typed participant mention offsets and every annotated temporal role/value; inferred participants are not credited unless actually emitted.",
            "Precision and false discovery are restricted to the three exhaustively annotated regions; selective regions are not treated as negative. The separately reported mention precision ignores arguments and time.",
            "The experimental rules cover only active explicitly modal/negative releases and nominal no-release cases; no inferred agent or date is added.",
            "Possessive masking and a dependency fallback are diagnostic prototypes, not production quotation or entailment solutions; other quotations remain rejected.",
        ],
    }
    _write("e17_report.json", report)
    print(json.dumps({k: {x: v[x] for x in ("matched_events", "complete_tuples", "semantic_precision", "false_discovery_rate")}
                      for k, v in report["variants"].items()}, indent=2))


def _graphs_and_predictions(documents: list[dict[str, Any]], qa: list[dict[str, Any]], hashes: dict[str, str]):
    from src.evaluation.document_semantic_experiments import augment_graphs
    from src.evaluation.task137_runner import _evaluate_extracted_development_graphs

    semantic, _ = _e14_inputs(hashes)
    report, _ = _read(OUTPUT / "e16_report.json")
    if report["input_sha256"] != hashes or report["e14_graphs_sha256"] != hashlib.sha256(
        (OUTPUT / "e14_graphs.json").read_bytes()
    ).hexdigest():
        raise ValueError("E16 inputs are stale; rerun E14-E16")
    spec, spec_hash = _read(ROOT / "outputs" / "task137" / "compatibility_benchmark_spec.json")
    runner_hash = hashlib.sha256((ROOT / "src" / "evaluation" / "document_semantic_experiments.py").read_bytes()).hexdigest()
    if report["benchmark_spec_sha256"] != spec_hash or report["runner_sha256"] != runner_hash:
        raise ValueError("E16 runner or benchmark changed; rerun E14-E16")
    _, _, _, _, _, baseline = _evaluate_extracted_development_graphs(qa, documents, spec["thresholds"])
    graphs, projection = augment_graphs(documents, semantic, baseline)
    if (sum(len(g.graph.facts) for g in baseline.values()) != report["baseline_fact_count"]
            or sum(len(g.graph.facts) for g in graphs.values()) != report["augmented_fact_count"]
            or projection != report["projection"]):
        raise ValueError("Rebuilt graph differs from E16; rerun E14-E16")
    model, _ = _read(OUTPUT / "e16_semantic_predictions.json")
    hybrid, _ = _read(OUTPUT / "e16_hybrid_predictions.json")
    ids = {q["qa_id"] for q in qa}
    if len(model) != len(ids) or {r["qa_id"] for r in model} != ids or len(hybrid) != len(ids) or {r["qa_id"] for r in hybrid} != ids:
        raise ValueError("E16 prediction questions do not match current development QA")
    for row in model:
        doc_id = next(q["document_id"] for q in qa if q["qa_id"] == row["qa_id"])
        if not set(row["retrieved_fact_ids"]) <= {f["fact_id"] for f in graphs[doc_id].graph.facts}:
            raise ValueError(f"{row['qa_id']}: E16 retrieved facts do not match rebuilt graph")
    return graphs, projection, model, hybrid


def run_e18() -> None:
    from src.evaluation.document_graph_alignment_experiment import _reference_facts, compare_fact

    documents, qa, _, hashes = load_development()
    graphs, projection, model, _ = _graphs_and_predictions(documents, qa, hashes)
    semantic_graphs, _ = _read(OUTPUT / "e14_graphs.json")
    role_types = {
        (g["document_id"], f["subject_id"], f["relation"]): f["object"]["type"]
        for g in semantic_graphs for f in g["semantic_facts"]
    }
    model_by_id = {r["qa_id"]: r for r in model}
    rows = []
    for question in qa:
        graph = graphs[question["document_id"]]
        semantic_facts = [
            fact for fact in graph.graph.facts
            if any(record["provenance"]["locator"].startswith("semantic:")
                   for record in graph.evidence_by_fact_id[fact["fact_id"]])
        ]
        for reference in _reference_facts(question, graph):
            comparisons = []
            for fact in semantic_facts:
                record = graph.evidence_by_fact_id[fact["fact_id"]][0]
                result = compare_fact(reference, fact)
                comparisons.append({
                    **result, "graph_relation": fact["relation_id"],
                    "graph_subject_id": fact["subject_id"], "graph_object_id": fact["object_id"],
                    "graph_object_surface": record["object"]["text"],
                    "graph_object_type": role_types[(question["document_id"], fact["subject_id"], fact["relation_id"])],
                    "graph_timestamp": fact["timestamp"],
                    "graph_timestamp_kind": record["timestamp"]["kind"],
                    "object_surface_equal": _norm(reference["object"]) == _norm(record["object"]["text"]),
                    "retrieved": fact["fact_id"] in model_by_id[question["qa_id"]]["retrieved_fact_ids"],
                })
            rows.append({"qa_id": question["qa_id"], "document_id": question["document_id"],
                         "reference": reference, "comparisons": comparisons})
    comparisons = [c for row in rows for c in row["comparisons"]]
    reference_rows = [r for r in rows if r["comparisons"]]
    counts = Counter()
    for row in reference_rows:
        for key in ("subject_id_match", "object_id_match", "relation_id_match", "timestamp_match",
                    "exact_match", "object_surface_equal", "retrieved"):
            counts[key] += any(c[key] for c in row["comparisons"])
        counts["reverse_endpoints"] += any(c["direction"] == "reversed" for c in row["comparisons"])
    report = {
        "experiment": "E18", "schema_version": 1, "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "e16_report_sha256": hashlib.sha256((OUTPUT / "e16_report.json").read_bytes()).hexdigest(),
        "e16_predictions_sha256": hashlib.sha256((OUTPUT / "e16_semantic_predictions.json").read_bytes()).hexdigest(),
        "projection": projection, "question_count": len(qa), "reference_fact_occurrences": len(rows),
        "reference_occurrences_in_documents_with_projected_semantic_facts": len(reference_rows),
        "reference_occurrences_with_any_match": dict(counts),
        "pairwise_comparison_count": len(comparisons),
        "semantic_event_assertions": [
            {"document_id": graph["document_id"], "assertion": assertion,
             "typed_roles": [fact for fact in graph["semantic_facts"] if fact["subject_id"] == assertion["event_id"]]}
            for graph in semantic_graphs for assertion in graph["event_assertions"]
        ],
        "projected_relation_ids": sorted({c["graph_relation"] for c in comparisons}),
        "reference_relation_ids_in_projected_documents": sorted({r["reference"]["relation_id"] for r in reference_rows}),
        "details": rows, "holdout_accessed": False, "task137_status": "blocked",
        "limitations": [
            "Each reference is compared only with semantic edges from its own document; counts are per reference, not independent retrieval trials.",
            "A match on individual fields may refer to different edges and does not imply a complete fact match.",
            "Event IDs are subjects of typed role edges; the QA references often use participant subjects. No question-derived graph aliases or edges are created.",
            "Only completed events with explicit confirmation dates are projected; excluded undated facts cannot be retrieved by the dated graph.",
            "Reference publication-date anchors and explicit event times are reported separately and must not be conflated.",
            "Entity linking uses the existing graph-derived catalog; unresolved mention IDs and surface similarity do not prove canonical identity.",
        ],
    }
    _write("e18_report.json", report)
    print(json.dumps({"projection": projection, "reference_occurrences": len(reference_rows),
                      "matches": dict(counts)}, indent=2))


def _citation_valid(citation: dict[str, Any], documents: dict[str, dict[str, Any]]) -> bool:
    document = documents.get(citation.get("document_id"))
    start, end = citation.get("char_start"), citation.get("char_end")
    return bool(document and isinstance(start, int) and not isinstance(start, bool)
                and isinstance(end, int) and not isinstance(end, bool)
                and 0 <= start < end <= len(document["raw_text"])
                and document["raw_text"][start:end] == citation.get("text")
                and any(p["paragraph_id"] == citation.get("paragraph_id")
                        and p["char_start"] <= start < end <= p["char_end"]
                        for p in document["paragraphs"]))


def _answer_equal(answer: str, expected: str) -> bool:
    if _norm(answer) == _norm(expected):
        return True
    a, b = _date(answer), _date(expected)
    return a is not None and b is not None and a == b


def _passage_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answered = sum(bool(r["answers"]) for r in rows)
    scored = sum(r["answer_scored"] for r in rows)
    correct = sum(r["answer_correct"] for r in rows)
    cited = sum(r["citation_offsets_scored"] for r in rows)
    return {
        "questions": len(rows), "answered": answered, "answer_scored": scored,
        "strict_answer_accuracy": correct / scored if scored else None,
        "correct_answers": correct,
        "annotated_support_passage_hit_rate": sum(r["support_hit"] for r in rows) / len(rows) if rows else None,
        "citation_offset_scored": cited,
        "citation_offset_valid_rate": sum(r["citation_offsets_valid"] for r in rows if r["citation_offsets_scored"]) / cited if cited else None,
        "answer_correct_and_cited_in_reviewed_support": sum(r["correct_and_reviewed_citation"] for r in rows),
        "evidence_entailment": None, "provenance_correctness": None,
        "unavailable_reason": "Independent answer-evidence entailment and citation relevance adjudications are not present.",
    }


def run_e19() -> None:
    from src.evaluation.task137_runner import _build_development_passage_index
    from src.retrieval.passage_answerer import answer_from_passages

    documents, qa, _, hashes = load_development()
    graphs, _, model, hybrid = _graphs_and_predictions(documents, qa, hashes)
    by_id = {d["document_id"]: d for d in documents}
    model_by_id = {r["qa_id"]: r for r in model}
    hybrid_by_id = {r["qa_id"]: r for r in hybrid}
    index = _build_development_passage_index(documents)
    variants: dict[str, list[dict[str, Any]]] = {
        "passage_retrieval_only": [], "passage_plus_extractive_selection": [],
        "graph_supported_passage_selection": [], "existing_hybrid": [],
    }
    for q in qa:
        query = q["plain_text"]["question"]
        seed, relation = q["srq"]["seed_entity"], q["srq"]["relation_path"]
        passages = index.retrieve(f"{query} {seed}", limit=5, include_list_context=True)
        graph = graphs[q["document_id"]]
        graph_passages = set()
        for fact_id in model_by_id[q["qa_id"]]["retrieved_fact_ids"]:
            for record in graph.evidence_by_fact_id[fact_id]:
                excerpt = record["provenance"].get("excerpt")
                if not excerpt:
                    continue
                for paragraph in by_id[q["document_id"]]["paragraphs"]:
                    if excerpt in paragraph["text"]:
                        graph_passages.add((q["document_id"], paragraph["paragraph_id"]))
        graph_ranked = sorted(passages, key=lambda p: (p["document_id"], p["paragraph_id"]) not in graph_passages)
        extraction = answer_from_passages(query, seed, relation, passages)
        supported_extraction = answer_from_passages(query, seed, relation, graph_ranked)
        existing = hybrid_by_id[q["qa_id"]]
        values = {
            "passage_retrieval_only": (passages, [], [], False),
            "passage_plus_extractive_selection": (passages, extraction["answers"], [c for a in extraction["answers"] for c in a["citations"]], True),
            "graph_supported_passage_selection": (graph_ranked, supported_extraction["answers"], [c for a in supported_extraction["answers"] for c in a["citations"]], True),
            "existing_hybrid": (passages if existing["evidence_source"] == "document_passages" else [],
                                existing.get("answers", []), existing.get("citations", []),
                                existing["evidence_source"] == "document_passages"),
        }
        expected_passages = {(p["document_id"], p["paragraph_id"]) for p in q["supporting_passages"]}
        for name, (retrieved, answers, citations, can_score) in values.items():
            predicted = [a["text"] for a in answers if isinstance(a.get("text"), str)]
            expected = q["srq"]["answer"]
            correct = bool(can_score and len(predicted) == len(expected)
                           and all(any(_answer_equal(a, e) for a in predicted) for e in expected))
            support_hit = any((p["document_id"], p["paragraph_id"]) in expected_passages for p in retrieved)
            valid = bool(citations) and all(_citation_valid(c, by_id) for c in citations)
            reviewed_citation = bool(citations) and all(
                (c.get("document_id"), c.get("paragraph_id")) in expected_passages
                and any(c.get("document_id") == p["document_id"]
                        and isinstance(c.get("char_start"), int) and isinstance(c.get("char_end"), int)
                        and p["char_start"] <= c["char_start"] < c["char_end"] <= p["char_end"]
                        for p in q["supporting_passages"])
                for c in citations
            )
            variants[name].append({
                "qa_id": q["qa_id"], "answers": answers, "citations": citations,
                "retrieved_passages": [{"document_id": p["document_id"], "paragraph_id": p["paragraph_id"]}
                                       for p in retrieved],
                "graph_boosted_passage_ids": sorted([list(p) for p in graph_passages]),
                "answer_scored": can_score, "answer_correct": correct, "support_hit": support_hit,
                "citation_offsets_scored": bool(citations) and all(c.get("source_type") == "document_passage" for c in citations),
                "citation_offsets_valid": valid, "correct_and_reviewed_citation": correct and valid and reviewed_citation,
            })
    # These manually specified probes have no evidence answering the question.
    probes = [
        ("Who leads NASA?", "NASA", ["leader"], "NASA released a report."),
        ("When was NASA founded?", "NASA", ["founded_on"], "NASA released a report in 2024."),
        ("Which agency launched Orion?", "Orion", ["launched_by"], "Orion is a spacecraft."),
        ("Who confirmed Alice Brown?", "Alice Brown", ["confirmed_by"], "Alice Brown wrote a book."),
        ("Who leads NASA?", "NASA", ["leader"], "NASA partnered with SpaceX on Artemis."),
        ("Who founded NASA?", "NASA", ["founded_by"], "NASA appointed Jane Wilson as director."),
        ("When was Orion launched?", "Orion", ["launch_date"], "NASA announced Orion on May 1, 2025."),
        ("Which agency confirmed Alice Brown?", "Alice Brown", ["confirmed_by"], "Alice Brown met the United States Senate."),
    ]
    negative_rows = []
    for i, (query, seed, relation, text) in enumerate(probes):
        passage = {"document_id": "synthetic", "paragraph_id": f"p{i}", "char_start": 0, "char_end": len(text), "text": text}
        result = answer_from_passages(query, seed, relation, [passage])
        negative_rows.append({"question": query, "passage": text, "result": result,
                              "rejected": not result["answers"]})
    report = {
        "experiment": "E19", "schema_version": 1, "input_sha256": hashes,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "e16_hybrid_predictions_sha256": hashlib.sha256((OUTPUT / "e16_hybrid_predictions.json").read_bytes()).hexdigest(),
        "variants": {name: _passage_metrics(rows) for name, rows in variants.items()},
        "unsupported_answer_rejection": {
            "probe_type": "eight manually constructed, single-passage synthetic no-answer cases",
            "extractive_rejected": sum(row["rejected"] for row in negative_rows),
            "total": len(negative_rows), "cases": negative_rows,
            "development_rate": None, "reason": "The reviewed development QA contains no labeled unanswerable questions.",
        },
        "predictions": variants, "holdout_accessed": False, "task137_status": "blocked",
        "limitations": [
            "Passage-only retrieval does not generate an answer; answer accuracy and entailment are not applicable.",
            "Graph-supported selection reorders the same retrieved BM25 passages when they contain an actual previously retrieved graph evidence excerpt; it does not reconstruct answers from the graph.",
            "The existing hybrid is the E16 graph-or-extractive runtime, not a generative language model; no evidence-based generative model was available in this pipeline.",
            "Existing hybrid graph-branch answers without answer text are excluded from strict text accuracy, not counted as errors.",
            "Strict answer accuracy is case/whitespace exact set matching with limited ISO/full-month date normalization; alternative correct wording is not credited.",
            "A citation in a reviewed support paragraph or with valid offsets is a proxy, not evidence entailment or provenance correctness.",
            "Synthetic no-answer probes are diagnostic and do not estimate rejection performance on real unanswerable questions.",
        ],
    }
    _write("e19_report.json", report)
    print(json.dumps({"variants": report["variants"], "unsupported_rejected": report["unsupported_answer_rejection"]["extractive_rejected"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("e17", "e18", "e19"))
    args = parser.parse_args()
    {"e17": run_e17, "e18": run_e18, "e19": run_e19}[args.experiment]()


if __name__ == "__main__":
    main()
