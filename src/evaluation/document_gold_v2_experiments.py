"""Run source-grounded, development-only extraction diagnostics on event gold v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from src.evaluation.document_event_gold import _validate_time_value
from src.evaluation.document_extraction_baseline import validate_partitions
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import ExtractionSource, extract_source_records
from src.ingestion.source_adapters import _SENTENCE_BOUNDARY, _split_paragraphs, iter_source_records
from src.ingestion.temporal_extraction import extract_temporal_expressions


# Lexical relation labels are deliberately independent of the gold records.
RELATIONS = {
    "release": "release", "released": "release", "releases": "release",
    "capture": "capture", "captured": "capture", "captures": "capture",
    "provide": "provide_update", "provided": "provide_update", "will provide": "provide_update",
}


def _span(item: dict[str, Any], text: str, label: str) -> tuple[int, int]:
    start, end = item["start"], item["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"{label}: invalid span")
    if "surface" in item and item["surface"] != text[start:end]:
        raise ValueError(f"{label}: surface differs from source")
    return start, end


def _within(span: tuple[int, int], region: dict[str, Any]) -> bool:
    return region["start"] <= span[0] and span[1] <= region["end"]


def validate_v2(
    gold: dict[str, Any], training: list[dict[str, Any]], development: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Validate sources and spans; report annotations needing evidence review."""
    validate_partitions(training, development)
    if gold.get("schema_version") != 2.1 or gold.get("partition") != "development":
        raise ValueError("expected schema version 2.1 development annotations")
    if gold.get("annotation_status") not in {"refined_for_experiments_d_to_g_pending_human_review", "reviewed"}:
        raise ValueError("unexpected gold annotation review status")
    docs = {item["document_id"]: item for item in development}
    annotations = gold["documents"]
    if not annotations:
        raise ValueError("gold must contain documents")
    seen: set[str] = set()
    warnings = []
    actual_closed = set()
    for annotation in annotations:
        doc_id = annotation["document_id"]
        if doc_id in seen or doc_id not in docs:
            raise ValueError(f"duplicate or unknown document: {doc_id}")
        seen.add(doc_id)
        document = docs[doc_id]
        text = document["raw_text"]
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != document["sha256_raw_text"] or digest != annotation["raw_text_sha256"]:
            raise ValueError(f"{doc_id}: raw text hash mismatch")
        if (
            annotation["collection_id"] != document["collection_id"]
            or annotation["publication_date"] != document["publication_date"]
            or annotation["source_type"] != "extracted_text"
            or annotation["source_host"] != urlsplit(document["source_uri"]).hostname
        ):
            raise ValueError(f"{doc_id}: source metadata mismatch")
        paragraphs = {p["paragraph_id"]: p for p in document["paragraphs"]}
        regions = {}
        for region in annotation["annotation_regions"]:
            region_id = region["region_id"]
            if region_id in regions or region["paragraph_id"] not in paragraphs:
                raise ValueError(f"{doc_id}: invalid region identity")
            bounds = _span(region, text, region_id)
            paragraph = paragraphs[region["paragraph_id"]]
            if not paragraph["char_start"] <= bounds[0] < bounds[1] <= paragraph["char_end"]:
                raise ValueError(f"{doc_id}: region outside paragraph")
            completeness = region["completeness"]
            policy = region["negative_evidence_policy"]
            if (completeness, policy) not in {
                ("exhaustive", "closed_world_for_inventory"),
                ("selective_inventory_only", "open_world"),
            }:
                raise ValueError(f"{doc_id}: inconsistent region policy")
            if completeness == "exhaustive":
                actual_closed.add((doc_id, region_id, region["paragraph_id"]))
            if any(bounds[0] < other["end"] and other["start"] < bounds[1] for other in regions.values()):
                raise ValueError(f"{doc_id}: annotation regions overlap")
            regions[region_id] = region
        if not regions:
            raise ValueError(f"{doc_id}: missing regions")
        times = {}
        for time in annotation["temporal_expressions"]:
            time_id = time["id"]
            span = _span(time, text, time_id)
            if time_id in times or not any(_within(span, r) for r in regions.values()):
                raise ValueError(f"{doc_id}: invalid temporal annotation {time_id}")
            value = time["value"]
            if value is None:
                if time["basis"] != "underspecified":
                    raise ValueError(f"{time_id}: missing normalized value")
            elif time["kind"] == "interval":
                if not isinstance(value, dict) or value["start"] > value["end"]:
                    raise ValueError(f"{time_id}: invalid interval")
                for endpoint in ("start", "end"):
                    _validate_time_value(value[endpoint], time["precision"], time_id)
            else:
                _validate_time_value(value, time["precision"], time_id)
            times[time_id] = time
        ids = set()
        for event in annotation["events"]:
            event_id = event["id"]
            if event_id in ids or event["relation"] not in gold["relation_inventory"]:
                raise ValueError(f"{doc_id}: duplicate event or unknown relation")
            ids.add(event_id)
            if event["polarity"] not in {"positive", "negative"} or event["status"] not in {
                "completed", "planned", "non_existent",
            }:
                raise ValueError(f"{event_id}: unsupported status or polarity")
            evidence_ids = event["evidence_regions"]
            if not evidence_ids or len(set(evidence_ids)) != len(evidence_ids) or any(x not in regions for x in evidence_ids):
                raise ValueError(f"{event_id}: invalid evidence regions")
            evidence = [regions[x] for x in evidence_ids]
            trigger = _span(event["trigger"], text, event_id)
            event_span = _span(event["event_span"], text, event_id)
            if not any(_within(trigger, r) for r in evidence) or not (
                event_span[0] <= trigger[0] < trigger[1] <= event_span[1]
            ) or not any(_within(event_span, r) for r in evidence):
                raise ValueError(f"{event_id}: trigger outside event or evidence")
            if event["polarity"] == "negative":
                cue = _span(event["polarity_cue"], text, event_id)
                if not any(_within(cue, r) for r in evidence):
                    raise ValueError(f"{event_id}: polarity cue outside evidence")
            roles = set()
            for participant in event["participants"]:
                roles.add(participant["role"])
                mention = _span(participant["mention"], text, event_id)
                entity = participant["canonical_entity"]
                if not all(isinstance(entity.get(k), str) and entity[k].strip() for k in ("entity_id", "canonical_name", "entity_type")):
                    raise ValueError(f"{event_id}: invalid canonical entity")
                link = participant["coreference_link"]
                antecedent = link.get("antecedent")
                if antecedent:
                    _span(antecedent, text, event_id)
                if not any(_within(mention, r) for r in evidence):
                    warnings.append({
                        "document_id": doc_id, "event_id": event_id,
                        "reason": "participant_mention_outside_evidence_regions",
                    })
            if roles != {"subject", "object"}:
                raise ValueError(f"{event_id}: expected subject and object")
            for attachment in event["time_attachments"]:
                time = times.get(attachment["expression_id"])
                if time is None or not any(_within((time["start"], time["end"]), r) for r in evidence):
                    raise ValueError(f"{event_id}: temporal attachment outside evidence")
                if attachment["role"] not in {"event_time", "deadline", "data_reference_time"}:
                    raise ValueError(f"{event_id}: invalid temporal attachment role")
                if time["kind"] == "publication_date" or (
                    time["kind"] == "reference_date" and attachment["role"] != "data_reference_time"
                ):
                    raise ValueError(f"{event_id}: publication/reference date used as event time")
    declared_closed = {
        (r["document_id"], r["region_id"], r["paragraph_id"])
        for r in gold["scope"]["exhaustive_precision_regions"]
    }
    if declared_closed != actual_closed:
        raise ValueError("declared and actual exhaustive regions differ")
    return warnings


def _sentence_locations(document: dict[str, Any]) -> dict[tuple[int, int], tuple[int, int]]:
    paragraphs = document["paragraphs"]
    raw = document["raw_text"]
    if _split_paragraphs(raw) != [paragraph["text"] for paragraph in paragraphs]:
        raise ValueError(f"{document['document_id']}: source paragraph segmentation differs")
    locations = {}
    for number, paragraph in enumerate(paragraphs, 1):
        text = paragraph["text"]
        if raw[paragraph["char_start"]:paragraph["char_end"]] != text:
            raise ValueError(f"{document['document_id']}: paragraph offsets differ")
        start = 0
        sentences = []
        for boundary in _SENTENCE_BOUNDARY.finditer(text):
            sentences.append((start, boundary.start()))
            start = boundary.end()
        sentences.append((start, len(text)))
        for index, (start, end) in enumerate(sentences, 1):
            locations[(number, index)] = (paragraph["char_start"] + start, paragraph["char_start"] + end)
    return locations


def _unique_location(text: str, value: str, start: int) -> tuple[int, int] | None:
    matches = list(re.finditer(re.escape(value), text, flags=re.IGNORECASE))
    if len(matches) != 1:
        return None
    return start + matches[0].start(), start + matches[0].end()


def extract_predictions(document: dict[str, Any], path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run the actual prose adapter and locate its emitted spans conservatively."""
    raw = document["raw_text"]
    path.write_text(raw, encoding="utf-8")
    locations = _sentence_locations(document)
    predictions = []
    diagnostics: Counter[str] = Counter()
    for record in iter_source_records(path, source_type="extracted_text", original_source_id=document["document_id"]):
        if record.fields is None:
            continue
        match = re.fullmatch(r"paragraph:(\d+)/sentence:(\d+)(?:/event:\d+)?", record.provenance["locator"])
        if not match:
            raise ValueError("unexpected source locator")
        sentence_start, sentence_end = locations[(int(match[1]), int(match[2]))]
        sentence = raw[sentence_start:sentence_end].rstrip(".!?")
        fields = record.fields
        wording = fields.get("relation")
        if not isinstance(wording, str):
            diagnostics["records_without_relation"] += 1
            continue
        relation = RELATIONS.get(wording.casefold())
        if relation is None:
            diagnostics["out_of_inventory_records"] += 1
            continue
        verb = wording.split()[-1]
        trigger = _unique_location(sentence, verb, sentence_start)
        if trigger is None:
            diagnostics["unlocatable_triggers"] += 1
            continue
        arguments = {}
        for role in ("subject", "object"):
            value = fields.get(role)
            arguments[role] = (
                _unique_location(sentence, value, sentence_start)
                if isinstance(value, str) and value else None
            )
            if arguments[role] is None:
                diagnostics["unlocatable_" + role + "s"] += 1
        predictions.append({
            "trigger": trigger, "relation": relation,
            "subject": arguments["subject"], "object": arguments["object"],
            "sentence": (sentence_start, sentence_end),
        })
    return predictions, dict(diagnostics)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metric(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]], closed: bool) -> dict[str, Any]:
    tp, fn = len(gold & predicted), len(gold - predicted)
    result: dict[str, Any] = {"gold": len(gold), "matched": tp, "recall": _ratio(tp, len(gold))}
    if closed:
        fp = len(predicted - gold)
        result.update(
            predicted=len(predicted), false_positives=fp, false_negatives=fn,
            precision=_ratio(tp, tp + fp), f1=_ratio(2 * tp, 2 * tp + fp + fn),
        )
    else:
        result.update(precision=None, f1=None, false_positives=None)
    return result


def _keys(event: dict[str, Any], document_id: str) -> dict[str, set[tuple[Any, ...]]]:
    trigger = tuple(event["trigger"])
    prefix = (document_id, *trigger)
    subject = event["subject"]
    obj = event["object"]
    arguments = {
        (*prefix, role, *span)
        for role, span in (("subject", subject), ("object", obj))
        if span is not None
    }
    triples = {
        (*prefix, event["relation"], *subject, *obj)
    } if subject is not None and obj is not None else set()
    return {
        "triggers": {prefix},
        "relations": {(*prefix, event["relation"])},
        "participants": arguments,
        "relation_tuples": triples,
    }


def _gold_keys(event: dict[str, Any], document_id: str) -> dict[str, set[tuple[Any, ...]]]:
    trigger = event["trigger"]
    prefix = (document_id, trigger["start"], trigger["end"])
    subjects = [p for p in event["participants"] if p["role"] == "subject"]
    objects = [p for p in event["participants"] if p["role"] == "object"]
    arguments = {
        (*prefix, p["role"], p["mention"]["start"], p["mention"]["end"])
        for p in event["participants"]
    }
    triples = {
        (*prefix, event["relation"], s["mention"]["start"], s["mention"]["end"],
         o["mention"]["start"], o["mention"]["end"])
        for s in subjects for o in objects
    }
    return {
        "triggers": {prefix},
        "relations": {(*prefix, event["relation"])},
        "participants": arguments,
        "relation_tuples": triples,
    }


def evaluate(gold: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Score strict source-offset matches; selective regions contribute recall only."""
    sources = {d["document_id"]: d for d in documents}
    categories = ("triggers", "relations", "participants", "relation_tuples")
    gold_all = {name: set() for name in categories}
    pred_all = {name: set() for name in categories}
    gold_closed = {name: set() for name in categories}
    pred_closed = {name: set() for name in categories}
    temporal_gold: set[tuple[Any, ...]] = set()
    temporal_pred: set[tuple[Any, ...]] = set()
    normalized_matches = 0
    normalized_gold = 0
    temporal_by_kind: dict[str, Counter[str]] = {}
    timestamps: Counter[str] = Counter()
    diagnostics: Counter[str] = Counter()
    evidence_covered = 0
    per_document = []
    with TemporaryDirectory(prefix="document-gold-v2-") as temp:
        for index, annotation in enumerate(gold["documents"]):
            doc_id = annotation["document_id"]
            document = sources[doc_id]
            raw = document["raw_text"]
            regions = annotation["annotation_regions"]
            closed = [r for r in regions if r["completeness"] == "exhaustive"]
            path = Path(temp) / f"document-{index}.txt"
            predictions, issues = extract_predictions(document, path)
            diagnostics.update(issues)
            predictions = [
                p for p in predictions if any(_within(p["trigger"], r) for r in regions)
            ]
            selected_events = annotation["events"]
            doc_gold = {name: set() for name in categories}
            doc_pred = {name: set() for name in categories}
            for event in selected_events:
                keys = _gold_keys(event, doc_id)
                for name in categories:
                    gold_all[name].update(keys[name])
                    doc_gold[name].update(keys[name])
                    if any(_within((event["trigger"]["start"], event["trigger"]["end"]), r) for r in closed):
                        gold_closed[name].update(keys[name])
                if any(
                    p["trigger"] == (event["trigger"]["start"], event["trigger"]["end"])
                    and p["sentence"][0] <= event["event_span"]["start"]
                    and event["event_span"]["end"] <= p["sentence"][1]
                    for p in predictions
                ):
                    evidence_covered += 1
            for prediction in predictions:
                keys = _keys(prediction, doc_id)
                for name in categories:
                    pred_all[name].update(keys[name])
                    doc_pred[name].update(keys[name])
                    if any(_within(prediction["trigger"], r) for r in closed):
                        pred_closed[name].update(keys[name])
            expression_result = extract_temporal_expressions(raw, anchor_date=document["publication_date"])
            predicted_times = {
                (item["start"], item["end"]): item["timestamp"]["date"]
                for item in expression_result["expressions"]
            }
            for time in annotation["temporal_expressions"]:
                key = (doc_id, time["start"], time["end"])
                temporal_gold.add(key)
                predicted_date = predicted_times.get((time["start"], time["end"]))
                if predicted_date is not None:
                    temporal_pred.add(key)
                kind_counts = temporal_by_kind.setdefault(time["kind"], Counter())
                kind_counts["gold"] += 1
                kind_counts["matched_span"] += predicted_date is not None
                if time["value"] is not None:
                    normalized_gold += 1
                    normalized_matches += predicted_date == time["value"]
                    kind_counts["normalizable"] += 1
                    kind_counts["matched_span_and_value"] += predicted_date == time["value"]
            records, _ = extract_source_records(
                [ExtractionSource(path, source_type="extracted_text", anchor_date=document["publication_date"],
                                  original_source_id=doc_id)], catalog={},
            )
            for record in records:
                locator = record["provenance"]["locator"]
                match = re.fullmatch(r"paragraph:(\d+)/sentence:(\d+)(?:/event:\d+)?", locator)
                if not match:
                    raise ValueError("unexpected graph source locator")
                sentence = _sentence_locations(document)[(int(match[1]), int(match[2]))]
                if any(sentence[0] < region["end"] and sentence[1] > region["start"] for region in regions):
                    timestamps[record["timestamp"]["kind"]] += 1
            per_document.append({
                "document_id": doc_id, "source_host": annotation["source_host"],
                "collection_id": annotation["collection_id"],
                "metrics": {name: _metric(doc_gold[name], doc_pred[name], False) for name in categories},
            })

    def grouped(field: str) -> dict[str, Any]:
        labels = {item[field] for item in gold["documents"]}
        result = {}
        for label in sorted(labels):
            doc_ids = {item["document_id"] for item in gold["documents"] if item[field] == label}
            result[label] = {
                name: _metric(
                    {key for key in gold_all[name] if key[0] in doc_ids},
                    {key for key in pred_all[name] if key[0] in doc_ids},
                    False,
                )
                for name in categories
            }
        return result

    return {
        "all_annotated_regions_recall_only": {
            name: _metric(gold_all[name], pred_all[name], False) for name in categories
        },
        "closed_world_regions": {
            name: _metric(gold_closed[name], pred_closed[name], True) for name in categories
        },
        "per_document": per_document,
        "by_collection": grouped("collection_id"),
        "by_source_type": grouped("source_type"),
        "by_source_host": grouped("source_host"),
        "temporal_expression_span_recall": _metric(temporal_gold, temporal_pred, False),
        "temporal_normalization": {
            "eligible_gold_expressions": normalized_gold, "matched_span_and_value": normalized_matches,
            "recall": _ratio(normalized_matches, normalized_gold),
        },
        "temporal_by_kind": {
            kind: {
                "gold": counts["gold"],
                "matched_span": counts["matched_span"],
                "span_recall": _ratio(counts["matched_span"], counts["gold"]),
                "normalizable": counts["normalizable"],
                "matched_span_and_value": counts["matched_span_and_value"],
                "normalization_recall": _ratio(counts["matched_span_and_value"], counts["normalizable"]),
            }
            for kind, counts in sorted(temporal_by_kind.items())
        },
        "evidence_sentence_contains_gold_event_span": {
            "matched": evidence_covered, "gold_events": len(gold_all["triggers"]),
            "recall": _ratio(evidence_covered, len(gold_all["triggers"])),
        },
        "graph_extraction_timestamp_kinds_in_regions": dict(timestamps),
        "prediction_diagnostics": dict(diagnostics),
    }


def evaluate_document_qa(
    root: Path, gold: dict[str, Any], documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run separately labeled extracted-graph and oracle QA on the same documents."""
    import torch

    from src.evaluation.document_reasoning_experiments import evaluate_source_retrieval
    from src.evaluation.oracle_candidate_experiment import evaluate_oracle_candidates
    from src.training.train_document_oracle import load_document_oracle

    doc_ids = {item["document_id"] for item in gold["documents"]}
    selected_documents = [document for document in documents if document["document_id"] in doc_ids]
    qa_path = root / "data" / "raw" / "data_collection" / "development" / "development_qa.json"
    qa_records = json.loads(qa_path.read_text(encoding="utf-8"))
    selected_qa = [qa for qa in qa_records if qa["document_id"] in doc_ids]
    if not selected_qa or any(qa.get("collection") != "development" for qa in selected_qa):
        raise ValueError("expected development QA for gold documents")
    checkpoint = root / "outputs" / "experiments" / "document_oracle" / "document_oracle.pt"
    torch.set_num_threads(2)
    runtime = load_document_oracle(checkpoint)
    extracted, _ = evaluate_source_retrieval(root, selected_qa, selected_documents, runtime)
    oracle, _ = evaluate_oracle_candidates(selected_qa, runtime)
    return {
        "scope": (
            "The same v2 documents, but independent document-QA questions and reference facts; "
            "these QA labels are not the v2 event annotations."
        ),
        "qa_input_sha256": hashlib.sha256(qa_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "extracted_graph_end_to_end": extracted,
        "oracle_reference_facts_without_retrieval": oracle,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--gold", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        "gold": args.gold or root / "data" / "annotations" / "document_event_gold_v2.json",
        "training_documents": root / "data" / "raw" / "data_collection" / "training" / "training_collection.json",
        "development_documents": root / "data" / "raw" / "data_collection" / "development" / "development_collection.json",
    }
    inputs = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    warnings = validate_v2(inputs["gold"], inputs["training_documents"], inputs["development_documents"])
    report = {
        "schema_version": 1,
        "benchmark_id": inputs["gold"]["benchmark_id"],
        "scope": "Development-only, rule-based extraction baseline; sealed holdout not read.",
        "annotation_status": inputs["gold"]["annotation_status"],
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "python_version": platform.python_version(),
        "experiment_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "relation_mapping": RELATIONS,
        "validation_warnings": warnings,
        "limitations": [
            "Gold review status is reported from the input; closed-world scores depend on its asserted completeness and inventory.",
            "Selective regions are recall-only; unknown or unmapped relation outputs are excluded from precision.",
            "Trigger and participant matches use exact half-open source offsets; ambiguous recovered offsets are excluded and counted.",
            "The provide-to-provide_update mapping is lexical and can overgeneralize; evaluate endpoints separately.",
            "Relation-tuple scores require a trigger, canonical relation, and both exact endpoint mentions; coreference is not resolved.",
            "Temporal expression precision is unavailable because temporal annotation completeness is not independently specified.",
            "Evidence coverage means the emitted sentence fully contains the annotated event span; it is not semantic entailment.",
            "Timestamp-kind counts include graph extraction records and inverse records, not unique events.",
            "Split checks detect exact identity, URL, and text-hash overlap, not near-duplicates.",
            "Gold-linked QA uses pre-existing QA reference annotations, not the event gold; graph and oracle QA results are not directly matched-evidence comparisons.",
        ],
        "baseline": evaluate(inputs["gold"], inputs["development_documents"]),
        "not_run": {
            "dependency_and_trained_event_extractors": "No dependency parser or trained event extractor is installed in the project environment.",
            "hybrid_extractor": "No independent hybrid event extractor was supplied.",
            "complete_event_tuple_and_status": "The baseline does not emit event status, polarity, or reliably aligned event-time attachments.",
            "relation_direction_accuracy": "Direction accuracy conditional on identified endpoints is unavailable without an unambiguous aligned endpoint pair.",
            "interval_and_relative_attachment": "The graph uses point dates and the baseline does not expose aligned event-time attachments.",
            "improved_post_extraction_comparison": "No improved extraction graph was supplied; no improved end-to-end comparison was run.",
        },
    }
    report["document_qa_diagnostic"] = evaluate_document_qa(
        root, inputs["gold"], inputs["development_documents"],
    )
    output = args.output or root / "outputs" / "experiments" / "document_gold_v2" / "report.json"
    _atomic_write(output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "recall": report["baseline"]["all_annotated_regions_recall_only"]}, indent=2))


if __name__ == "__main__":
    main()
