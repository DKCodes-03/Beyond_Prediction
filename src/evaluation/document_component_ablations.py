"""Development-only trigger, participant, relation, and temporal ablations."""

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

from src.evaluation.document_gold_v2_experiments import (
    RELATIONS,
    _gold_keys,
    _keys,
    _metric,
    _ratio,
    _sentence_locations,
    _unique_location,
    _within,
    extract_predictions,
    validate_v2,
)
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.source_adapters import (
    _DOCUMENT_EVENT_VERB,
    extract_document_entity_spans,
    iter_source_records,
)
from src.ingestion.temporal_extraction import extract_temporal_expressions


EXPANDED_RELATIONS = {
    **RELATIONS,
    "announce": "release", "announced": "release", "announces": "release",
    "issue": "release", "issued": "release", "issues": "release",
    "publish": "release", "published": "release", "publishes": "release",
    "return": "return", "returned": "return", "returns": "return",
    "send": "send", "sent": "send", "sends": "send",
    "nominate": "nominate", "nominated": "nominate", "nominates": "nominate",
    "testify": "testify", "testified": "testify", "testifies": "testify",
    "retire": "retire", "retired": "retire", "retires": "retire",
    "serve": "serve_as", "served": "serve_as", "serves": "serve_as",
}


def baseline_triggers(document: dict[str, Any], path: Path) -> list[tuple[int, int]]:
    """Locate triggers emitted by the existing adapter, before relation mapping."""
    raw = document["raw_text"]
    path.write_text(raw, encoding="utf-8")
    locations = _sentence_locations(document)
    triggers = set()
    for record in iter_source_records(
        path, source_type="extracted_text", original_source_id=document["document_id"],
    ):
        if record.fields is None or not isinstance(record.fields.get("relation"), str):
            continue
        locator = re.fullmatch(r"paragraph:(\d+)/sentence:(\d+)(?:/event:\d+)?", record.provenance["locator"])
        if locator is None:
            raise ValueError(f"unexpected source locator: {record.provenance['locator']}")
        start, end = locations[(int(locator[1]), int(locator[2]))]
        wording = record.fields["relation"].split()[-1]
        span = _unique_location(raw[start:end].rstrip(".!?"), wording, start)
        if span is not None:
            triggers.add(span)
    return sorted(triggers)


def expanded_relation_predictions(document: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    """Run the same adapter with a larger, explicitly enumerated lexical map."""
    baseline, _ = extract_predictions(document, path)
    raw = document["raw_text"]
    locations = _sentence_locations(document)
    for record in iter_source_records(
        path, source_type="extracted_text", original_source_id=document["document_id"],
    ):
        fields = record.fields
        if fields is None or not isinstance(fields.get("relation"), str):
            continue
        wording = fields["relation"].casefold()
        if wording in RELATIONS or wording not in EXPANDED_RELATIONS:
            continue
        locator = re.fullmatch(r"paragraph:(\d+)/sentence:(\d+)(?:/event:\d+)?", record.provenance["locator"])
        if locator is None:
            raise ValueError(f"unexpected source locator: {record.provenance['locator']}")
        start, end = locations[(int(locator[1]), int(locator[2]))]
        sentence = raw[start:end].rstrip(".!?")
        trigger = _unique_location(sentence, wording.split()[-1], start)
        if trigger is None:
            continue
        arguments = {
            role: _unique_location(sentence, fields[role], start)
            if isinstance(fields.get(role), str) and fields[role] else None
            for role in ("subject", "object")
        }
        baseline.append({
            "trigger": trigger, "relation": EXPANDED_RELATIONS[wording],
            **arguments, "sentence": (start, end),
        })
    return baseline


def multiple_triggers(document: dict[str, Any], baseline: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Retain baseline triggers and continue the existing generic verb scan."""
    raw = document["raw_text"]
    triggers = set(baseline)
    for start, end in _sentence_locations(document).values():
        sentence = raw[start:end].rstrip(".!?")
        entities = extract_document_entity_spans(sentence)
        for match in _DOCUMENT_EVENT_VERB.finditer(sentence):
            if not any(entity[2] <= match.start() for entity in entities):
                continue
            if not any(entity[1] >= match.end() for entity in entities):
                continue
            word = re.search(r"\S+$", match.group("verb"))
            if word is None:
                raise ValueError("empty trigger match")
            triggers.add((start + match.start("verb") + word.start(), start + match.end("verb")))
    return sorted(triggers)


_RELATIVE = re.compile(r"\b(?:next year|(?:in\s+)?the coming months)\b", re.IGNORECASE)
_DEADLINE = re.compile(r"\bby\s+([12][0-9]{3})\b", re.IGNORECASE)
_INTERVAL = re.compile(
    r"\b(?:from\s+([12][0-9]{3})\s+to\s+([12][0-9]{3})|"
    r"([12][0-9]{3})\s*[-\u2013]\s*([12][0-9]{3}))\b",
    re.IGNORECASE,
)


def temporal_predictions(document: dict[str, Any], level: int) -> list[dict[str, Any]]:
    """Add relative dates, deadlines, and intervals cumulatively."""
    text = document["raw_text"]
    anchor = document["publication_date"]
    result = extract_temporal_expressions(text, anchor_date=anchor)
    predictions = [
        {"span": (item["start"], item["end"]), "value": item["timestamp"]["date"]}
        for item in result["expressions"]
    ]
    if level >= 1:
        for match in _RELATIVE.finditer(text):
            value = str(int(anchor[:4]) + 1) if match.group().casefold() == "next year" else None
            predictions.append({"span": match.span(), "value": value})
    if level >= 2:
        predictions.extend(
            {"span": match.span(), "value": match.group(1)}
            for match in _DEADLINE.finditer(text)
        )
    if level >= 3:
        for match in _INTERVAL.finditer(text):
            start, end = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
            if start <= end:
                predictions.append({"span": match.span(), "value": {"start": start, "end": end}})
    return predictions


def temporal_attachments(
    document: dict[str, Any], triggers: list[tuple[int, int]], times: list[dict[str, Any]],
) -> set[tuple[int, int, int, int, str]]:
    """Attach each expression to its nearest preceding trigger in the sentence."""
    raw = document["raw_text"]
    attached = set()
    for sentence_start, sentence_end in _sentence_locations(document).values():
        sentence_triggers = [t for t in triggers if sentence_start <= t[0] and t[1] <= sentence_end]
        for item in times:
            start, end = item["span"]
            if not sentence_start <= start < end <= sentence_end or not sentence_triggers:
                continue
            preceding = [t for t in sentence_triggers if t[1] <= start]
            trigger = max(preceding, key=lambda t: t[1]) if preceding else min(sentence_triggers, key=lambda t: t[0])
            prefix = raw[max(sentence_start, start - 8):start].casefold()
            role = (
                "deadline" if raw[start:end].casefold().startswith("by ")
                else "data_reference_time" if re.search(r"\bas of\s*$", prefix)
                else "event_time"
            )
            attached.add((*trigger, start, end, role))
    return attached


def run_ablation(gold: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    sources = {item["document_id"]: item for item in documents}
    trigger_gold: dict[str, set[tuple[Any, ...]]] = {}
    trigger_closed: dict[str, set[tuple[Any, ...]]] = {}
    trigger_predictions: dict[str, dict[str, set[tuple[Any, ...]]]] = {}
    relation_gold = {scope: {key: set() for key in ("relations", "participants", "relation_tuples")}
                     for scope in ("all", "closed")}
    relation_pred = {
        variant: {scope: {key: set() for key in ("relations", "participants", "relation_tuples")}
                  for scope in ("all", "closed")}
        for variant in ("current", "lexical_expansion")
    }
    temporal_counts: dict[str, dict[str, Counter[str]]] = {
        name: {} for name in ("current", "relative", "deadlines", "intervals")
    }
    with TemporaryDirectory(prefix="document-component-ablations-") as temp:
        for index, annotation in enumerate(gold["documents"]):
            doc_id = annotation["document_id"]
            document = sources[doc_id]
            regions = annotation["annotation_regions"]
            closed = [region for region in regions if region["completeness"] == "exhaustive"]
            expected = {(doc_id, e["trigger"]["start"], e["trigger"]["end"]) for e in annotation["events"]}
            trigger_gold[doc_id] = expected
            trigger_closed[doc_id] = {key for key in expected if any(_within(key[1:], r) for r in closed)}
            baseline = baseline_triggers(document, Path(temp) / f"{index}.txt")
            multi = multiple_triggers(document, baseline)
            path = Path(temp) / f"{index}.txt"
            base_events, _ = extract_predictions(document, path)
            expanded_events = expanded_relation_predictions(document, path)
            for event in annotation["events"]:
                keys = _gold_keys(event, doc_id)
                trigger = (event["trigger"]["start"], event["trigger"]["end"])
                for category in relation_gold["all"]:
                    relation_gold["all"][category].update(keys[category])
                    if any(_within(trigger, region) for region in closed):
                        relation_gold["closed"][category].update(keys[category])
            for variant, events in (("current", base_events), ("lexical_expansion", expanded_events)):
                for event in events:
                    if not any(_within(event["trigger"], region) for region in regions):
                        continue
                    keys = _keys(event, doc_id)
                    for category in relation_gold["all"]:
                        relation_pred[variant]["all"][category].update(keys[category])
                        if any(_within(event["trigger"], region) for region in closed):
                            relation_pred[variant]["closed"][category].update(keys[category])
            trigger_predictions[doc_id] = {}
            for name, spans in (("baseline", baseline), ("multiple", multi)):
                trigger_predictions[doc_id][name] = {
                    (doc_id, *span) for span in spans if any(_within(span, r) for r in regions)
                }
            times_by_id = {item["id"]: item for item in annotation["temporal_expressions"]}
            for level, name in enumerate(temporal_counts):
                predicted = temporal_predictions(document, level)
                by_span = {item["span"]: item["value"] for item in predicted}
                attachments = temporal_attachments(document, baseline, predicted)
                for time in annotation["temporal_expressions"]:
                    counts = temporal_counts[name].setdefault(time["kind"], Counter())
                    span = (time["start"], time["end"])
                    counts["gold"] += 1
                    counts["span_matched"] += span in by_span
                    if time["value"] is not None:
                        counts["normalizable"] += 1
                        counts["normalized"] += span in by_span and by_span[span] == time["value"]
                for event in annotation["events"]:
                    trigger = (event["trigger"]["start"], event["trigger"]["end"])
                    for attachment in event["time_attachments"]:
                        time = times_by_id[attachment["expression_id"]]
                        counts = temporal_counts[name].setdefault(time["kind"], Counter())
                        counts["attachments"] += 1
                        counts["attached"] += (*trigger, time["start"], time["end"], attachment["role"]) in attachments

    trigger_results = {}
    for name in ("baseline", "multiple"):
        by_source = {}
        for host in sorted({item["source_host"] for item in gold["documents"]}):
            ids = [item["document_id"] for item in gold["documents"] if item["source_host"] == host]
            expected = set().union(*(trigger_gold[doc_id] for doc_id in ids))
            closed_gold = set().union(*(trigger_closed[doc_id] for doc_id in ids))
            predicted = set().union(*(trigger_predictions[doc_id][name] for doc_id in ids))
            closed_predicted = {
                key for key in predicted
                if any(
                    _within(key[1:], region)
                    for item in gold["documents"] if item["document_id"] == key[0]
                    for region in item["annotation_regions"] if region["completeness"] == "exhaustive"
                )
            }
            by_source[host] = {
                "all_annotated_recall": _metric(expected, predicted, False),
                "exhaustive_regions": _metric(closed_gold, closed_predicted, True),
            }
        trigger_results[name] = by_source
    temporal_results = {}
    for name, kinds in temporal_counts.items():
        total: Counter[str] = Counter()
        for counts in kinds.values():
            total.update(counts)
        temporal_results[name] = {
            kind: {
                **{key: counts[key] for key in (
                    "gold", "span_matched", "normalizable", "normalized", "attachments", "attached",
                )},
                "span_recall": _ratio(counts["span_matched"], counts["gold"]),
                "normalization_recall": _ratio(counts["normalized"], counts["normalizable"]),
                "attachment_recall": _ratio(counts["attached"], counts["attachments"]),
            }
            for kind, counts in [("overall", total), *sorted(kinds.items())]
        }
    relation_results = {}
    for variant, scopes in relation_pred.items():
        relation_results[variant] = {
            scope: {
                category: _metric(relation_gold[scope][category], predictions, scope == "closed")
                for category, predictions in categories.items()
            }
            for scope, categories in scopes.items()
        }
    participant_results = {}
    for role in ("subject", "object"):
        expected = {key for key in relation_gold["all"]["participants"] if key[3] == role}
        predicted = {key for key in relation_pred["current"]["all"]["participants"] if key[3] == role}
        participant_results[role] = _metric(expected, predicted, False)
    participant_results["argument_f1_exhaustive_regions"] = relation_results["current"]["closed"]["participants"]
    return {
        "E1": trigger_results, "E2_A": participant_results,
        "E3": relation_results, "E5": temporal_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        "gold": root / "data" / "annotations" / "document_event_gold_v2.json",
        "training": root / "data" / "raw" / "data_collection" / "training" / "training_collection.json",
        "development": root / "data" / "raw" / "data_collection" / "development" / "development_collection.json",
    }
    inputs = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    warnings = validate_v2(inputs["gold"], inputs["training"], inputs["development"])
    report = {
        "benchmark_id": inputs["gold"]["benchmark_id"],
        "annotation_status": inputs["gold"]["annotation_status"],
        "scope": "Development only; no holdout data read.",
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "expanded_relation_mapping": EXPANDED_RELATIONS,
        "python_version": platform.python_version(),
        "validation_warnings": warnings,
        "limitations": [
            "Gold review status is reported from the input; precision is meaningful only in declared exhaustive regions.",
            "E1 scores triggers before relation mapping; ambiguous baseline trigger offsets are excluded.",
            "E1 multiple retains the baseline and scans all fixed-list verbs with entity-like spans on both sides.",
            "E5 current already includes day-relative expressions such as today.",
            "E5 attachment uses baseline triggers and a nearest-trigger heuristic; it is not the existing graph attachment implementation.",
            "E5 normalized recall requires exact offsets and values, excluding underspecified values.",
            "E2-A and E3 score the existing relation-filtered adapter; unmapped predictions are not counted as false positives.",
            "E3 lexical mappings such as announce to release can overgeneralize and are not dependency patterns.",
        ],
        "results": run_ablation(inputs["gold"], inputs["development"]),
        "not_run": {
            "E1-B/C": "Dependency-trigger variants are not implemented in this study.",
            "E2-B/C, E3-C, E4": "See the separate document_dependency_ablations report.",
            "E6": "Not implemented in this partial study; no results are inferred.",
        },
    }
    output = args.output or root / "outputs" / "experiments" / "document_component_ablations" / "report.json"
    _atomic_write(output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
