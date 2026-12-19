"""Validate the source-linked development event annotation pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.evaluation.document_extraction_baseline import validate_partitions


def _span(span: dict[str, Any], text: str, label: str) -> tuple[int, int]:
    start, end = span.get("start"), span.get("end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"{label}: invalid source span")
    return start, end


def _inside(span: tuple[int, int], regions: list[tuple[int, int]]) -> bool:
    return any(start <= span[0] and span[1] <= end for start, end in regions)


def _validate_time_value(value: Any, precision: str, label: str) -> None:
    if precision == "year":
        valid = isinstance(value, str) and bool(re.fullmatch(r"[0-9]{4}", value)) and value != "0000"
    elif precision == "month":
        valid = isinstance(value, str) and bool(re.fullmatch(r"[0-9]{4}-[0-9]{2}", value))
        if valid:
            try:
                date.fromisoformat(f"{value}-01")
            except ValueError:
                valid = False
    elif precision == "day":
        valid = isinstance(value, str) and bool(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value))
        if valid:
            try:
                date.fromisoformat(value)
            except ValueError:
                valid = False
    else:
        valid = False
    if not valid:
        raise ValueError(f"{label}: invalid normalized time")


def validate_gold(
    gold: dict[str, Any],
    training: list[dict[str, Any]],
    development: list[dict[str, Any]],
) -> dict[str, int]:
    """Validate identities, source spans, evidence, and cross-document separation."""
    validate_partitions(training, development)
    if gold.get("schema_version") != 1 or gold.get("partition") != "development":
        raise ValueError("expected version 1 development annotations")
    if gold.get("annotation_status") != "assistant_draft_not_independently_reviewed":
        raise ValueError("unexpected annotation review status")
    inventory = gold.get("relation_inventory")
    annotations = gold.get("documents")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("relation inventory must be nonempty")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("gold documents must be nonempty")
    sources = {document["document_id"]: document for document in development}
    seen_documents: set[str] = set()
    counts = {"documents": 0, "events": 0, "temporal_expressions": 0}
    for annotation in annotations:
        document_id = annotation["document_id"]
        if document_id in seen_documents or document_id not in sources:
            raise ValueError(f"duplicate or unknown development document {document_id}")
        seen_documents.add(document_id)
        document = sources[document_id]
        text = document["raw_text"]
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != document["sha256_raw_text"] or digest != annotation["raw_text_sha256"]:
            raise ValueError(f"{document_id}: source text hash mismatch")
        if (
            annotation["collection_id"] != document["collection_id"]
            or annotation["publication_date"] != document["publication_date"]
            or annotation["source_type"] != "extracted_text"
            or annotation["source_host"] != urlsplit(document["source_uri"]).hostname
        ):
            raise ValueError(f"{document_id}: source metadata mismatch")
        regions: dict[str, tuple[int, int]] = {}
        for region in annotation["annotation_regions"]:
            region_id = region["id"]
            if region_id in regions:
                raise ValueError(f"{document_id}: duplicate region {region_id}")
            regions[region_id] = _span(region, text, region_id)
        if not regions:
            raise ValueError(f"{document_id}: no annotation regions")
        times: dict[str, dict[str, Any]] = {}
        for time in annotation["temporal_expressions"]:
            time_id = time["id"]
            if time_id in times:
                raise ValueError(f"{document_id}: duplicate temporal expression {time_id}")
            span = _span(time, text, time_id)
            if not _inside(span, list(regions.values())):
                raise ValueError(f"{document_id}: temporal expression outside annotation regions")
            if time["kind"] not in {"explicit", "relative", "interval", "deadline", "reference_date", "publication_date"}:
                raise ValueError(f"{document_id}: unknown temporal expression kind")
            if time["basis"] not in {"explicit", "publication_date_anchor", "publication_year_inference", "underspecified"}:
                raise ValueError(f"{document_id}: unknown temporal basis")
            if (time["value"] is None) != (time["basis"] == "underspecified"):
                raise ValueError(f"{document_id}: unresolved time must be underspecified")
            if time["kind"] == "interval":
                value = time["value"]
                if not isinstance(value, dict) or not value.get("start") or not value.get("end") or value["start"] > value["end"]:
                    raise ValueError(f"{document_id}: invalid interval")
                _validate_time_value(value["start"], time["precision"], time_id)
                _validate_time_value(value["end"], time["precision"], time_id)
            elif time["value"] is not None:
                _validate_time_value(time["value"], time["precision"], time_id)
            elif time["precision"] != "unresolved":
                raise ValueError(f"{document_id}: unresolved time has invalid precision")
            times[time_id] = time
        event_ids: set[str] = set()
        for event in annotation["events"]:
            event_id = event["id"]
            if event_id in event_ids:
                raise ValueError(f"{document_id}: duplicate event {event_id}")
            event_ids.add(event_id)
            if event["relation"] not in inventory or event["status"] not in {"planned", "completed", "negated"}:
                raise ValueError(f"{event_id}: invalid relation or event status")
            evidence_ids = event["evidence_regions"]
            if not evidence_ids or len(set(evidence_ids)) != len(evidence_ids) or any(region not in regions for region in evidence_ids):
                raise ValueError(f"{event_id}: missing or invalid evidence regions")
            evidence = [regions[region] for region in evidence_ids]
            trigger = event["trigger"]
            start, end = _span(trigger, text, event_id)
            if not _inside((start, end), evidence) or text[start:end] != trigger["surface"]:
                raise ValueError(f"{event_id}: trigger does not match source evidence")
            participants = event["participants"]
            if not participants or {participant["role"] for participant in participants} != {"subject", "object"}:
                raise ValueError(f"{event_id}: subject and object participants are required")
            for participant in participants:
                if not isinstance(participant["entity"], str) or not participant["entity"].strip():
                    raise ValueError(f"{event_id}: participant entity is required")
                for field in ("mention", "antecedent"):
                    if field in participant and not _inside(_span(participant[field], text, event_id), evidence):
                        raise ValueError(f"{event_id}: participant {field} outside evidence")
                if "mention" not in participant:
                    raise ValueError(f"{event_id}: participant mention is required")
            for attachment in event["time_attachments"]:
                time = times.get(attachment["expression_id"])
                if time is None or not _inside(_span(time, text, event_id), evidence):
                    raise ValueError(f"{event_id}: temporal attachment outside evidence")
                role = attachment["role"]
                if role not in {"event_time", "deadline", "data_reference_time"}:
                    raise ValueError(f"{event_id}: invalid temporal attachment role")
                if time["kind"] == "publication_date" or (
                    time["kind"] == "reference_date" and role != "data_reference_time"
                ):
                    raise ValueError(f"{event_id}: non-event date attached as event time")
            counts["events"] += 1
        counts["temporal_expressions"] += len(times)
        counts["documents"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--gold", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    gold_path = args.gold or root / "data" / "annotations" / "document_event_gold_v1.json"
    training_path = root / "data" / "raw" / "data_collection" / "training" / "training_collection.json"
    development_path = root / "data" / "raw" / "data_collection" / "development" / "development_collection.json"
    gold, training, development = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in (gold_path, training_path, development_path)
    )
    print(json.dumps(validate_gold(gold, training, development), indent=2))


if __name__ == "__main__":
    main()
