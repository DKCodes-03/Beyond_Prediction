"""Build canonical point-dated graphs from Phase 9 source extraction."""

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id, fact_signature, normalize_date
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.entity_resolution import resolve_entity_mentions
from src.ingestion.preprocess import preprocess_facts
from src.ingestion.relation_extraction import extract_canonical_events
from src.ingestion.temporal_extraction import extract_temporal_expressions


@dataclass(frozen=True)
class ExtractionSource:
    path: str | Path
    source_type: str | None = None
    anchor_date: str | None = None
    original_source_id: str | None = None
    source_name: str | None = None


@dataclass
class ExtractedGraph:
    graph: TemporalGraph
    evidence_by_fact_id: dict[str, list[dict[str, Any]]]
    failures: list[dict[str, Any]]


def build_graph_from_sources(
    sources: Sequence[ExtractionSource],
    *,
    catalog: Mapping[str, Sequence[str]],
) -> ExtractedGraph:
    """Build a temporal graph and retain every contributing extraction record."""
    records, failures = extract_source_records(sources, catalog=catalog)
    return build_graph_from_extraction_records(records, failures=failures)


def extract_source_records(
    sources: Sequence[ExtractionSource],
    *,
    catalog: Mapping[str, Sequence[str]],
    allow_generated_entities: bool = True,
    event_extractor: Callable[[ExtractionSource], dict[str, list[dict[str, Any]]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve source event candidates into point-dated extraction records."""
    dated_events = []
    failures = []
    for source in sources:
        if source.anchor_date is not None:
            normalize_date(source.anchor_date, "anchor_date")
        report = (
            event_extractor(source)
            if event_extractor is not None
            else extract_canonical_events(
                source.path,
                source_type=source.source_type,
                original_source_id=source.original_source_id,
                source_name=source.source_name,
            )
        )
        failures.extend(
            {
                "source_id": str(source.path),
                "source_name": source.source_name,
                "source_type": source.source_type,
                "stage": "event",
                **failure,
            }
            for failure in report["failures"]
        )
        for event in report["events"]:
            timestamp, reason = _event_timestamp(
                event, source.anchor_date or event.get("source_anchor_date"),
            )
            if reason is not None:
                failures.append({
                    **event["provenance"], "stage": "timestamp", "reason": reason,
                })
                continue
            dated_events.append((event, timestamp))

    mentions = [
        {
            "text": event[role]["text"],
            "role": role,
            "provenance": event["provenance"],
        }
        for event, _ in dated_events
        for role in ("subject", "object")
    ]
    links = resolve_entity_mentions(mentions, catalog=catalog)["links"]
    records = []
    for (event, timestamp), subject, object_link in zip(
        dated_events, links[::2], links[1::2], strict=True
    ):
        provenance = event["provenance"]
        ambiguous = {
            link["role"]: link["candidate_entity_ids"]
            for link in (subject, object_link)
            if link["status"] == "ambiguous"
        }
        if ambiguous:
            failures.append({
                **provenance,
                "stage": "entity_resolution",
                "reason": "ambiguous_entity",
                "candidate_entity_ids": ambiguous,
            })
            continue
        if not allow_generated_entities:
            uncataloged = [
                link["role"] for link in (subject, object_link)
                if link["status"] == "generated_id"
            ]
            if uncataloged:
                failures.append({
                    **provenance, "stage": "entity_resolution",
                    "reason": "uncataloged_entity", "roles": uncataloged,
                })
                continue
        resolution_scores = (
            subject["status"], object_link["status"]
        )
        if all(status == "catalog_match" for status in resolution_scores):
            confidence = 1.0
        elif all(status == "generated_id" for status in resolution_scores):
            confidence = 0.75
        else:
            confidence = 0.875
        records.append({
            "schema_version": 1,
            "subject": {"text": subject["text"], "entity_id": subject["entity_id"]},
            "relation": event["relation"],
            "object": {"text": object_link["text"], "entity_id": object_link["entity_id"]},
            "timestamp": timestamp,
            "provenance": provenance,
            "confidence": confidence,
        })
    return records, failures


def build_graph_from_extraction_records(
    records: Sequence[dict[str, Any]],
    *,
    failures: Sequence[dict[str, Any]] = (),
) -> ExtractedGraph:
    """Project resolved extraction records onto canonical facts and index evidence."""
    raw_facts = []
    evidence_by_signature = defaultdict(list)
    for record in records:
        provenance = record["provenance"]
        source_key = json.dumps(
            [provenance["source_id"], provenance["locator"]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        raw_fact = {
            "subject_id": canonical_id(record["subject"]["entity_id"], "subject_id"),
            "relation_id": canonical_id(record["relation"]["relation_id"], "relation_id"),
            "object_id": canonical_id(record["object"]["entity_id"], "object_id"),
            "timestamp": normalize_date(record["timestamp"]["date"]),
            "source_id": f"extraction:{source_key}",
        }
        raw_facts.append(raw_fact)
        evidence_by_signature[fact_signature(raw_fact)].append(record)

    facts = preprocess_facts(raw_facts)
    graph = build_temporal_graph(facts)
    evidence_by_fact_id = {
        fact["fact_id"]: evidence_by_signature[fact_signature(fact)]
        for fact in facts
    }
    return ExtractedGraph(graph, evidence_by_fact_id, list(failures))


def _event_timestamp(
    event: Mapping[str, Any], anchor_date: str | None
) -> tuple[dict[str, Any] | None, str | None]:
    if "end_timestamp_text" in event:
        return None, "unsupported_interval"
    text = event.get("timestamp_text")
    if not text:
        if anchor_date is not None:
            return {
                "text": anchor_date,
                "kind": "document_anchor",
                "date": normalize_date(anchor_date, "anchor_date"),
                "anchor_date": anchor_date,
            }, None
        return None, "missing_timestamp"
    report = extract_temporal_expressions(text, anchor_date=anchor_date)
    entries = report["expressions"]
    if len(entries) + len(report["failures"]) > 1:
        return None, "multiple_temporal_expressions"
    if report["failures"]:
        return None, report["failures"][0]["reason"]
    if not entries:
        return None, "unsupported_timestamp"
    entry = entries[0]
    prefix = text[:entry["start"]].strip().casefold()
    if prefix not in {"", "on", "at", "in"} or text[entry["end"]:].strip():
        return None, "unsupported_timestamp"
    return entry["timestamp"], None
