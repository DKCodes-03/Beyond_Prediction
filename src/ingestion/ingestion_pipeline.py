"""Run configurable source extraction and temporal graph construction."""

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from src.graph.graph_utils import normalize_date
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import (
    ExtractionSource,
    build_graph_from_extraction_records,
    extract_source_records,
)
from src.ingestion.source_adapters import SOURCE_TYPES, resolve_source_type


_LOGGER = logging.getLogger(__name__)
_CONFIG_FIELDS = {
    "schema_version", "sources", "entity_catalog", "default_anchor_date",
    "allow_generated_entities", "on_failure", "stop_after",
}


def _validation_type(source_type: str) -> str:
    if source_type == "news":
        return "news_article_v1_schema"
    if source_type in ("json", "csv"):
        return "structured_record_shape"
    return "source_adapter_read"


def _check_fields(value: Any, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - fields
    if unknown:
        raise ValueError(f"{label} has unknown fields: {sorted(unknown)!r}")
    return value


def run_ingestion_config(
    config_path: str | Path,
    *,
    document_lifecycle: Any | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Run the versioned configuration and retain a structured failure ledger."""
    return ingest_sources(
        config_path,
        document_lifecycle=document_lifecycle,
        session_id=session_id,
    )[0]


def _register_ingested_graph(
    *,
    document_lifecycle: Any,
    session_id: str,
    sources: Sequence[ExtractionSource],
    source_reports: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    graph: TemporalGraph,
    config_sha256: str,
) -> dict[str, Any]:
    """Persist source artifacts and immediately register the constructed graph."""
    if not session_id.strip():
        raise ValueError("session_id must be a non-empty string")

    report_by_path = {
        str(report["path"]): dict(report)
        for report in source_reports
        if isinstance(report, Mapping) and isinstance(report.get("path"), str)
    }
    document_ids: list[str] = []
    document_by_source: dict[str, str] = {}

    for source in sources:
        source_path = str(source.path)
        path = Path(source.path)
        if not path.is_file():
            raise ValueError(f"ingestion source is missing: {source_path}")
        report = report_by_path.get(source_path, {})
        document = document_lifecycle.persist_document(
            session_id,
            path.read_bytes(),
            filename=(
                report.get("source_name")
                or source.source_name
                or path.name
            ),
            media_type=(
                report.get("resolved_source_type")
                or report.get("source_type")
                or source.source_type
                or "application/octet-stream"
            ),
            provenance={
                "source_id": source_path,
                "source_name": report.get("source_name") or source.source_name,
                "source_type": report.get("resolved_source_type") or report.get("source_type"),
                "original_source_id": source.original_source_id,
                "config_sha256": config_sha256,
            },
        )
        document_id = document["document_id"]
        document_by_source[source_path] = document_id
        document_ids.append(document_id)

    records_by_source: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        provenance = record.get("provenance")
        source_id = provenance.get("source_id") if isinstance(provenance, Mapping) else None
        if isinstance(source_id, str):
            records_by_source.setdefault(source_id, []).append(dict(record))

    for source_id, source_records in records_by_source.items():
        document_id = document_by_source.get(source_id)
        if document_id is None:
            continue
        document_lifecycle.persist_extraction(
            session_id,
            document_id,
            source_records,
            version=config_sha256[:20],
            provenance={
                "builder": "ingestion_pipeline",
                "config_sha256": config_sha256,
                "source_id": source_id,
            },
        )

    graph_id = f"graph-{config_sha256[:20]}"
    return document_lifecycle.register_graph(
        session_id,
        graph,
        document_ids=document_ids,
        graph_id=graph_id,
        version=config_sha256[:20],
        provenance={
            "builder": "ingestion_pipeline",
            "config_sha256": config_sha256,
            "source_count": len(sources),
        },
        schema="document_derived_temporal_graph",
        compatibility={
            "status": "compatible",
            "reasoner": "document_derived_temporal_reasoning",
        },
    )


def ingest_sources(
    config_path: str | Path,
    *,
    stage_scope: Callable[[str], AbstractContextManager[Any]] | None = None,
    document_lifecycle: Any | None = None,
    session_id: str | None = None,
) -> tuple[dict[str, Any], TemporalGraph | None]:
    """Return the ingestion report and the in-memory graph when requested."""
    scope = stage_scope or nullcontext
    config_file = Path(config_path)
    config_bytes = config_file.read_bytes()
    config = _check_fields(json.loads(config_bytes), _CONFIG_FIELDS, "ingestion config")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("expected ingestion config schema_version 1")
    stop_after = config.get("stop_after", "graph")
    on_failure = config.get("on_failure", "continue")
    if stop_after not in ("extraction", "graph"):
        raise ValueError("stop_after must be extraction or graph")
    if on_failure not in ("continue", "fail"):
        raise ValueError("on_failure must be continue or fail")
    generated = config.get("allow_generated_entities", True)
    if type(generated) is not bool:
        raise ValueError("allow_generated_entities must be a boolean")
    catalog = config.get("entity_catalog", {})
    if not isinstance(catalog, Mapping):
        raise ValueError("entity_catalog must map canonical IDs to alias arrays")
    anchor = config.get("default_anchor_date")
    if anchor is not None:
        normalize_date(anchor, "default_anchor_date")
    source_values = config.get("sources")
    if not isinstance(source_values, list) or not source_values:
        raise ValueError("sources must be a non-empty array")
    sources = []
    for index, value in enumerate(source_values):
        label = f"sources[{index}]"
        item = _check_fields(
            value,
            {"path", "source_type", "anchor_date", "original_source_id", "source_name"},
            label,
        )
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{label}.path must be nonblank")
        kind = item.get("source_type")
        if kind is not None and (not isinstance(kind, str) or kind not in SOURCE_TYPES):
            raise ValueError(f"{label}.source_type is unsupported")
        source_anchor = item.get("anchor_date", anchor)
        if source_anchor is not None:
            normalize_date(source_anchor, f"{label}.anchor_date")
        origin = item.get("original_source_id")
        if origin is not None and (not isinstance(origin, str) or not origin.strip()):
            raise ValueError(f"{label}.original_source_id must be nonblank")
        source_name = item.get("source_name")
        if source_name is not None and (
            not isinstance(source_name, str) or not source_name.strip()
        ):
            raise ValueError(f"{label}.source_name must be nonblank")
        sources.append(ExtractionSource(
            config_file.parent / path,
            kind,
            source_anchor,
            origin.strip() if origin is not None else None,
            source_name.strip() if source_name is not None else None,
        ))

    with scope("extraction"):
        records, failures = extract_source_records(
            sources, catalog=catalog, allow_generated_entities=generated,
        )
    for failure in failures:
        _LOGGER.warning(
            "ingestion_failure source=%r stage=%s locator=%r reason=%s",
            failure["source_id"], failure["stage"], failure["locator"], failure["reason"],
        )
    failure_counts = Counter(f"{entry['stage']}:{entry['reason']}" for entry in failures)
    source_reports = []
    for source in sources:
        try:
            resolved_type = resolve_source_type(Path(source.path), source.source_type)
        except ValueError:
            resolved_type = source.source_type or "unknown"
        validation_errors = [
            {
                "locator": failure.get("locator"),
                "reason": failure.get("reason"),
                "detail": failure.get("detail"),
            }
            for failure in failures
            if failure.get("source_id") == str(source.path)
            and failure.get("stage") == "event"
            and failure.get("reason") == "source_error"
        ]
        source_reports.append({
            "path": str(source.path),
            "source_name": source.source_name or Path(source.path).name,
            "source_type": resolved_type,
            "requested_source_type": source.source_type,
            "anchor_date": source.anchor_date,
            "original_source_id": source.original_source_id,
            "validation": {
                "status": "failed" if validation_errors else "passed",
                "type": _validation_type(resolved_type),
                "errors": validation_errors,
            },
        })
    result = {
        "schema_version": 1,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "settings": {
            "stop_after": stop_after, "on_failure": on_failure, "allow_generated_entities": generated,
        },
        "sources": source_reports,
        "completed_stage": "extraction",
        "accepted_extraction_records": len(records),
        "failure_counts": dict(failure_counts),
        "failures": failures,
        "extraction_records": records,
        "stages": {
            "extraction": {
                "status": "complete_with_failures" if failures else "complete",
                "accepted_records": len(records),
                "failure_count": len(failures),
                "completed": True,
            },
            "temporal_normalization": {
                "status": "complete_with_failures" if failures else "complete",
                "completed": True,
                "failure_count": sum(
                    1 for failure in failures if failure.get("stage") == "timestamp"
                ),
            },
            "graph_construction": {
                "status": "pending",
                "completed": False,
            },
        },
    }
    if not records or (failures and on_failure == "fail"):
        reason = "no_accepted_records" if not records else "record_failures"
        _LOGGER.error("ingestion_stopped reason=%s", reason)
        result.update(status="failed", failure_reason=reason)
        return result, None

    result["status"] = "complete_with_failures" if failures else "complete"
    if stop_after == "graph":
        with scope("graph_construction"):
            graph = build_graph_from_extraction_records(records, failures=failures)
        facts = graph.graph.facts
        timestamps = [fact["timestamp"] for fact in facts]
        node_ids = {
            fact["subject_id"]
            for fact in facts
        } | {
            fact["object_id"]
            for fact in facts
        }
        evidence_by_fact_id = graph.evidence_by_fact_id
        node_labels: dict[str, str] = {}
        for fact in facts:
            evidence = evidence_by_fact_id.get(fact["fact_id"], [])
            for record in evidence:
                subject = record.get("subject", {})
                object_record = record.get("object", {})
                if isinstance(subject, Mapping):
                    subject_id = subject.get("entity_id")
                    subject_text = subject.get("text")
                    if subject_id is not None and isinstance(subject_text, str):
                        node_labels[str(subject_id)] = subject_text
                if isinstance(object_record, Mapping):
                    object_id = object_record.get("entity_id")
                    object_text = object_record.get("text")
                    if object_id is not None and isinstance(object_text, str):
                        node_labels[str(object_id)] = object_text
        nodes = [
            {"id": node_id, "label": node_labels.get(node_id, node_id)}
            for node_id in sorted(node_ids)
        ]
        edges = []
        for fact in facts:
            evidence = evidence_by_fact_id.get(fact["fact_id"], [])
            confidences = [
                record.get("confidence")
                for record in evidence
                if isinstance(record.get("confidence"), (int, float))
            ]
            provenance = [
                record.get("provenance")
                for record in evidence
                if isinstance(record.get("provenance"), Mapping)
            ]
            edges.append({
                "id": fact["fact_id"],
                "fact_id": fact["fact_id"],
                "source": fact["subject_id"],
                "target": fact["object_id"],
                "subject_id": fact["subject_id"],
                "object_id": fact["object_id"],
                "relation": fact["relation_id"],
                "relation_id": fact["relation_id"],
                "timestamp": fact["timestamp"],
                "source_id": fact["source_id"],
                "confidence": max(confidences) if confidences else None,
                "provenance": provenance,
            })
        duplicate_count = sum(
            max(0, len(evidence_by_fact_id.get(fact["fact_id"], [])) - 1)
            for fact in facts
        )
        temporal_coverage = {
            "start": min(timestamps) if timestamps else None,
            "end": max(timestamps) if timestamps else None,
        }
        graph_statistics = {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "temporal_coverage": temporal_coverage,
            "duplicate_resolution": {
                "accepted_records": len(records),
                "resolved_facts": len(facts),
                "duplicate_count": duplicate_count,
            },
        }
        result.update(
            completed_stage="graph",
            fact_count=graph.graph.fact_count,
            facts=facts,
            evidence_by_fact_id=evidence_by_fact_id,
            node_count=len(nodes),
            edge_count=len(edges),
            temporal_coverage=temporal_coverage,
            duplicate_resolution=graph_statistics["duplicate_resolution"],
            graph_visualization={
                "nodes": nodes,
                "edges": edges,
                "statistics": graph_statistics,
            },
        )
        result["stages"]["graph_construction"] = {
            "status": "complete_with_failures" if failures else "complete",
            "completed": True,
            "fact_count": graph.graph.fact_count,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "temporal_coverage": temporal_coverage,
            "duplicate_count": duplicate_count,
            "duplicate_resolution": graph_statistics["duplicate_resolution"],
        }
        if document_lifecycle is not None or session_id is not None:
            if document_lifecycle is None or session_id is None:
                raise ValueError("document_lifecycle and session_id must be provided together")
            registration = _register_ingested_graph(
                document_lifecycle=document_lifecycle,
                session_id=session_id,
                sources=sources,
                source_reports=result["sources"],
                records=records,
                graph=graph.graph,
                config_sha256=result["config_sha256"],
            )
            result["active_session_id"] = session_id
            result["active_graph_registration"] = registration
        return result, graph.graph
    return result, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 11 ingestion pipeline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    result = run_ingestion_config(args.config)
    protected = {args.config.resolve(), *(Path(source["path"]).resolve() for source in result["sources"])}
    if args.output.resolve() in protected:
        parser.error("output must differ from the config and source paths")
    _atomic_write(args.output, json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
