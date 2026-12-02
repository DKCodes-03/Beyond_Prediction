"""Run configurable source extraction and temporal graph construction."""

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping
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
from src.ingestion.source_adapters import SOURCE_TYPES


_LOGGER = logging.getLogger(__name__)
_CONFIG_FIELDS = {
    "schema_version", "sources", "entity_catalog", "default_anchor_date",
    "allow_generated_entities", "on_failure", "stop_after",
}


def _check_fields(value: Any, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - fields
    if unknown:
        raise ValueError(f"{label} has unknown fields: {sorted(unknown)!r}")
    return value


def run_ingestion_config(config_path: str | Path) -> dict[str, Any]:
    """Run the versioned configuration and retain a structured failure ledger."""
    return ingest_sources(config_path)[0]


def ingest_sources(
    config_path: str | Path,
    *,
    stage_scope: Callable[[str], AbstractContextManager[Any]] | None = None,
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
        item = _check_fields(value, {"path", "source_type", "anchor_date", "original_source_id"}, label)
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
        sources.append(ExtractionSource(
            config_file.parent / path, kind, source_anchor, origin.strip() if origin is not None else None,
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
    result = {
        "schema_version": 1,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "settings": {
            "stop_after": stop_after, "on_failure": on_failure, "allow_generated_entities": generated,
        },
        "sources": [
            {
                "path": str(source.path),
                "source_type": source.source_type,
                "anchor_date": source.anchor_date,
                "original_source_id": source.original_source_id,
            }
            for source in sources
        ],
        "completed_stage": "extraction",
        "accepted_extraction_records": len(records),
        "failure_counts": dict(failure_counts),
        "failures": failures,
        "extraction_records": records,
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
        result.update(
            completed_stage="graph",
            fact_count=graph.graph.fact_count,
            facts=graph.graph.facts,
            evidence_by_fact_id=graph.evidence_by_fact_id,
        )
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
