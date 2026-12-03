"""Build the versioned Task 97 extraction quality report."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.ingestion.artifact_store import _atomic_write
from src.ingestion.entity_extraction import evaluate_entity_extraction
from src.ingestion.entity_resolution import evaluate_entity_resolution
from src.ingestion.extracted_graph import ExtractionSource, build_graph_from_sources
from src.ingestion.relation_extraction import evaluate_relation_extraction
from src.ingestion.temporal_extraction import evaluate_temporal_extraction


_EVALUATORS = {
    "entities": evaluate_entity_extraction,
    "relations": evaluate_relation_extraction,
    "timestamps": evaluate_temporal_extraction,
    "entity_resolution": evaluate_entity_resolution,
}


def _confidence_distribution(scores: list[float | None]) -> dict[str, Any]:
    scored = [score for score in scores if score is not None]
    bins = {"[0,0.25)": 0, "[0.25,0.5)": 0, "[0.5,0.75)": 0, "[0.75,1]": 0}
    labels = tuple(bins)
    for score in scored:
        if isinstance(score, bool) or not 0 <= score <= 1:
            raise ValueError(f"confidence score outside [0, 1]: {score!r}")
        bins[labels[min(int(score * 4), 3)]] += 1
    return {
        "scored_records": len(scored),
        "unscored_records": len(scores) - len(scored),
        "mean_score": sum(scored) / len(scored) if scored else None,
        "bins": bins,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_extraction_quality_report(manifest_path: str | Path) -> dict[str, Any]:
    """Evaluate labeled fixtures and measure accepted source-to-graph records."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("expected extraction quality manifest schema_version 1")
    gold_paths = {
        name: path.parent / manifest["gold"][name] for name in _EVALUATORS
    }
    sources = [
        ExtractionSource(
            path.parent / item["path"],
            source_type=item.get("source_type"),
            anchor_date=item.get("anchor_date"),
        )
        for item in manifest["graph_sources"]
    ]
    inputs = {path, *gold_paths.values(), *(Path(source.path) for source in sources)}
    for kind in ("entities", "relations"):
        gold_path = gold_paths[kind]
        cases = json.loads(gold_path.read_text(encoding="utf-8"))
        inputs.update(gold_path.parent / case["path"] for case in cases)

    metrics = {
        name: evaluator(gold_paths[name]) for name, evaluator in _EVALUATORS.items()
    }
    graph_result = build_graph_from_sources(sources, catalog=manifest["entity_catalog"])
    evidence = [
        record
        for records in graph_result.evidence_by_fact_id.values()
        for record in records
    ]
    accepted = len(evidence)
    unique = graph_result.graph.fact_count
    duplicates = accepted - unique
    failures = graph_result.failures
    failure_counts = Counter(f"{entry['stage']}:{entry['reason']}" for entry in failures)
    return {
        "schema_version": 1,
        "report": "task97_extraction_quality",
        "input_sha256": {file.as_posix(): _sha256(file) for file in sorted(inputs)},
        "metrics": metrics,
        "graph_extraction": {
            "accepted_extraction_records": accepted,
            "unique_graph_facts": unique,
            "duplicate_extraction_records": duplicates,
            "duplicate_rate": duplicates / accepted if accepted else None,
            "confidence_distribution": _confidence_distribution(
                [record["confidence"] for record in evidence]
            ),
            "failure_counts": dict(failure_counts),
            "failures": failures,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Task 97 extraction quality report.")
    parser.add_argument("manifest", type=Path, help="Versioned input fixture manifest")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON report")
    args = parser.parse_args()
    report = build_extraction_quality_report(args.manifest)
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
