"""Map source event wording to the bounded Phase 9 relation inventory."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.ingestion.entity_extraction import _ROLES, _mention_text
from src.ingestion.source_adapters import SOURCE_ERRORS, iter_source_records


_RELATION_ALIASES = {
    "met": ("meet", "met", "met with"),
    "visited": ("visit", "visited"),
    "contacted": ("contact", "contacted", "called"),
    "cooperated_with": ("cooperate with", "cooperated with"),
}
_CANONICAL_RELATIONS = {
    wording: relation_id
    for relation_id, aliases in _RELATION_ALIASES.items()
    for wording in (relation_id, *aliases)
}
_RELATION_FIELDS = ("relation", "predicate", "relation_id", "predicate_id", "edge")
_TIMESTAMP_FIELDS = ("timestamp", "date", "time", "start_time")


def canonical_relation_id(text: str) -> str | None:
    """Return a known canonical relation ID for relation wording."""
    if not isinstance(text, str) or not text.strip():
        return None
    return _CANONICAL_RELATIONS.get(" ".join(text.casefold().split()))


def extract_canonical_events(
    path: str | Path, *,
    source_type: str | None = None,
    original_source_id: str | None = None,
    source_name: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return directed event candidates with a canonical relation and source locator."""
    source = Path(path)
    events = []
    failures = []
    try:
        for item in iter_source_records(
            source,
            source_type=source_type,
            original_source_id=original_source_id,
            source_name=source_name,
        ):
            locator, record = item.provenance["locator"], item.fields
            if record is None:
                failures.append({"locator": locator, "reason": "unsupported_event_record"})
                continue
            text = _mention_text(record, _RELATION_FIELDS)
            if text is None:
                failures.append({"locator": locator, "reason": "missing_relation"})
                continue
            relation_id = canonical_relation_id(text)
            if (
                relation_id is None
                and item.provenance["source_type"]
                in {"document", "news", "extracted_text", "pdf"}
                and isinstance(record.get("relation_id"), str)
            ):
                relation_id = record["relation_id"]
            if relation_id is None:
                failures.append({
                    "locator": locator, "reason": "unsupported_relation", "text": text,
                })
                continue
            subject = _mention_text(record, _ROLES["subject"])
            object_text = _mention_text(record, _ROLES["object"])
            if subject is None or object_text is None:
                failures.append({"locator": locator, "reason": "missing_event_endpoint"})
                continue
            event = {
                "subject": {"text": subject},
                "relation": {"text": text, "relation_id": relation_id},
                "object": {"text": object_text},
                "provenance": item.provenance,
            }
            if item.anchor_date is not None:
                event["source_anchor_date"] = item.anchor_date
            if timestamp := _mention_text(record, _TIMESTAMP_FIELDS):
                event["timestamp_text"] = timestamp
            if endpoint := _mention_text(record, ("end_time", "end_date")):
                event["end_timestamp_text"] = endpoint
            events.append(event)
            inverse_relation_id = (
                record.get("inverse_relation_id")
                if item.provenance["source_type"]
                in {"document", "news", "extracted_text", "pdf"}
                else None
            )
            if isinstance(inverse_relation_id, str) and inverse_relation_id.strip():
                inverse = dict(event)
                inverse["subject"], inverse["object"] = event["object"], event["subject"]
                inverse["relation"] = {
                    "text": f"{text} by",
                    "relation_id": inverse_relation_id,
                }
                events.append(inverse)
    except SOURCE_ERRORS as exc:
        failures.append({"locator": "source", "reason": "source_error", "detail": str(exc)})
    return {"events": events, "failures": failures}


def evaluate_relation_extraction(gold_path: str | Path) -> dict[str, Any]:
    """Score exact source-locator and canonical-relation pairs."""
    manifest = Path(gold_path)
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    tp = fp = fn = 0
    failure_counts: Counter[str] = Counter()
    sources = []
    for case in cases:
        result = extract_canonical_events(manifest.parent / case["path"])
        predicted = {
            (event["provenance"]["locator"], event["relation"]["relation_id"])
            for event in result["events"]
        }
        expected = {tuple(pair) for pair in case["relations"]}
        extras = sorted(predicted - expected)
        misses = sorted(expected - predicted)
        tp += len(predicted & expected)
        fp += len(extras)
        fn += len(misses)
        failure_counts.update(failure["reason"] for failure in result["failures"])
        sources.append({
            "path": case["path"], "false_positives": extras, "false_negatives": misses,
            "failures": result["failures"],
        })
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "failure_counts": dict(failure_counts), "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 9 relation extraction.")
    parser.add_argument("gold", type=Path, help="Path to the gold relation manifest")
    args = parser.parse_args()
    print(json.dumps(evaluate_relation_extraction(args.gold), indent=2))


if __name__ == "__main__":
    main()
