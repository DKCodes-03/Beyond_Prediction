"""Extract source-grounded subject and object mentions for Phase 9."""

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path

from src.ingestion.source_adapters import SOURCE_ERRORS, iter_source_records


_LOGGER = logging.getLogger(__name__)
_ROLES = {
    "subject": ("subject", "subject_id", "head", "source"),
    "object": ("object", "object_id", "tail", "target"),
}
def extract_entity_mentions(
    path: str | Path, *, source_type: str | None = None, original_source_id: str | None = None
) -> dict:
    """Return mentions and logged failures without requiring valid dates.

    Structured records use subject and object fields. Document rules operate on
    text and Word paragraphs, and recognize a small set of English event clauses.
    """
    source = Path(path)
    mentions = []
    failures = []

    def fail(locator: str, reason: str) -> None:
        failures.append({"locator": locator, "reason": reason})
        _LOGGER.warning("%s %s: %s", source, locator, reason)

    try:
        for item in iter_source_records(source, source_type=source_type, original_source_id=original_source_id):
            locator, record = item.provenance["locator"], item.fields
            if record is None:
                fail(locator, "unsupported event wording or record format")
                continue
            for role, fields in _ROLES.items():
                text = _mention_text(record, fields)
                if text is None:
                    fail(locator, f"missing or invalid {role} mention")
                    continue
                mentions.append({
                    "role": role,
                    "text": text,
                    "provenance": dict(item.provenance),
                })
    except SOURCE_ERRORS as exc:
        fail("source", str(exc))
    return {"mentions": mentions, "failures": failures}


def _mention_text(record: Mapping[str, object], fields: tuple[str, ...]) -> str | None:
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if type(value) is int:
            return str(value)
    return None


def evaluate_entity_extraction(gold_path: str | Path) -> dict:
    """Score exact source-location, role, and text matches against labeled mentions."""
    gold_file = Path(gold_path)
    cases = json.loads(gold_file.read_text(encoding="utf-8"))
    counts = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    reports = []
    for case in cases:
        result = extract_entity_mentions(gold_file.parent / case["path"])
        predicted = {
            (mention["provenance"]["locator"], mention["role"], mention["text"])
            for mention in result["mentions"]
        }
        gold = {tuple(mention) for mention in case["mentions"]}
        correct, extra, missing = predicted & gold, predicted - gold, gold - predicted
        counts["true_positives"] += len(correct)
        counts["false_positives"] += len(extra)
        counts["false_negatives"] += len(missing)
        reports.append({
            "path": case["path"],
            "false_positives": sorted(extra),
            "false_negatives": sorted(missing),
            "failures": result["failures"],
        })
    tp, fp, fn = (counts[key] for key in ("true_positives", "false_positives", "false_negatives"))
    return {
        **counts,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "sources": reports,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 9 entity extraction.")
    parser.add_argument("gold", type=Path, help="Path to the gold mention manifest")
    args = parser.parse_args()
    print(json.dumps(evaluate_entity_extraction(args.gold), indent=2))


if __name__ == "__main__":
    main()
