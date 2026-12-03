"""Deterministic entity linkage with source mention provenance."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.ingestion.source_adapters import SOURCE_TYPES


_GENERATED_ID_PREFIX = "entity:mention:"


def _normalized_name(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _build_alias_index(
    catalog: Mapping[str, Sequence[str]],
) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for entity_id, names in catalog.items():
        if (
            not isinstance(entity_id, str)
            or not entity_id.strip()
            or entity_id != entity_id.strip()
            or entity_id.startswith(_GENERATED_ID_PREFIX)
        ):
            raise ValueError(f"invalid canonical entity ID {entity_id!r}")
        if isinstance(names, str) or not isinstance(names, Sequence) or not names:
            raise ValueError(f"{entity_id!r} requires a non-empty sequence of aliases")
        for name in names:
            if not isinstance(name, str) or not _normalized_name(name):
                raise ValueError(f"{entity_id!r} contains an invalid alias")
            index[_normalized_name(name)].add(entity_id)
    return index


def resolve_entity_mentions(
    mentions: Sequence[Mapping[str, Any]],
    *,
    catalog: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Link event mentions using an explicit alias catalog and stable fallback IDs.

    Ambiguous aliases remain unresolved. Unknown names share an ID when their
    normalized spelling matches. Input mention order is preserved in links.
    """
    aliases = _build_alias_index(catalog)
    links = []
    linked_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mention in mentions:
        if not isinstance(mention, Mapping):
            raise ValueError("entity mention must be a mapping")
        text = mention.get("text")
        role = mention.get("role")
        provenance = mention.get("provenance")
        if not isinstance(text, str) or not (normalized := _normalized_name(text)):
            raise ValueError("entity mention text must be nonblank")
        if role not in ("subject", "object"):
            raise ValueError("entity mention role must be subject or object")
        if not isinstance(provenance, Mapping) or any(
            not isinstance(provenance.get(field), str) or not provenance[field].strip()
            for field in ("source_id", "source_type", "locator")
        ):
            raise ValueError("entity mention requires source_id, source_type, and locator")
        if provenance["source_type"] not in SOURCE_TYPES:
            raise ValueError("invalid entity mention source_type")

        candidates = sorted(aliases.get(normalized, ()))
        link = {
            "text": text,
            "role": role,
            "provenance": dict(provenance),
            "entity_id": None,
            "status": "ambiguous",
        }
        if len(candidates) > 1:
            link["candidate_entity_ids"] = candidates
        else:
            if candidates:
                entity_id = candidates[0]
                status = "catalog_match"
            else:
                digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                entity_id = f"{_GENERATED_ID_PREFIX}{digest}"
                status = "generated_id"
            link["entity_id"] = entity_id
            link["status"] = status
            linked_by_entity[entity_id].append(link)
        links.append(link)

    entities = [
        {"entity_id": entity_id, "mentions": entity_links}
        for entity_id, entity_links in sorted(linked_by_entity.items())
    ]
    return {
        "links": links,
        "entities": entities,
        "duplicate_mentions_merged": sum(len(entity["mentions"]) - 1 for entity in entities),
    }


def evaluate_entity_resolution(gold_path: str | Path) -> dict[str, Any]:
    """Compare predicted IDs and abstentions to hand-labeled decisions."""
    fixture = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    result = resolve_entity_mentions(fixture["mentions"], catalog=fixture["catalog"])
    misses = []
    for mention, link in zip(fixture["mentions"], result["links"], strict=True):
        expected = mention["expected_entity_id"]
        if link["entity_id"] != expected:
            misses.append({
                "text": link["text"],
                "provenance": link["provenance"],
                "expected_entity_id": expected,
                "predicted_entity_id": link["entity_id"],
            })
    count = len(result["links"])
    correct = count - len(misses)
    return {
        "decision_accuracy": correct / count if count else 0.0,
        "correct_decisions": correct,
        "labeled_mentions": count,
        "status_counts": dict(Counter(link["status"] for link in result["links"])),
        "duplicate_mentions_merged": result["duplicate_mentions_merged"],
        "mismatches": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 9 entity resolution.")
    parser.add_argument("gold", type=Path, help="Path to the gold entity linkage fixture")
    args = parser.parse_args()
    print(json.dumps(evaluate_entity_resolution(args.gold), indent=2))


if __name__ == "__main__":
    main()
