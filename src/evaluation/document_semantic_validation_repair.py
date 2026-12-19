"""E20: rescore E17 and test source-grounded tuple repairs on development data."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.evaluation.document_semantic_experiments import OUTPUT, _date, _read, _write, load_development
from src.evaluation.document_semantic_followup import score_events
from src.ingestion.semantic_document_graph import _CONFIRM_VOTE, _DATE


def repair_tuple(prediction: dict[str, Any], document: dict[str, Any], nlp: Any) -> dict[str, Any]:
    """Add narrowly supported arguments and temporal roles, without using labels."""
    row = deepcopy(prediction)
    evidence = row["evidence"]
    text = evidence["text"]
    start = evidence["start"]
    if document["raw_text"][start:evidence["end"]] != text:
        raise ValueError(f"{document['document_id']}: invalid prediction evidence")

    if row["relation"] == "vote_to_confirm":
        match = _CONFIRM_VOTE.fullmatch(text)
        if match:
            actor_start, actor_end = match.span("actor")
            parsed = nlp(match.group("actor"))
            if any(entity.label_ == "ORG" for entity in parsed.ents):
                row["roles"].append({
                    "role": "subject", "type": "organization",
                    "start": start + actor_start, "end": start + actor_end,
                })

    if row["relation"] == "release" and row["status"] == "completed" and row["polarity"] == "positive":
        trigger = row["trigger_start"] - start
        prefix = text[:trigger]
        if re.search(r"\btoday\s*$", prefix, re.IGNORECASE):
            date = _date(document["publication_date"])
            if date is None:
                raise ValueError(f"{document['document_id']}: invalid publication date")
            cue = re.search(r"\btoday\s*$", prefix, re.IGNORECASE)
            assert cue is not None
            row["times"].append({
                "role": "event_time", "value": date,
                "source": "publication_date_resolved_today",
                "start": start + cue.start(), "end": start + cue.start() + len("today"),
            })
        reference = re.search(rf"\bestimates\b[^.]*?\bas of\s+(?P<date>{_DATE})", text, re.IGNORECASE)
        if reference:
            date = _date(reference.group("date"))
            if date is not None:
                row["times"].append({
                    "role": "data_reference_time", "value": date,
                    "source": "estimates_as_of",
                    "start": start + reference.start("date"), "end": start + reference.end("date"),
                })
    row["method"] = f"{row['method']}+e20_tuple_repair"
    return row


def run_e20() -> None:
    from src.evaluation.document_dependency_ablations import load_parser

    documents, _, gold, hashes = load_development()
    previous, previous_hash = _read(OUTPUT / "e17_report.json")
    if previous["experiment"] != "E17" or previous["input_sha256"] != hashes:
        raise ValueError("E17 predictions do not match current development inputs")
    by_id = {document["document_id"]: document for document in documents}
    nlp = load_parser()
    baseline = previous["predictions"]["punctuation_planned_and_negation"]
    repaired = [repair_tuple(row, by_id[row["document_id"]], nlp) for row in baseline]
    report = {
        "experiment": "E20",
        "schema_version": 1,
        "input_sha256": hashes,
        "e17_report_sha256": previous_hash,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scorer_sha256": hashlib.sha256(
            (Path(__file__).parent / "document_semantic_followup.py").read_bytes()
        ).hexdigest(),
        "parser": {"name": nlp.meta["name"], "version": nlp.meta["version"]},
        "variants": {
            "e17_rescored": score_events(baseline, gold),
            "tuple_repair": score_events(repaired, gold),
        },
        "predictions": {"e17_rescored": baseline, "tuple_repair": repaired},
        "holdout_accessed": False,
        "limitations": [
            "Development-only exploratory repairs; the same reviewed examples informed rule design.",
            "Mention and complete-tuple true positives are separately one-to-one matched. The historical E17 report used mention true positives alongside tuple false positives.",
            "Precision covers only exhaustively annotated regions and measures exact complete tuples, not false-event precision.",
            "Today is resolved against document publication date; estimates-as-of identifies a data-reference time, not an event time.",
            "Inherited E17 rules are narrow: quotation, modality, and negation are not independently validated; planned and negative events can remain incomplete.",
            "The review status of event gold is recorded in its metadata; independent reviewer identity is not established.",
        ],
    }
    _write("e20_report.json", report)
    print(json.dumps({
        name: {key: metrics[key] for key in (
            "matched_events", "complete_tuples", "semantic_true_positives",
            "semantic_false_positives", "semantic_precision",
        )}
        for name, metrics in report["variants"].items()
    }, indent=2))


if __name__ == "__main__":
    run_e20()
