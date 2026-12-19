"""Development-only dependency trigger, argument, and coreference experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from spacy.language import Language
from spacy.tokens import Doc, Token

from src.evaluation.document_component_ablations import baseline_triggers
from src.evaluation.document_dependency_ablations import (
    MODEL, _normalized, _trigger_token, dependency_arguments, dependency_relation,
    load_parser, resolve_mention,
)
from src.evaluation.document_gold_v2_experiments import (
    _metric, _sentence_locations, _within, validate_v2,
)
from src.ingestion.artifact_store import _atomic_write


NOMINALS = {"nomination", "confirmation", "testimony", "retirement", "update", "release", "publication"}
VERB_DEPS = {"ROOT", "conj", "acl", "relcl", "xcomp", "ccomp", "advcl"}


def discover_triggers(doc: Doc, *, nominal: bool) -> set[tuple[int, int]]:
    """Propose predicate verbs and, optionally, named nominal event types."""
    spans = set()
    for token in doc:
        if token.pos_ == "VERB" and token.dep_ in VERB_DEPS:
            spans.add((token.idx, token.idx + len(token)))
        elif nominal and token.pos_ in {"NOUN", "PROPN"} and token.lemma_.casefold() in NOMINALS:
            start = token.idx
            if token.lemma_.casefold() == "release":
                compounds = [child for child in token.children if child.dep_ == "compound" and child.text.casefold() == "news"]
                if compounds:
                    start = compounds[0].idx
            spans.add((start, token.idx + len(token)))
    return spans


def filtered_arguments(token: Token) -> dict[str, set[tuple[int, int]]]:
    """Keep syntactically supported endpoints and reject temporal or numeric entities."""
    arguments = dependency_arguments(token, passive=True)
    rejected_types = {"DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"}
    allowed_prepositions = {"by", "of", "for", "to", "before", "as", "on", "about"}
    filtered = {"subject": set(), "object": set()}
    for role, spans in arguments.items():
        for start, end in spans:
            span = token.doc.char_span(start, end, alignment_mode="strict")
            if span is None or any(ent.label_ in rejected_types and ent.start_char <= start and end <= ent.end_char for ent in token.doc.ents):
                continue
            root = span.root
            if root.pos_ not in {"NOUN", "PROPN", "PRON"}:
                continue
            if root.dep_ in {"pobj", "obj"} and root.head.pos_ == "ADP":
                if root.head.lemma_.casefold() not in allowed_prepositions:
                    continue
                if role == "subject" and root.head.lemma_.casefold() != "by":
                    continue
            filtered[role].add((start, end))
    return filtered


def _scopes(annotation: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    regions = annotation["annotation_regions"]
    return {
        "all": regions,
        "exhaustive_regions": [r for r in regions if r["completeness"] == "exhaustive"],
        "selective_regions": [r for r in regions if r["completeness"] == "selective_inventory_only"],
    }


def evaluate(gold: dict[str, Any], documents: list[dict[str, Any]], nlp: Language) -> dict[str, Any]:
    sources = {d["document_id"]: d for d in documents}
    annotations = gold["documents"]
    triggers: dict[str, dict[str, set[tuple[int, int]]]] = {}
    parsed: dict[str, Doc] = {}
    with TemporaryDirectory(prefix="trigger-followup-") as temp:
        for index, annotation in enumerate(annotations):
            doc_id = annotation["document_id"]
            document = sources[doc_id]
            doc = nlp(document["raw_text"])
            parsed[doc_id] = doc
            triggers[doc_id] = {
                "baseline": set(baseline_triggers(document, Path(temp) / f"{index}.txt")),
                "dependency": discover_triggers(doc, nominal=False),
                "dependency_nominal": discover_triggers(doc, nominal=True),
            }

    variants = ("baseline", "dependency", "dependency_nominal")
    trigger_results = {}
    for variant in variants:
        grouped: dict[str, dict[str, set[tuple[Any, ...]]]] = {}
        per_document = []
        span_gold: set[tuple[Any, ...]] = set()
        span_pred: set[tuple[Any, ...]] = set()
        for annotation in annotations:
            doc_id = annotation["document_id"]
            selected = triggers[doc_id][variant]
            events = annotation["events"]
            locations = _sentence_locations(sources[doc_id])
            expected = {(doc_id, e["trigger"]["start"], e["trigger"]["end"]) for e in events}
            actual = {(doc_id, *t) for t in selected}
            for name, regions in _scopes(annotation).items():
                bucket = grouped.setdefault(name, {"gold": set(), "predicted": set()})
                bucket["gold"].update(k for k in expected if any(_within(k[1:], r) for r in regions))
                bucket["predicted"].update(k for k in actual if any(_within(k[1:], r) for r in regions))
            label = annotation["source_host"]
            bucket = grouped.setdefault(label, {"gold": set(), "predicted": set()})
            bucket["gold"].update(expected)
            bucket["predicted"].update(k for k in actual if any(_within(k[1:], r) for r in _scopes(annotation)["all"]))
            for event in events:
                key = (doc_id, event["id"])
                span_gold.add(key)
                trigger = (event["trigger"]["start"], event["trigger"]["end"])
                event_span = (event["event_span"]["start"], event["event_span"]["end"])
                if trigger in selected and any(start <= event_span[0] and event_span[1] <= end and start <= trigger[0] < trigger[1] <= end for start, end in locations.values()):
                    span_pred.add(key)
            matched = len(expected & actual)
            per_document.append({"document_id": doc_id, "gold_events": len(expected), "matched_events": matched,
                                 "discovery_rate": matched / len(expected) if expected else None,
                                 "predicted_in_annotated_regions": len({k for k in actual if any(_within(k[1:], r) for r in _scopes(annotation)["all"])})})
        trigger_results[variant] = {
            "groups": {name: _metric(values["gold"], values["predicted"], name == "exhaustive_regions")
                       for name, values in grouped.items()},
            "event_span_recall": _metric(span_gold, span_pred, False),
            "per_document": per_document,
        }

    # Select solely on exhaustive-region F1, breaking ties by recall then simpler variant.
    def rank(variant: str) -> tuple[float, float, int]:
        metric = trigger_results[variant]["groups"]["exhaustive_regions"]
        return (metric["f1"] or 0.0, metric["recall"] or 0.0, variant == "dependency")

    chosen = max(("dependency", "dependency_nominal"), key=rank)
    argument_results = {}
    coref_results = {}
    for scope in ("oracle_triggers", "emitted_triggers"):
        gold_args: set[tuple[Any, ...]] = set()
        gold_tuples: set[tuple[Any, ...]] = set()
        gold_canonical: set[tuple[Any, ...]] = set()
        gold_canonical_tuples: set[tuple[Any, ...]] = set()
        arg_preds = {name: set() for name in ("dependency", "passive", "filtered")}
        tuple_preds = {name: set() for name in arg_preds}
        canon_preds = {name: set() for name in ("disabled", "pronouns", "pronouns_and_short_names")}
        canon_tuples = {name: set() for name in canon_preds}
        closed_regions: dict[str, list[dict[str, Any]]] = {}
        recovered_by_doc: dict[str, dict[str, set[str]]] = {name: {} for name in canon_preds}
        for annotation in annotations:
            doc_id = annotation["document_id"]
            doc = parsed[doc_id]
            regions = _scopes(annotation)
            closed_regions[doc_id] = regions["exhaustive_regions"]
            for event in annotation["events"]:
                prefix = (doc_id, event["trigger"]["start"], event["trigger"]["end"])
                participants = event["participants"]
                for p in participants:
                    gold_args.add((*prefix, p["role"], p["mention"]["start"], p["mention"]["end"]))
                    gold_canonical.add((*prefix, p["role"], _normalized(p["canonical_entity"]["canonical_name"])))
                for s in (p for p in participants if p["role"] == "subject"):
                    for o in (p for p in participants if p["role"] == "object"):
                        gold_tuples.add((*prefix, event["relation"], s["mention"]["start"], s["mention"]["end"], o["mention"]["start"], o["mention"]["end"]))
                        gold_canonical_tuples.add((*prefix, event["relation"], _normalized(s["canonical_entity"]["canonical_name"]), _normalized(o["canonical_entity"]["canonical_name"])))
            selected = {(e["trigger"]["start"], e["trigger"]["end"]) for e in annotation["events"]} if scope == "oracle_triggers" else triggers[doc_id][chosen]
            for trigger in selected:
                if not any(_within(trigger, r) for r in regions["all"]):
                    continue
                token = _trigger_token(doc, trigger)
                if token is None:
                    raise ValueError(f"{doc_id}: trigger {trigger} does not align with parser tokens")
                prefix = (doc_id, *trigger)
                relation = dependency_relation(token)
                predictions = {
                    "dependency": dependency_arguments(token, passive=False),
                    "passive": dependency_arguments(token, passive=True),
                    "filtered": filtered_arguments(token),
                }
                for name, arguments in predictions.items():
                    for role, spans in arguments.items():
                        arg_preds[name].update((*prefix, role, *span) for span in spans)
                    if relation:
                        tuple_preds[name].update((*prefix, relation, *s, *o) for s in arguments["subject"] for o in arguments["object"])
                for mode in canon_preds:
                    resolved = {
                        role: {_normalized(resolve_mention(doc, span, mode)) for span in spans}
                        for role, spans in predictions["passive"].items()
                    }
                    for role, values in resolved.items():
                        canon_preds[mode].update((*prefix, role, value) for value in values)
                    if relation:
                        canon_tuples[mode].update((*prefix, relation, s, o) for s in resolved["subject"] for o in resolved["object"])
            for mode in canon_preds:
                recovered_by_doc[mode][doc_id] = {
                    key[-1] for key in canon_preds[mode] & gold_canonical if key[0] == doc_id
                }

        def closed(keys: set[tuple[Any, ...]]) -> set[tuple[Any, ...]]:
            return {key for key in keys if any(_within(key[1:3], r) for r in closed_regions[key[0]])}

        argument_results[scope] = {}
        for name in arg_preds:
            scores = {}
            for role in ("subject", "object", "argument"):
                expected = {k for k in gold_args if role == "argument" or k[3] == role}
                predicted = {k for k in arg_preds[name] if role == "argument" or k[3] == role}
                scores[role] = {"all": _metric(expected, predicted, False),
                                "exhaustive_regions": _metric(closed(expected), closed(predicted), True)}
            scores["relation_tuple"] = {"all": _metric(gold_tuples, tuple_preds[name], False),
                                        "exhaustive_regions": _metric(closed(gold_tuples), closed(tuple_preds[name]), True)}
            scores["false_positives_per_exhaustive_region"] = [
                {"document_id": doc_id, "region_id": region["region_id"],
                 "false_positives": len({k for k in arg_preds[name] - gold_args if k[0] == doc_id and _within(k[1:3], region)})}
                for doc_id, regions in closed_regions.items() for region in regions
            ]
            argument_results[scope][name] = scores
        coref_results[scope] = {
            mode: {
                "participants": _metric(gold_canonical, canon_preds[mode], False),
                "relation_tuples": _metric(gold_canonical_tuples, canon_tuples[mode], False),
                "event_tuples": None,
                "additional_recovered_entities_per_document": {
                    doc_id: len(entities - recovered_by_doc["disabled"][doc_id])
                    for doc_id, entities in recovered_by_doc[mode].items()
                },
            } for mode in canon_preds
        }
    return {"selected_trigger_variant": chosen, "selection_rule": "highest exhaustive-region trigger F1, then recall, then dependency-only",
            "e1": trigger_results, "e2": argument_results, "e4": coref_results}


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
    nlp = load_parser()
    report = {
        "benchmark_id": inputs["gold"]["benchmark_id"],
        "annotation_status": inputs["gold"]["annotation_status"],
        "scope": "Development only; no holdout data read.",
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dependency_code_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                root / "src" / "evaluation" / "document_dependency_ablations.py",
                root / "src" / "evaluation" / "document_component_ablations.py",
                root / "src" / "evaluation" / "document_gold_v2_experiments.py",
                root / "src" / "ingestion" / "source_adapters.py",
            )
        },
        "python_version": platform.python_version(),
        "parser": {"name": MODEL, "version": nlp.meta["version"], "spacy_version": importlib.metadata.version("spacy")},
        "validation_warnings": warnings,
        "limitations": [
            "Selective regions and source-level metrics are recall-only; precision requires exhaustive annotation.",
            "Oracle-trigger results isolate argument extraction and are not end-to-end.",
            "Event-span recall requires an exact trigger and a source sentence containing the gold event span.",
            "Full event-tuple recall is unavailable: predictions do not include aligned time and status.",
            "Filtering uses parser syntax and named entity types, not learned confidence scores.",
            "Selection and evaluation use the same small development sample; results are exploratory.",
            "Gold canonical names are used only for scoring, never for prediction.",
        ],
        "not_run": {
            "e6_end_to_end": "This diagnostic does not integrate triggers into graph construction or evaluate retrieval and QA.",
            "full_event_tuple": "Time and status are not predicted and cannot be scored as complete event tuples.",
        },
        "results": evaluate(inputs["gold"], inputs["development"], nlp),
    }
    coref = report["results"]["e4"]["emitted_triggers"]
    participant_gain = coref["pronouns_and_short_names"]["participants"]["matched"] - coref["disabled"]["participants"]["matched"]
    tuple_gain = coref["pronouns_and_short_names"]["relation_tuples"]["matched"] - coref["disabled"]["relation_tuples"]["matched"]
    report["coreference_decision"] = {
        "recommendation": (
            "defer advanced coreference provisionally"
            if participant_gain <= 1 and tuple_gain <= 0
            else "investigate coreference gains on additional reviewed documents"
        ),
        "additional_matched_participants": participant_gain,
        "additional_matched_relation_tuples": tuple_gain,
        "revisit": "Repeat after integrated trigger and argument improvements and on additional reviewed documents.",
    }
    output = args.output or root / "outputs" / "experiments" / "document_trigger_followup" / "report.json"
    _atomic_write(output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
