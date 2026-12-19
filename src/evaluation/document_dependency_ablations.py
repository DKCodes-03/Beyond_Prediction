"""Compare dependency arguments, passive handling, and conservative coreference."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from spacy.language import Language
from spacy.tokens import Doc, Token

from src.evaluation.document_component_ablations import baseline_triggers
from src.evaluation.document_gold_v2_experiments import RELATIONS, _metric, _within, validate_v2
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.source_adapters import extract_document_entity_spans


MODEL = "en_core_web_sm"
PRONOUNS = {"he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs", "it", "its"}


def load_parser() -> Language:
    import spacy

    nlp = spacy.load(MODEL)
    if "parser" not in nlp.pipe_names or "ner" not in nlp.pipe_names:
        raise ValueError(f"{MODEL} must include dependency parser and NER")
    return nlp


def _mention(token: Token) -> tuple[int, int]:
    for chunk in token.doc.noun_chunks:
        if chunk.root == token:
            return (chunk.start_char, chunk.end_char)
    return (token.idx, token.idx + len(token))


def dependency_arguments(token: Token, *, passive: bool) -> dict[str, set[tuple[int, int]]]:
    """Extract dependency children; passive=True assigns semantic agent/patient roles."""
    subjects: set[tuple[int, int]] = set()
    objects: set[tuple[int, int]] = set()
    children = list(token.children)
    is_passive = any(child.dep_ in {"nsubjpass", "nsubj:pass", "auxpass", "aux:pass"} for child in children)
    for child in children:
        if child.dep_ in {"nsubj", "nsubjpass", "nsubj:pass"}:
            target = objects if passive and is_passive else subjects
            target.add(_mention(child))
        elif child.dep_ == "poss" and token.pos_ in {"NOUN", "PROPN"}:
            subjects.add((child.idx, child.idx + len(child)))
        elif child.dep_ in {"dobj", "obj"}:
            objects.add(_mention(child))
        elif token.lemma_.casefold() == "vote" and child.dep_ == "xcomp" and child.lemma_.casefold() == "confirm":
            objects.update(_mention(obj) for obj in child.children if obj.dep_ in {"dobj", "obj"})
        elif child.dep_ in {"prep", "agent"}:
            for pobj in child.children:
                if pobj.dep_ in {"pobj", "obj"}:
                    target = subjects if passive and is_passive and child.dep_ == "agent" else objects
                    target.add(_mention(pobj))
    if not subjects and token.dep_ == "acl":
        subjects.update((child.idx, child.idx + len(child)) for child in token.head.children if child.dep_ == "poss")
    return {"subject": subjects, "object": objects}


def nearest_arguments(token: Token) -> dict[str, set[tuple[int, int]]]:
    """Apply the existing nearest entity-like spans to a supplied trigger."""
    sentence = token.sent
    entities = extract_document_entity_spans(sentence.text)
    local_start = token.idx - sentence.start_char
    local_end = local_start + len(token)
    before = [entity for entity in entities if entity[2] <= local_start]
    after = [entity for entity in entities if entity[1] >= local_end]
    return {
        "subject": {(sentence.start_char + before[-1][1], sentence.start_char + before[-1][2])} if before else set(),
        "object": {(sentence.start_char + after[0][1], sentence.start_char + after[0][2])} if after else set(),
    }


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^(?:the|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)).casefold()


def resolve_mention(doc: Doc, span: tuple[int, int], mode: str) -> str:
    """Resolve unambiguous earlier named entities without consulting annotations."""
    text = doc.text[span[0]:span[1]]
    normalized = _normalized(text)
    if normalized in PRONOUNS:
        if mode == "disabled":
            return text
        kinds = {"PERSON"} if normalized in {"he", "him", "his", "she", "her", "hers"} else {"ORG"}
        candidates = {_normalized(ent.text): ent.text for ent in doc.ents if ent.end_char <= span[0] and ent.label_ in kinds}
        if mode == "pronouns_and_short_names" and kinds == {"PERSON"}:
            for name in list(candidates):
                if len(name.split()) == 1:
                    full = [other for other in candidates if len(other.split()) > 1 and other.split()[-1] == name]
                    if len(full) == 1:
                        del candidates[name]
        return next(iter(candidates.values())) if len(candidates) == 1 else text
    if mode == "pronouns_and_short_names" and len(text.split()) == 1:
        candidates = {
            _normalized(ent.text): ent.text
            for ent in doc.ents
            if ent.end_char <= span[0] and ent.label_ == "PERSON"
            and len(ent.text.split()) > 1 and _normalized(ent.text.split()[-1]) == normalized
        }
        if len(candidates) == 1:
            return next(iter(candidates.values()))
    return text


def dependency_relation(token: Token) -> str | None:
    """Map dependency patterns to the benchmark's normalized relation inventory."""
    lemma = token.lemma_.casefold()
    if lemma == "vote" and any(child.lemma_.casefold() == "confirm" and child.dep_ in {"xcomp", "ccomp"} for child in token.children):
        return "vote_to_confirm"
    if lemma == "confirm":
        return "vote_to_confirm"
    if lemma in {"confirm", "approve"} and any(
        child.lemma_.casefold() in {"nomination", "nominee"} for child in token.children
    ):
        return "vote_to_confirm"
    if lemma == "provide" and any(child.lemma_.casefold() == "update" and child.dep_ in {"dobj", "obj"} for child in token.children):
        return "provide_update"
    return {
        "release": "release", "capture": "capture", "return": "return",
        "send": "send", "nominate": "nominate", "testify": "testify", "testimony": "testify",
        "retire": "retire", "serve": "serve_as",
    }.get(lemma)


def _trigger_token(doc: Doc, span: tuple[int, int]) -> Token | None:
    segment = doc.char_span(*span, alignment_mode="strict")
    return segment.root if segment is not None else None


def _add_gold(
    event: dict[str, Any], doc_id: str, argument_gold: set[tuple[Any, ...]],
    canonical_gold: set[tuple[Any, ...]], tuple_gold: set[tuple[Any, ...]],
) -> None:
    prefix = (doc_id, event["trigger"]["start"], event["trigger"]["end"])
    participants = event["participants"]
    for participant in participants:
        mention = participant["mention"]
        argument_gold.add((*prefix, participant["role"], mention["start"], mention["end"]))
        canonical_gold.add((*prefix, participant["role"], _normalized(participant["canonical_entity"]["canonical_name"])))
    for subject in (p for p in participants if p["role"] == "subject"):
        for obj in (p for p in participants if p["role"] == "object"):
            tuple_gold.add((*prefix, event["relation"], _normalized(subject["canonical_entity"]["canonical_name"]),
                            _normalized(obj["canonical_entity"]["canonical_name"])))


def evaluate(gold: dict[str, Any], documents: list[dict[str, Any]], nlp: Language) -> dict[str, Any]:
    """Score paired oracle-trigger and emitted-trigger conditions without gold inputs to the parser."""
    sources = {document["document_id"]: document for document in documents}
    variants = ("nearest", "dependency", "passive")
    coref_modes = ("disabled", "pronouns", "pronouns_and_short_names")
    result: dict[str, Any] = {}
    with TemporaryDirectory(prefix="dependency-ablation-") as temp:
        for scope in ("oracle_triggers", "emitted_triggers"):
            arg_gold: set[tuple[Any, ...]] = set()
            canon_gold: set[tuple[Any, ...]] = set()
            tuple_gold: set[tuple[Any, ...]] = set()
            arg_pred = {variant: set() for variant in variants}
            canon_pred = {mode: set() for mode in coref_modes}
            tuple_pred = {mode: set() for mode in coref_modes}
            arg_gold_closed: set[tuple[Any, ...]] = set()
            arg_pred_closed = {variant: set() for variant in variants}
            relation_gold: set[tuple[Any, ...]] = set()
            relation_pred = {"current": set(), "dependency": set()}
            unmatched_tokens = 0
            for index, annotation in enumerate(gold["documents"]):
                doc_id = annotation["document_id"]
                document = sources[doc_id]
                doc = nlp(document["raw_text"])
                emitted = set(baseline_triggers(document, Path(temp) / f"{index}.txt"))
                event_triggers = {
                    (event["trigger"]["start"], event["trigger"]["end"])
                    for event in annotation["events"]
                }
                closed = [region for region in annotation["annotation_regions"] if region["completeness"] == "exhaustive"]
                regions = annotation["annotation_regions"]
                for event in annotation["events"]:
                    trigger = (event["trigger"]["start"], event["trigger"]["end"])
                    prefix = (doc_id, *trigger)
                    _add_gold(event, doc_id, arg_gold, canon_gold, tuple_gold)
                    relation_gold.add((*prefix, event["relation"]))
                    is_closed = any(_within(trigger, region) for region in closed)
                    if is_closed:
                        _add_gold(event, doc_id, arg_gold_closed, set(), set())
                for trigger in event_triggers if scope == "oracle_triggers" else emitted:
                    if not any(_within(trigger, region) for region in regions):
                        continue
                    prefix = (doc_id, *trigger)
                    is_closed = any(_within(trigger, region) for region in closed)
                    token = _trigger_token(doc, trigger)
                    if token is None:
                        unmatched_tokens += 1
                        continue
                    predictions = {
                        "nearest": nearest_arguments(token),
                        "dependency": dependency_arguments(token, passive=False),
                        "passive": dependency_arguments(token, passive=True),
                    }
                    for variant, arguments in predictions.items():
                        for role, spans in arguments.items():
                            for span in spans:
                                key = (*prefix, role, *span)
                                arg_pred[variant].add(key)
                                if is_closed:
                                    arg_pred_closed[variant].add(key)
                    relation = dependency_relation(token)
                    current_relation = RELATIONS.get(token.text.casefold())
                    if current_relation is not None:
                        relation_pred["current"].add((*prefix, current_relation))
                    if relation is not None:
                        relation_pred["dependency"].add((*prefix, relation))
                    arguments = predictions["passive"]
                    for mode in coref_modes:
                        resolved: dict[str, set[str]] = defaultdict(set)
                        for role, spans in arguments.items():
                            for span in spans:
                                entity = resolve_mention(doc, span, mode)
                                resolved[role].add(_normalized(entity))
                                canon_pred[mode].add((*prefix, role, _normalized(entity)))
                        if relation is not None:
                            for subject in resolved["subject"]:
                                for obj in resolved["object"]:
                                    tuple_pred[mode].add((*prefix, relation, subject, obj))
            result[scope] = {
                "arguments": {
                    variant: {
                        "all": _metric(arg_gold, predictions, False),
                        "subject": _metric({x for x in arg_gold if x[3] == "subject"}, {x for x in predictions if x[3] == "subject"}, False),
                        "object": _metric({x for x in arg_gold if x[3] == "object"}, {x for x in predictions if x[3] == "object"}, False),
                        "exhaustive_regions": _metric(arg_gold_closed, arg_pred_closed[variant], True),
                    } for variant, predictions in arg_pred.items()
                },
                "coreference": {
                    mode: {"participants": _metric(canon_gold, canon_pred[mode], False),
                           "relation_tuples": _metric(tuple_gold, tuple_pred[mode], False)}
                    for mode in coref_modes
                },
                "relations": {
                    variant: _metric(relation_gold, predictions, False)
                    for variant, predictions in relation_pred.items()
                },
                "unmatched_trigger_tokenizations": unmatched_tokens,
            }
    return result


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
        "python_version": platform.python_version(),
        "parser": {"name": MODEL, "version": nlp.meta["version"], "spacy_version": importlib.metadata.version("spacy")},
        "validation_warnings": warnings,
        "limitations": [
            "Gold review status is reported from the input; precision is meaningful only in declared exhaustive regions.",
            "Oracle-trigger results use gold trigger locations and are not end-to-end extraction.",
            "Oracle-trigger precision is conditional on gold triggers and is not end-to-end precision.",
            "Nearest uses the existing entity-like heuristic with supplied trigger positions, not the relation-filtered 1/29 baseline.",
            "Passive handling does not invent an unexpressed agent.",
            "Coreference uses conservative, unique prior NER matches; it is not a full coreference model.",
            "Canonical comparisons require exact normalized names and do not use gold aliases during prediction.",
            "Dependency relation tuples are diagnostic; no graph build, retrieval, or QA was run.",
            "The confirm-to-vote mapping can overgeneralize outside legislative confirmation contexts.",
        ],
        "not_run": {"full_coreference_model": "Only conservative rule-based coreference is implemented."},
        "results": evaluate(inputs["gold"], inputs["development"], nlp),
    }
    output = args.output or root / "outputs" / "experiments" / "document_dependency_ablations" / "report.json"
    _atomic_write(output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
