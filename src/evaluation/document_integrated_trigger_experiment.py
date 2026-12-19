"""Compare development graph QA using baseline and dependency event extraction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
import yaml
from spacy.language import Language

from src.evaluation.document_dependency_ablations import MODEL, _trigger_token, load_parser
from src.evaluation.document_gold_v2_experiments import _sentence_locations, validate_v2
from src.evaluation.document_trigger_followup import discover_triggers, filtered_arguments
from src.evaluation.task137_runner import (
    _entity_catalog,
    _evaluate_extracted_development_graphs,
    _evaluate_task137_learned_checkpoint,
    _resolve_labels,
)
from src.graph.graph_utils import canonical_id
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.extracted_graph import (
    ExtractedGraph,
    ExtractionSource,
    build_graph_from_extraction_records,
    extract_source_records,
)
from src.ingestion.source_adapters import _past_relation_form
from src.training.train_document_oracle import load_document_oracle


NOMINAL_RELATIONS = {
    "nomination": "nominated",
    "confirmation": "confirmed",
    "testimony": "testified",
    "retirement": "retired",
    "update": "updated",
    "release": "released",
    "publication": "published",
}


def extract_dependency_events(
    source: ExtractionSource, document: dict[str, Any], nlp: Language,
) -> dict[str, list[dict[str, Any]]]:
    """Produce canonical event candidates without consulting gold annotations."""
    raw = Path(source.path).read_text(encoding="utf-8")
    if source.source_type != "extracted_text" or source.original_source_id != document["document_id"]:
        raise ValueError("dependency extraction requires the matching extracted-text document")
    if raw != document["raw_text"]:
        raise ValueError("dependency extraction source differs from the development document")
    doc = nlp(raw)
    locations = _sentence_locations(document)
    events: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index, trigger in enumerate(sorted(discover_triggers(doc, nominal=True)), 1):
        containing = [
            (location, bounds) for location, bounds in locations.items()
            if bounds[0] <= trigger[0] < trigger[1] <= bounds[1]
        ]
        if len(containing) != 1:
            failures.append({"locator": f"trigger:{index}", "reason": "trigger_outside_source_sentence"})
            continue
        (paragraph, sentence), (start, end) = containing[0]
        locator = f"paragraph:{paragraph}/sentence:{sentence}/event:{index}"
        token = _trigger_token(doc, trigger)
        if token is None:
            raise ValueError(f"{document['document_id']}: trigger {trigger} does not align with parser tokens")
        arguments = filtered_arguments(token)
        if not arguments["subject"] or not arguments["object"]:
            failures.append({"locator": locator, "reason": "missing_event_endpoint"})
            continue
        lemma = token.lemma_.casefold()
        if token.pos_ in {"NOUN", "PROPN"}:
            relation_id = NOMINAL_RELATIONS[lemma]
        elif token.tag_ in {"VBD", "VBN"}:
            relation_id = token.text.casefold()
        else:
            relation_id = _past_relation_form(token.text.casefold())
        provenance = {
            "source_id": str(source.path),
            "source_type": "extracted_text",
            "original_source_id": document["document_id"],
            "source_name": source.source_name or document["document_id"],
            "locator": locator,
            "excerpt": raw[start:end],
            "trigger_start": str(trigger[0]),
            "trigger_end": str(trigger[1]),
        }
        for subject in sorted(arguments["subject"]):
            for obj in sorted(arguments["object"]):
                event = {
                    "subject": {"text": raw[slice(*subject)]},
                    "relation": {"text": raw[slice(*trigger)], "relation_id": relation_id},
                    "object": {"text": raw[slice(*obj)]},
                    "provenance": provenance,
                }
                events.append(event)
                events.append({
                    **event,
                    "subject": event["object"],
                    "object": event["subject"],
                    "relation": {"text": f"{event['relation']['text']} by", "relation_id": f"{relation_id}_by"},
                })
    return {"events": events, "failures": failures}


def build_dependency_graphs(
    documents: list[dict[str, Any]], nlp: Language,
) -> dict[str, ExtractedGraph]:
    graphs: dict[str, ExtractedGraph] = {}
    with TemporaryDirectory(prefix="dependency-graph-") as temp:
        for index, document in enumerate(documents):
            path = Path(temp) / f"document-{index:03d}.txt"
            path.write_text(document["raw_text"], encoding="utf-8")
            source = ExtractionSource(
                path=path, source_type="extracted_text", anchor_date=document["publication_date"],
                original_source_id=document["document_id"], source_name=document["document_id"],
            )
            records, failures = extract_source_records(
                [source], catalog={},
                event_extractor=lambda item: extract_dependency_events(item, document, nlp),
            )
            graphs[document["document_id"]] = build_graph_from_extraction_records(records, failures=failures)
    return graphs


def _fact_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["reference_fact_count"] for row in rows)
    matched = sum(row["reference_fact_count"] - row["missing_reference_fact_count"] for row in rows)
    return {"matched": matched, "gold": total, "recall": matched / total if total else None}


def _query_coverage(qa: list[dict[str, Any]], graphs: dict[str, ExtractedGraph]) -> dict[str, int]:
    result = {"questions": len(qa), "seed_in_graph": 0, "first_relation_in_graph": 0,
              "seed_has_first_relation_edge": 0}
    for item in qa:
        graph = graphs[item["document_id"]]
        seed = _resolve_labels(
            [item["srq"]["seed_entity"]], role="subject", document_id=item["document_id"],
            qa_id=item["qa_id"], catalog=_entity_catalog(graph),
        )[0]["entity_id"]
        relation = canonical_id(item["srq"]["relation_path"][0], "relation_id")
        result["seed_in_graph"] += seed in graph.graph.entity_ids
        result["first_relation_in_graph"] += relation in graph.graph.relation_ids
        result["seed_has_first_relation_edge"] += bool(graph.graph.outgoing_facts(seed, relation))
    return result


def evaluate_variant(
    qa: list[dict[str, Any]], documents: list[dict[str, Any]], spec: dict[str, Any],
    runtime: Any, graphs: dict[str, ExtractedGraph] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    normalized, _, extraction, _, _, extracted = _evaluate_extracted_development_graphs(
        qa, documents, spec["thresholds"], extracted_by_document=graphs,
    )
    learned, predictions, _, _, _, _ = _evaluate_task137_learned_checkpoint(
        qa, documents, normalized, extracted, spec, runtime, runtime.provenance or {},
    )
    forward_records = sum(
        1 for graph in extracted.values()
        for records in graph.evidence_by_fact_id.values()
        for record in records
        if not record["relation"]["text"].endswith(" by")
    )
    return {
        "extracted_forward_event_record_count": forward_records,
        "extracted_fact_count": extraction["fact_count"],
        "fact_recall": _fact_counts(predictions),
        "metrics": learned["metrics"],
        "query_coverage": _query_coverage(qa, extracted),
        "answer_metrics": learned["answer_metrics"],
        "source_extraction": extraction,
    }, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    collection = root / "data" / "raw" / "data_collection"
    paths = {
        "gold": root / "data" / "annotations" / "document_event_gold_v2.json",
        "training": collection / "training" / "training_collection.json",
        "development": collection / "development" / "development_collection.json",
        "qa": collection / "development" / "development_qa.json",
        "spec": root / "outputs" / "task137" / "compatibility_benchmark_spec.json",
        "retrieval": root / "configs" / "retrieval_config.yaml",
        "checkpoint": root / "outputs" / "experiments" / "document_oracle" / "document_oracle.pt",
    }
    data = {key: json.loads(paths[key].read_text(encoding="utf-8"))
            for key in ("gold", "training", "development", "qa", "spec")}
    warnings = validate_v2(data["gold"], data["training"], data["development"])
    ids = {doc["document_id"] for doc in data["gold"]["documents"]}
    documents = [doc for doc in data["development"] if doc["document_id"] in ids]
    qa = [item for item in data["qa"] if item["document_id"] in ids]
    if not qa or any(item.get("collection") != "development" for item in qa):
        raise ValueError("expected development questions for the annotated documents")
    runtime = load_document_oracle(paths["checkpoint"])
    config = yaml.safe_load(paths["retrieval"].read_text(encoding="utf-8"))
    runtime.retrieval_settings = {
        key: config[key] for key in ("strategy", "max_hops", "max_nodes", "max_edges")
    }
    torch.set_num_threads(2)
    nlp = load_parser()
    baseline, baseline_predictions = evaluate_variant(qa, documents, data["spec"], runtime)
    graphs = build_dependency_graphs(documents, nlp)
    improved, improved_predictions = evaluate_variant(qa, documents, data["spec"], runtime, graphs)
    report = {
        "schema_version": 1,
        "benchmark_id": data["gold"]["benchmark_id"],
        "scope": "Same annotated development documents and their development QA; no holdout data read.",
        "annotation_status": data["gold"]["annotation_status"],
        "document_count": len(documents),
        "question_count": len(qa),
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "code_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                root / "src" / "evaluation" / "document_trigger_followup.py",
                root / "src" / "evaluation" / "document_dependency_ablations.py",
                root / "src" / "evaluation" / "task137_runner.py",
                root / "src" / "ingestion" / "extracted_graph.py",
                root / "src" / "ingestion" / "source_adapters.py",
            )
        },
        "python_version": platform.python_version(),
        "parser": {"name": MODEL, "version": nlp.meta["version"], "spacy_version": importlib.metadata.version("spacy")},
        "retrieval_settings": runtime.retrieval_settings,
        "validation_warnings": warnings,
        "protocol": {
            "baseline": "Existing source adapter, entity resolution, graph builder, constrained graph retrieval and SELR.",
            "improved": "Dependency and nominal triggers with passive filtered arguments; same downstream components.",
            "relation_mapping": "Past-tense verb surfaces or existing generic past-form IDs; fixed nominal-to-verb forms, with inverse edges as in the baseline.",
            "nominal_relation_ids": NOMINAL_RELATIONS,
            "fact_recall": "Micro recall over per-question unique reference fact signatures in the built graph, including timestamp; repeated facts across questions count repeatedly.",
            "retrieval_recall": "Fraction of questions with at least one reference fact among graph-retrieved facts, not full supporting-fact recall.",
            "candidate_recall": "Fraction of accepted answer IDs present in graph-retrieved candidates.",
            "qa_f1": "Macro answer F1 from graph retrieval and SELR, excluding passage fallback answers.",
        },
        "limitations": [
            "Exploratory evaluation on the same small development sample used to choose the extractor.",
            "Gold event annotations select documents only; QA references are used only for evaluation, not extraction or graph construction.",
            "The checkpoint was trained using training-split oracle facts; no oracle facts or candidates are supplied at inference.",
            "Document publication dates are used as fallback event timestamps by the existing graph pipeline; exact fact matches include timestamps.",
            "Generated relation IDs may not match the specialized QA reference relation vocabulary.",
            "Incomplete event endpoints are reported as extraction failures and do not produce graph facts.",
            "Passage fallback is not used in the reported graph-only SELR answer metrics.",
            "The number of SELR model invocations must be checked before interpreting QA F1 as model behavior.",
        ],
        "baseline": baseline,
        "dependency_nominal_filtered": improved,
    }
    output = args.output_dir or root / "outputs" / "experiments" / "document_integrated_trigger"
    for name, payload in (
        ("report.json", report), ("baseline_predictions.json", baseline_predictions),
        ("improved_predictions.json", improved_predictions),
    ):
        _atomic_write(output / name, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "baseline": baseline["metrics"], "improved": improved["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
