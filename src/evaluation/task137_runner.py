"""Reproducible development-stage runner for the Task 137 compatibility gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.evaluation.document_compatibility import (
    FAILURE_CATEGORIES,
    attribute_failures,
    build_architecture_memorandum,
    build_compatibility_benchmark_spec,
    build_document_derived_predictions,
    evaluate_document_compatibility,
)
from src.evaluation.path_baseline import graph_path_sanity_baseline
from src.graph.graph_utils import canonical_id, normalize_date
from src.ingestion.entity_resolution import resolve_entity_mentions
from src.ingestion.extracted_graph import (
    ExtractedGraph,
    ExtractionSource,
    build_graph_from_sources,
)
from src.retrieval.passage_retriever import (
    PassageIndex,
    retrieve_hybrid_evidence,
)
from src.retrieval.passage_answerer import answer_from_passages

RUNTIME_ARCHITECTURE = "hybrid_graph_document_retrieval"
TASK137_LEARNED_CHECKPOINT_ID = "selr_seed_17"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_runtime_architecture_lock(
    benchmark_spec: dict[str, Any],
    extraction_report: dict[str, Any],
) -> dict[str, Any]:
    thresholds = benchmark_spec["thresholds"]
    threshold_digest = hashlib.sha256(
        json.dumps(thresholds, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return {
        "schema_version": 1,
        "task_id": 137,
        "lock_status": "locked",
        "selected_runtime_architecture": RUNTIME_ARCHITECTURE,
        "benchmark_id": benchmark_spec["benchmark_id"],
        "benchmark_version": benchmark_spec["benchmark_version"],
        "development_evidence": {
            "document_count": extraction_report["document_count"],
            "extracted_fact_count": extraction_report["fact_count"],
            "extraction_failure_count": extraction_report["failure_count"],
        },
        "thresholds_locked": benchmark_spec["thresholds_locked"],
        "locked_thresholds": thresholds,
        "thresholds_sha256": threshold_digest,
        "implementation_contract": [
            "Use source-extracted graph paths when a supported path with evidence is available.",
            "Use document-passage retrieval when graph facts or supporting paths are absent or insufficient.",
        ],
        "rationale": (
            "Source extraction now produces graph facts, but supporting-fact "
            "coverage and measured answer quality remain far below the locked "
            "thresholds. A hybrid "
            "path preserves graph reasoning as a candidate while providing "
            "document-passage retrieval for extraction and graph-coverage gaps."
        ),
        "alternatives_considered": [
            {
                "architecture": "existing_selr_graph_pipeline",
                "selected": False,
                "reason": (
                    "Not selected as a graph-only path because extraction and "
                    "learned-checkpoint development metrics remain below threshold."
                ),
            },
            {
                "architecture": "alternate_qa_architecture",
                "selected": False,
                "reason": (
                    "Not selected because the learned checkpoint and graph "
                    "reasoning capability have not been evaluated; replacing "
                    "them is not supported by the observed extraction failures."
                ),
            },
            {
                "architecture": "hybrid_graph_document_retrieval",
                "selected": True,
                "reason": (
                    "Selected as the least-destructive path that retains graph "
                    "reasoning while providing a source-grounded fallback when "
                    "graph extraction or retrieval is insufficient."
                ),
            },
        ],
        "limitations": [
            "The extracted development graphs omit most annotated supporting facts, limiting graph-path coverage.",
            "The deterministic passage reader only extracts answer spans or explicit event paths from retrieved text; it cannot synthesize unstated answers.",
            "The answer-only learned checkpoint does not provide explanation-support outputs.",
            "The development thresholds are not met and sealed holdout evaluation remains unavailable.",
        ],
        "selection_scope": (
            "Locks the implementation path for continued development and "
            "subsequent confirmatory evaluation; it does not assert compatibility."
        ),
    }


def _recommend_development_model_strategy(
    failure_attribution: dict[str, Any],
    *,
    development_passed: bool,
    extraction_failure_count: int,
    learned_model_invocation_count: int,
) -> dict[str, Any]:
    counts = failure_attribution["counts"]
    upstream_failures = counts["extraction"] + counts["entity_resolution"]
    if counts["model_compatibility"]:
        strategy = "retrain" if upstream_failures else "fine_tune"
        rationale = (
            "Development failures include model-compatibility errors after "
            "extraction and entity resolution."
        )
    else:
        strategy = "retain_existing_checkpoint"
        rationale = (
            f"The learned checkpoint ran on {learned_model_invocation_count} "
            "development query/queries, with no attributed model-compatibility "
            "failures. Extraction and retrieval failures dominate; this sparse "
            "evaluation does not establish model quality or justify retraining."
        )
    return {
        "recommended_model_strategy": strategy,
        "decision_status": "provisional_development_recommendation",
        "final_selection": False,
        "learned_checkpoint_evaluated": True,
        "learned_model_invocation_count": learned_model_invocation_count,
        "development_passed": development_passed,
        "extraction_failure_count": extraction_failure_count,
        "failure_category_counts": dict(counts),
        "rationale": rationale,
        "next_step": (
            "Improve extraction coverage, rerun development graph evaluation, "
            "then complete sealed-holdout confirmation before a final strategy "
            "selection."
        ),
    }


def _entity_catalog(
    extracted: ExtractedGraph,
    *,
    include_mentions: bool = False,
) -> dict[str, list[str]]:
    aliases: dict[str, set[str]] = defaultdict(set)
    for evidence_records in extracted.evidence_by_fact_id.values():
        for record in evidence_records:
            for role in ("subject", "object"):
                endpoint = record[role]
                aliases[endpoint["entity_id"]].add(endpoint["text"])
    return {
        entity_id: sorted(names)
        for entity_id, names in aliases.items()
        if include_mentions or not entity_id.startswith("entity:mention:")
    }


def _resolve_labels(
    labels: list[str],
    *,
    role: str,
    document_id: str,
    qa_id: str,
    catalog: dict[str, list[str]],
) -> list[dict[str, Any]]:
    mentions = [
        {
            "text": label,
            "role": role,
            "provenance": {
                "source_id": document_id,
                "source_type": "extracted_text",
                "locator": f"qa-label:{qa_id}",
            },
        }
        for label in labels
    ]
    return resolve_entity_mentions(mentions, catalog=catalog)["links"]


def _evaluate_extracted_development_graphs(
    qa_records: list[dict[str, Any]],
    document_records: list[dict[str, Any]],
    benchmark_thresholds: dict[str, float],
    *,
    extracted_by_document: dict[str, ExtractedGraph] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, str]],
    dict[str, ExtractedGraph],
]:
    documents = {record["document_id"]: record for record in document_records}
    if extracted_by_document is not None and set(extracted_by_document) != set(documents):
        raise ValueError("pre-extracted graphs must match the development documents")
    if extracted_by_document is None:
        extracted_by_document = {}
    with TemporaryDirectory(prefix="task137-development-") as temp_dir:
        for index, document in enumerate(document_records):
            document_id = document["document_id"]
            raw_text = document.get("raw_text")
            publication_date = document.get("publication_date")
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(f"{document_id} must contain non-empty raw_text")
            if not isinstance(publication_date, str):
                raise ValueError(f"{document_id} publication_date must be a string")
            if document_id in extracted_by_document:
                continue
            source_path = Path(temp_dir) / f"document-{index:03d}.txt"
            source_path.write_text(raw_text, encoding="utf-8")
            extracted_by_document[document_id] = build_graph_from_sources(
                [
                    ExtractionSource(
                        path=source_path,
                        source_type="extracted_text",
                        anchor_date=publication_date,
                        original_source_id=document_id,
                        source_name=document_id,
                    )
                ],
                catalog={},
            )

    document_summaries = []
    categorized_failures: Counter[str] = Counter()
    categorized_failure_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    for document_id, extracted in extracted_by_document.items():
        stage_counts = Counter(
            str(failure.get("stage", "unknown"))
            for failure in extracted.failures
        )
        reason_counts = Counter(
            str(failure.get("reason", "unspecified"))
            for failure in extracted.failures
        )
        stage_categories = {
            "event": "extraction",
            "timestamp": "extraction",
            "entity_resolution": "entity_resolution",
        }
        for failure in extracted.failures:
            stage = str(failure.get("stage", "unknown"))
            category = stage_categories.get(stage)
            if category is None:
                raise ValueError(
                    f"unmapped extraction failure stage {stage!r} in {document_id}"
                )
            reason = str(failure.get("reason", "unspecified"))
            categorized_failures[category] += 1
            categorized_failure_reasons[category][reason] += 1
        record_count = sum(
            len(records) for records in extracted.evidence_by_fact_id.values()
        )
        document_summaries.append({
            "document_id": document_id,
            "entity_count": len(extracted.graph.entity_ids),
            "fact_count": len(extracted.graph.facts),
            "extracted_record_count": record_count,
            "failure_count": len(extracted.failures),
            "failures_by_stage": dict(sorted(stage_counts.items())),
            "failures_by_reason": dict(sorted(reason_counts.items())),
        })

    normalized_qa: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    failure_records: list[dict[str, str]] = []
    for qa_index, qa in enumerate(qa_records):
        qa_id = qa.get("qa_id")
        document_id = qa.get("document_id")
        srq = qa.get("srq")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise ValueError(f"qa_records[{qa_index}].qa_id must be a non-empty string")
        if not isinstance(document_id, str) or document_id not in documents:
            raise ValueError(f"{qa_id} has no matching document record")
        if not isinstance(srq, dict):
            raise ValueError(f"{qa_id} must contain an srq object")

        plain_text = qa.get("plain_text")
        question = (
            plain_text.get("question")
            if isinstance(plain_text, dict)
            else qa.get("question")
        )
        seed_text = srq.get("seed_entity")
        answer_values = srq.get("answer")
        relation_path = srq.get("relation_path")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{qa_id} must contain a plain-text question")
        if not isinstance(seed_text, str) or not seed_text.strip():
            raise ValueError(f"{qa_id} srq.seed_entity must be a non-empty string")
        if not isinstance(answer_values, (list, tuple)) or not answer_values:
            raise ValueError(f"{qa_id} srq.answer must be a non-empty sequence")
        answers = [
            str(value).strip()
            for value in answer_values
            if isinstance(value, (str, int)) and str(value).strip()
        ]
        if not answers:
            raise ValueError(f"{qa_id} srq.answer must contain answer strings")
        if not isinstance(relation_path, (list, tuple)) or not relation_path:
            raise ValueError(f"{qa_id} srq.relation_path must be non-empty")

        document = documents[document_id]
        extracted = extracted_by_document[document_id]
        graph = extracted.graph
        catalog = _entity_catalog(extracted)
        seed_link = _resolve_labels(
            [seed_text.strip()],
            role="subject",
            document_id=document_id,
            qa_id=qa_id,
            catalog=catalog,
        )[0]
        answer_links = _resolve_labels(
            answers,
            role="object",
            document_id=document_id,
            qa_id=qa_id,
            catalog=catalog,
        )
        seed_id = seed_link["entity_id"]
        accepted_answer_ids = sorted({
            link["entity_id"] for link in answer_links
        })
        seed_ids = [seed_id] if seed_id in graph.entity_ids else []
        retrieval = graph_path_sanity_baseline(
            graph,
            {
                "qa_id": qa_id,
                "question": question,
                "seed_entity_ids": seed_ids or ["__missing_seed__"],
                "relation_sequence": list(relation_path),
                "temporal_constraint": {
                    "operator": "on_or_before",
                    "cutoff_date": document["publication_date"],
                },
            },
        )

        reference_facts = qa.get("reference_graph_facts")
        if not isinstance(reference_facts, (list, tuple)):
            raise ValueError(f"{qa_id} must contain reference_graph_facts")
        reference_mentions: list[tuple[str, str, str, str]] = []
        for fact_index, reference in enumerate(reference_facts):
            if not isinstance(reference, dict):
                raise ValueError(
                    f"{qa_id}.reference_graph_facts[{fact_index}] must be a mapping"
                )
            subject = reference.get("subject")
            relation = reference.get("predicate", reference.get("relation"))
            object_value = reference.get("object")
            timestamp = reference.get("timestamp")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (subject, relation, object_value, timestamp)
            ):
                raise ValueError(
                    f"{qa_id} reference fact {fact_index} is incomplete"
                )
            reference_mentions.extend([
                (subject.strip(), "subject"),
                (object_value.strip(), "object"),
            ])
        reference_links = resolve_entity_mentions(
            [
                {
                    "text": label,
                    "role": role,
                    "provenance": {
                        "source_id": document_id,
                        "source_type": "extracted_text",
                        "locator": f"reference-label:{qa_id}",
                    },
                }
                for label, role in reference_mentions
            ],
            catalog=catalog,
        )["links"]
        reference_signatures: set[tuple[str, str, str, str]] = set()
        for fact_index, reference in enumerate(reference_facts):
            subject_link = reference_links[fact_index * 2]
            object_link = reference_links[fact_index * 2 + 1]
            relation = reference.get("predicate", reference.get("relation"))
            reference_signatures.add((
                subject_link["entity_id"],
                canonical_id(relation, "relation_id"),
                object_link["entity_id"],
                normalize_date(reference["timestamp"], "timestamp"),
            ))

        graph_signatures = {
            (
                fact["subject_id"],
                fact["relation_id"],
                fact["object_id"],
                fact["timestamp"],
            )
            for fact in graph.facts
        }
        missing_reference_facts = reference_signatures - graph_signatures
        facts_by_id = {fact["fact_id"]: fact for fact in graph.facts}
        witness_signatures: set[tuple[str, str, str, str]] = set()
        witness_fact_ids: set[str] = set()
        for witness in retrieval["witness_paths"]:
            witness_fact_ids.update(witness["fact_ids"])
            for fact_id in witness["fact_ids"]:
                fact = facts_by_id[fact_id]
                witness_signatures.add((
                    fact["subject_id"],
                    fact["relation_id"],
                    fact["object_id"],
                    fact["timestamp"],
                ))
        supporting_recall = float(
            bool(reference_signatures and witness_signatures)
            and bool(reference_signatures.intersection(witness_signatures))
        )
        evidence_is_complete = bool(witness_fact_ids) and all(
            extracted.evidence_by_fact_id.get(fact_id)
            and all(
                isinstance(record.get("provenance"), dict)
                and all(
                    isinstance(record["provenance"].get(field), str)
                    and record["provenance"][field].strip()
                    for field in ("source_id", "source_type", "locator")
                )
                for record in extracted.evidence_by_fact_id[fact_id]
            )
            for fact_id in witness_fact_ids
        )
        question_class = srq.get("question_class")
        if question_class not in {
            "entity_centric", "relational_path", "temporal", "provenance",
        }:
            question_class = "entity_centric"
        collection_id = document.get(
            "collection_id",
            qa.get("collection", "unknown"),
        )
        graph_relations = {fact["relation_id"] for fact in graph.facts}
        normalized_qa.append({
            "qa_id": qa_id,
            "accepted_answer_ids": accepted_answer_ids,
            "question_class": question_class,
            "collection_id": collection_id,
            "unseen_entities": not seed_ids,
            "unseen_relations": any(
                canonical_id(relation, "relation_id") not in graph_relations
                for relation in relation_path
            ),
        })
        prediction = {
            "qa_id": qa_id,
            "status": retrieval["status"],
            "predicted_answer_ids": retrieval["predicted_answer_ids"],
            "supporting_path_recall": supporting_recall,
            "explanation_support": float(
                supporting_recall == 1.0
                and witness_signatures.issubset(reference_signatures)
            ),
            "provenance_quality": float(evidence_is_complete),
        }
        predictions.append(prediction)

        qa_failed = (
            accepted_answer_ids != prediction["predicted_answer_ids"]
            or prediction["supporting_path_recall"]
            < benchmark_thresholds["retrieval_recall"]
            or prediction["explanation_support"]
            < benchmark_thresholds["explanation_support"]
            or prediction["provenance_quality"]
            < benchmark_thresholds["provenance_quality"]
        )
        if qa_failed:
            document_summary = next(
                item for item in document_summaries
                if item["document_id"] == document_id
            )
            if document_summary["failures_by_stage"].get("entity_resolution", 0):
                category = "entity_resolution"
                evidence = "Entity-resolution failures were recorded for the source graph."
            elif missing_reference_facts:
                category = "extraction"
                evidence = (
                    f"{len(missing_reference_facts)} annotated supporting fact(s) "
                    "were absent from the source-extracted graph."
                )
            elif document_summary["fact_count"] == 0:
                category = "extraction"
                evidence = "No graph facts were generated from this source document."
            elif not prediction["predicted_answer_ids"]:
                category = "retrieval"
                evidence = "The extracted graph did not yield an answer for the annotated query path."
            elif prediction["provenance_quality"] < benchmark_thresholds[
                "provenance_quality"
            ]:
                category = "provenance"
                evidence = "The predicted graph path is missing source provenance."
            elif prediction["supporting_path_recall"] < benchmark_thresholds[
                "retrieval_recall"
            ]:
                category = "retrieval"
                evidence = "The retrieved graph path misses annotated support facts."
            elif prediction["explanation_support"] < benchmark_thresholds[
                "explanation_support"
            ]:
                category = "reasoning"
                evidence = "The extracted witness path does not match the annotated support facts."
            else:
                category = "retrieval"
                evidence = (
                    "The extracted graph path returned candidates that do not "
                    "match the accepted answer."
                )
            failure_records.append({
                "qa_id": qa_id,
                "category": category,
                "evidence": evidence,
                "uncertainty": (
                    "Development attribution is provisional and not a holdout result."
                ),
            })

    aggregate_stages: Counter[str] = Counter()
    aggregate_reasons: Counter[str] = Counter()
    for extracted in extracted_by_document.values():
        aggregate_stages.update(
            str(failure.get("stage", "unknown"))
            for failure in extracted.failures
        )
        aggregate_reasons.update(
            str(failure.get("reason", "unspecified"))
            for failure in extracted.failures
        )
    graph_artifacts = [
        {
            "document_id": document_id,
            "entity_ids": sorted(extracted.graph.entity_ids),
            "facts": [
                {
                    key: fact[key]
                    for key in (
                        "fact_id", "subject_id", "relation_id",
                        "object_id", "timestamp",
                    )
                }
                for fact in extracted.graph.facts
            ],
        }
        for document_id, extracted in extracted_by_document.items()
    ]
    categorized_failure_total = sum(categorized_failures.values())
    extraction_report = {
        "document_count": len(document_records),
        "qa_count": len(qa_records),
        "documents_with_entities": sum(
            item["entity_count"] > 0 for item in document_summaries
        ),
        "documents_with_facts": sum(
            item["fact_count"] > 0 for item in document_summaries
        ),
        "entity_count": sum(item["entity_count"] for item in document_summaries),
        "fact_count": sum(item["fact_count"] for item in document_summaries),
        "extracted_record_count": sum(
            item["extracted_record_count"] for item in document_summaries
        ),
        "failure_count": sum(item["failure_count"] for item in document_summaries),
        "failures_by_stage": dict(sorted(aggregate_stages.items())),
        "failures_by_reason": dict(sorted(aggregate_reasons.items())),
        "failure_attribution": {
            "total": sum(categorized_failures.values()),
            "counts": {
                category: categorized_failures[category]
                for category in FAILURE_CATEGORIES
            },
            "rates": {
                category: (
                    categorized_failures[category]
                    / categorized_failure_total
                    if categorized_failure_total
                    else 0.0
                )
                for category in FAILURE_CATEGORIES
            },
            "reasons_by_category": {
                category: dict(sorted(categorized_failure_reasons[category].items()))
                for category in FAILURE_CATEGORIES
            },
        },
        "documents": document_summaries,
    }
    return (
        normalized_qa,
        predictions,
        extraction_report,
        graph_artifacts,
        failure_records,
        extracted_by_document,
    )


def _load_task137_learned_runtime(
    repository: Path,
) -> tuple[Any, dict[str, Any]]:
    """Load the registered seed-17 SELR checkpoint and its frozen encoder."""
    import torch
    import yaml

    from src.encoder.graph_encoder import GraphQuestionEncoder
    from src.encoder.node_embeddings import build_encoder_vocabulary
    from src.graph.graph_builder import build_temporal_graph
    from src.inference.service import InferenceService
    from src.pipeline import SELRInference
    from src.training.trainer import SELRAnswerModel
    from src.utils.seed import set_seed

    service = InferenceService(repository)
    checkpoint_id = TASK137_LEARNED_CHECKPOINT_ID
    registered = service._trusted_checkpoints.get(checkpoint_id)
    if (
        not isinstance(registered, Mapping)
        or registered.get("model_variant") != "selr"
        or registered.get("seed") != 17
    ):
        raise ValueError(
            f"expected registered SELR checkpoint {checkpoint_id!r} with seed 17"
        )
    checkpoint = service.load_trusted_checkpoint(checkpoint_id)
    checkpoint_path = repository / str(registered["path"])
    checkpoint_config = checkpoint.get("config")
    if (
        not isinstance(checkpoint_config, Mapping)
        or checkpoint.get("seed") != 17
        or checkpoint_config.get("model_variant") != "selr"
        or checkpoint_config.get("objective") != "answer_only"
    ):
        raise ValueError("trusted Task 137 checkpoint is not the expected answer-only SELR")

    comparison_path = (
        repository
        / "outputs"
        / "experiments"
        / "baseline_selr_comparison"
        / "comparison.json"
    )
    comparison = _read_json(comparison_path)
    if comparison.get("status") != "complete":
        raise ValueError("trusted checkpoint comparison must be complete")
    facts_path = repository / "data" / "processed" / "facts.json"
    train_path = repository / "data" / "splits" / "train.json"
    training_hashes = {
        "facts": hashlib.sha256(facts_path.read_bytes()).hexdigest(),
        "train": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }
    recorded_hashes = comparison.get("input_sha256")
    if not isinstance(recorded_hashes, Mapping) or any(
        recorded_hashes.get(name) != digest
        for name, digest in training_hashes.items()
    ):
        raise ValueError("training facts or train split differ from checkpoint provenance")

    raw_facts = _read_json(facts_path)
    train_records = _read_json(train_path)
    model_config_path = repository / "configs" / "model_config.yaml"
    retrieval_config_path = repository / "configs" / "retrieval_config.yaml"
    model_config = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    retrieval_config = yaml.safe_load(retrieval_config_path.read_text(encoding="utf-8"))
    if not isinstance(model_config, Mapping) or not isinstance(retrieval_config, Mapping):
        raise ValueError("model and retrieval configs must be mappings")
    if not isinstance(raw_facts, list) or not isinstance(train_records, list):
        raise ValueError("checkpoint training inputs must be arrays")

    seed = int(checkpoint["seed"])
    set_seed(
        seed,
        deterministic=bool(checkpoint_config["deterministic"]),
        num_threads=int(checkpoint_config["num_threads"]),
    )
    training_graph = build_temporal_graph(raw_facts)
    vocabulary = build_encoder_vocabulary(training_graph, train_records)
    encoder_config = model_config["encoder"]
    answer_config = model_config["answer_head"]
    selr_config = model_config["selr"]
    encoder_dim = int(encoder_config["embedding_dim"])
    encoder = GraphQuestionEncoder(
        vocabulary,
        embedding_dim=encoder_dim,
        dropout=float(encoder_config["dropout"]),
    )
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    model = SELRAnswerModel(
        encoder_dim,
        int(selr_config["latent_dim"]),
        int(selr_config["max_steps"]),
    )
    if checkpoint.get("model_metadata") != model.model_metadata():
        raise ValueError("trusted checkpoint model metadata does not match SELR config")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device(str(checkpoint_config["device"]))
    encoder.to(device)
    model.to(device).eval()
    runtime = SELRInference(
        encoder=encoder,
        model=model,
        retrieval_settings={
            name: retrieval_config[name]
            for name in ("strategy", "max_hops", "max_nodes", "max_edges")
        },
        max_candidates=int(answer_config["max_candidates"]),
        provenance={
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": str(Path(str(registered["path"]))),
            "checkpoint_sha256": hashlib.sha256(
                checkpoint_path.read_bytes()
            ).hexdigest(),
            "seed": seed,
            "training_input_sha256": training_hashes,
            "model_config_sha256": hashlib.sha256(
                model_config_path.read_bytes()
            ).hexdigest(),
            "retrieval_config_sha256": hashlib.sha256(
                retrieval_config_path.read_bytes()
            ).hexdigest(),
        },
    )
    return runtime, dict(runtime.provenance)


def _build_development_passage_index(
    document_records: list[dict[str, Any]],
) -> PassageIndex:
    passages = []
    for document_index, document in enumerate(document_records):
        document_id = document.get("document_id")
        paragraph_records = document.get("paragraphs")
        raw_text = document.get("raw_text")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"development document {document_index} has no document_id")
        if not isinstance(paragraph_records, list) or not paragraph_records:
            raise ValueError(f"{document_id} must contain paragraph records")
        if not isinstance(raw_text, str) or not raw_text:
            raise ValueError(f"{document_id} must contain raw_text")
        for paragraph_index, paragraph in enumerate(paragraph_records):
            if not isinstance(paragraph, Mapping):
                raise ValueError(
                    f"{document_id} paragraph {paragraph_index} must be a mapping"
                )
            char_start = paragraph.get("char_start")
            char_end = paragraph.get("char_end")
            paragraph_text = paragraph.get("text")
            if (
                isinstance(char_start, bool)
                or not isinstance(char_start, int)
                or isinstance(char_end, bool)
                or not isinstance(char_end, int)
                or char_start < 0
                or char_end <= char_start
                or not isinstance(paragraph_text, str)
                or raw_text[char_start:char_end] != paragraph_text
            ):
                raise ValueError(
                    f"{document_id} paragraph {paragraph_index} has invalid source offsets"
                )
            passages.append({
                "document_id": document_id,
                "paragraph_id": paragraph.get("paragraph_id"),
                "char_start": paragraph.get("char_start"),
                "char_end": paragraph.get("char_end"),
                "text": paragraph.get("text"),
            })
    return PassageIndex(passages)


def _contains_answer_mention(text: str, answer: str) -> bool:
    normalized_text = re.sub(r"\s+", " ", text.casefold())
    normalized_answer = re.sub(r"\s+", " ", answer.casefold()).strip()
    pattern = (
        r"(?<!\w)"
        + re.escape(normalized_answer).replace(r"\ ", r"\s+")
        + r"(?!\w)"
    )
    return re.search(pattern, normalized_text, flags=re.UNICODE) is not None


def _graph_evidence_has_provenance(
    fact_ids: list[str],
    extracted: ExtractedGraph,
) -> bool:
    if not fact_ids:
        return False
    for fact_id in fact_ids:
        records = extracted.evidence_by_fact_id.get(fact_id)
        if not records:
            return False
        if any(
            not isinstance(record.get("provenance"), Mapping)
            or any(
                not isinstance(record["provenance"].get(field), str)
                or not record["provenance"][field].strip()
                for field in ("source_id", "source_type", "locator")
            )
            for record in records
        ):
            return False
    return True


def _passage_citations_are_valid(
    citations: list[dict[str, Any]],
    documents: Mapping[str, Mapping[str, Any]],
) -> bool:
    if not citations:
        return False
    for citation in citations:
        document_id = citation.get("document_id")
        paragraph_id = citation.get("paragraph_id")
        char_start = citation.get("char_start")
        char_end = citation.get("char_end")
        cited_text = citation.get("text")
        document = documents.get(document_id)
        raw_text = document.get("raw_text") if document else None
        if (
            not isinstance(raw_text, str)
            or isinstance(char_start, bool)
            or not isinstance(char_start, int)
            or isinstance(char_end, bool)
            or not isinstance(char_end, int)
            or char_start < 0
            or char_end <= char_start
            or char_end > len(raw_text)
            or not isinstance(cited_text, str)
            or raw_text[char_start:char_end] != cited_text
        ):
            return False
        if not any(
            isinstance(paragraph, Mapping)
            and paragraph.get("paragraph_id") == paragraph_id
            and paragraph.get("char_start", -1) <= char_start
            and paragraph.get("char_end", -1) >= char_end
            for paragraph in document.get("paragraphs", [])
        ):
            return False
    return True


def _summarize_candidate_diagnostic(
    labels: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    runtime: Any,
) -> dict[str, Any]:
    """Compare model answers with returning every retrieved candidate."""
    from src.encoder.node_embeddings import tokenize_question
    from src.evaluation.metrics import compute_answer_metrics

    labels_by_id = {item["qa_id"]: item for item in labels}
    if len(labels_by_id) != len(labels) or set(labels_by_id) != {
        row["qa_id"] for row in rows
    } or len(rows) != len(labels):
        raise ValueError("diagnostic labels and predictions must have matching unique IDs")
    predictions = [row["prediction"] for row in rows]
    all_candidates = []
    invoked_ids = []
    complete_candidate_ids = []
    contrast_ids = []
    all_gold_present = 0
    negative_candidate_questions = 0
    multi_candidate_questions = 0
    tied_multi_candidate_questions = 0
    candidate_total = oov_candidates = token_total = oov_tokens = 0
    relation_total = oov_relations = 0
    embeddings = runtime.encoder.embeddings
    for row in rows:
        qa_id = row["qa_id"]
        candidates = row["retrieval"]["candidate_answer_ids"]
        gold = set(labels_by_id[qa_id]["accepted_answer_ids"])
        candidate_set = set(candidates)
        complete_candidates = bool(gold) and gold <= candidate_set
        has_negative = bool(candidate_set - gold)
        all_gold_present += complete_candidates
        negative_candidate_questions += has_negative
        multi_candidate_questions += len(candidates) > 1
        candidate_total += len(candidates)
        oov_candidates += sum(
            candidate not in embeddings.entity_index for candidate in candidates
        )
        tokens = tokenize_question(row["query"]["question"])
        token_total += len(tokens)
        oov_tokens += sum(token not in embeddings.question_index for token in tokens)
        relations = row["query"]["relation_sequence"]
        relation_total += len(relations)
        oov_relations += sum(
            relation not in embeddings.relation_index for relation in relations
        )
        scores = row["prediction"]["answer_scores"]
        if len(scores) > 1:
            values = [item["score"] for item in scores]
            tied_multi_candidate_questions += max(values) - min(values) <= 1e-7
        if row["execution_trace"]["selr"]["status"] == "complete":
            invoked_ids.append(qa_id)
            if complete_candidates:
                complete_candidate_ids.append(qa_id)
                if has_negative:
                    contrast_ids.append(qa_id)
        all_candidates.append({
            "qa_id": qa_id,
            "status": "ok" if candidates else "retrieval_miss",
            "predicted_answer_ids": candidates,
        })

    def conditional_metrics(qa_ids: list[str]) -> dict[str, Any] | None:
        selected = set(qa_ids)
        return (
            compute_answer_metrics(
                [label for label in labels if label["qa_id"] in selected],
                [prediction for prediction in predictions if prediction["qa_id"] in selected],
            )
            if selected else None
        )

    return {
        "question_count": len(labels),
        "model_invocation_count": len(invoked_ids),
        "all_gold_candidates_present_count": all_gold_present,
        "invoked_with_complete_candidates_count": len(complete_candidate_ids),
        "invoked_with_complete_and_negative_candidates_count": len(contrast_ids),
        "questions_with_multiple_candidates": multi_candidate_questions,
        "questions_with_negative_candidates": negative_candidate_questions,
        "multi_candidate_score_tie_count": tied_multi_candidate_questions,
        "candidate_entity_oov_count": oov_candidates,
        "candidate_entity_count": candidate_total,
        "question_token_oov_count": oov_tokens,
        "question_token_count": token_total,
        "query_relation_oov_count": oov_relations,
        "query_relation_count": relation_total,
        "model_metrics": compute_answer_metrics(labels, predictions),
        "model_metrics_when_invoked": conditional_metrics(invoked_ids),
        "model_metrics_when_candidates_complete": conditional_metrics(
            complete_candidate_ids
        ),
        "model_metrics_with_complete_and_negative_candidates": conditional_metrics(
            contrast_ids
        ),
        "all_candidates_baseline_metrics": compute_answer_metrics(
            labels, all_candidates
        ),
    }


def _evaluate_reference_graph_checkpoint(
    qa_records: list[dict[str, Any]],
    document_records: list[dict[str, Any]],
    runtime: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the checkpoint on annotation-built graphs, solely as a diagnostic."""
    from src.graph.graph_builder import build_temporal_graph
    from src.ingestion.preprocess import preprocess_facts
    from src.pipeline import answer_temporal_queries

    documents = {document["document_id"]: document for document in document_records}
    questions_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qa in qa_records:
        questions_by_document[qa["document_id"]].append(qa)
    labels: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for document_id, questions in questions_by_document.items():
        facts = []
        queries = []
        for qa in questions:
            for index, reference in enumerate(qa["reference_graph_facts"]):
                facts.append({
                    "subject_id": reference["subject"],
                    "relation_id": reference.get("predicate", reference.get("relation")),
                    "object_id": reference["object"],
                    "timestamp": reference["timestamp"],
                    "source_id": f"{qa['qa_id']}:{index}",
                })
            srq = qa["srq"]
            queries.append({
                "qa_id": qa["qa_id"],
                "question": qa["plain_text"]["question"],
                "seed_entity_ids": [srq["seed_entity"]],
                "relation_sequence": list(srq["relation_path"]),
                "temporal_constraint": {
                    "operator": "on_or_before",
                    "cutoff_date": documents[document_id]["publication_date"],
                },
            })
            labels.append({
                "qa_id": qa["qa_id"],
                "accepted_answer_ids": list(srq["answer"]),
            })
        graph = build_temporal_graph(preprocess_facts(facts))
        rows.extend(answer_temporal_queries(graph, queries, runtime, include_trace=True))
    summary = _summarize_candidate_diagnostic(labels, rows, runtime)
    summary["scope"] = (
        "Diagnostic only: graphs are built from all QA reference facts for each "
        "development document. Those annotations encode answer support; they "
        "are not source-extracted and must never drive the compatibility gate."
    )
    return summary, rows


def _evaluate_in_domain_validation(
    repository: Path,
    runtime: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a previously used in-domain validation control, not a held-out test."""
    from src.graph.graph_builder import build_temporal_graph
    from src.pipeline import answer_temporal_queries

    validation_path = repository / "data" / "splits" / "val.json"
    facts_path = repository / "data" / "processed" / "facts.json"
    questions = _read_json(validation_path)
    facts = _read_json(facts_path)
    if not isinstance(questions, list) or not questions or any(
        question.get("split") != "validation" for question in questions
    ):
        raise ValueError("in-domain control requires non-empty validation questions")
    queries = [
        {
            key: question[key]
            for key in (
                "qa_id", "question", "seed_entity_ids", "relation_sequence",
                "temporal_constraint",
            )
        }
        for question in questions
    ]
    rows = answer_temporal_queries(
        build_temporal_graph(facts), queries, runtime, include_trace=True,
    )
    summary = _summarize_candidate_diagnostic(questions, rows, runtime)
    summary["scope"] = (
        "In-domain validation previously used for checkpoint selection; its "
        "questions are graph-derived and it is not an independent held-out test."
    )
    summary["validation_sha256"] = hashlib.sha256(validation_path.read_bytes()).hexdigest()
    summary["facts_sha256"] = hashlib.sha256(facts_path.read_bytes()).hexdigest()
    return summary, rows


def _evaluate_task137_learned_checkpoint(
    qa_records: list[dict[str, Any]],
    document_records: list[dict[str, Any]],
    normalized_qa: list[dict[str, Any]],
    extracted_by_document: Mapping[str, ExtractedGraph],
    benchmark_spec: Mapping[str, Any],
    runtime: Any,
    checkpoint_provenance: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Score the trusted SELR model on the source-extracted development graphs."""
    from src.evaluation.document_compatibility import (
        compute_answer_metrics as compute_benchmark_answer_metrics,
    )
    from src.evaluation.metrics import compute_answer_metrics
    from src.pipeline import answer_temporal_queries

    documents = {record["document_id"]: record for record in document_records}
    benchmark_thresholds = benchmark_spec["thresholds"]
    normalized_by_id = {record["qa_id"]: record for record in normalized_qa}
    qa_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reference_signatures: dict[str, set[tuple[str, str, str, str]]] = {}
    gold_candidate_counts: dict[str, int] = {}
    query_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    passage_index = _build_development_passage_index(document_records)

    for index, qa in enumerate(qa_records):
        qa_id = qa.get("qa_id")
        document_id = qa.get("document_id")
        srq = qa.get("srq")
        if (
            not isinstance(qa_id, str)
            or not isinstance(document_id, str)
            or document_id not in documents
            or not isinstance(srq, Mapping)
        ):
            raise ValueError(f"development QA record {index} is incomplete")
        extracted = extracted_by_document[document_id]
        catalog = _entity_catalog(extracted)
        seed_text = srq.get("seed_entity")
        relation_path = srq.get("relation_path")
        answer_values = normalized_by_id[qa_id]["accepted_answer_ids"]
        question_value = qa.get("plain_text")
        question = (
            question_value.get("question")
            if isinstance(question_value, Mapping)
            else qa.get("question")
        )
        if (
            not isinstance(seed_text, str)
            or not isinstance(relation_path, (list, tuple))
            or not isinstance(question, str)
        ):
            raise ValueError(f"{qa_id} lacks a learned-inference query field")

        seed_link = _resolve_labels(
            [seed_text.strip()],
            role="subject",
            document_id=document_id,
            qa_id=qa_id,
            catalog=catalog,
        )[0]
        seed_id = seed_link["entity_id"]
        document = documents[document_id]
        query_by_document[document_id].append({
            "qa_id": qa_id,
            "question": question,
            "seed_entity_ids": (
                [seed_id]
            ),
            "relation_sequence": list(relation_path),
            "temporal_constraint": {
                "operator": "on_or_before",
                "cutoff_date": document["publication_date"],
            },
        })
        qa_by_document[document_id].append(qa)

        references = qa.get("reference_graph_facts")
        if not isinstance(references, (list, tuple)):
            raise ValueError(f"{qa_id} must contain reference_graph_facts")
        mentions = []
        for reference in references:
            subject = reference.get("subject")
            relation = reference.get("predicate", reference.get("relation"))
            object_value = reference.get("object")
            timestamp = reference.get("timestamp")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (subject, relation, object_value, timestamp)
            ):
                raise ValueError(f"{qa_id} has an incomplete reference fact")
            mentions.extend((
                (subject.strip(), "subject"),
                (object_value.strip(), "object"),
            ))
        reference_links = resolve_entity_mentions(
            [
                {
                    "text": label,
                    "role": role,
                    "provenance": {
                        "source_id": document_id,
                        "source_type": "extracted_text",
                        "locator": f"reference-label:{qa_id}",
                    },
                }
                for label, role in mentions
            ],
            catalog=catalog,
        )["links"]
        signatures: set[tuple[str, str, str, str]] = set()
        for fact_index, reference in enumerate(references):
            signatures.add((
                reference_links[fact_index * 2]["entity_id"],
                canonical_id(
                    reference.get("predicate", reference.get("relation")),
                    "relation_id",
                ),
                reference_links[fact_index * 2 + 1]["entity_id"],
                normalize_date(reference["timestamp"], "timestamp"),
            ))
        reference_signatures[qa_id] = signatures
        gold_candidate_counts[qa_id] = len(answer_values)

    raw_model_rows: dict[str, dict[str, Any]] = {}
    for document_id, queries in query_by_document.items():
        rows = answer_temporal_queries(
            extracted_by_document[document_id].graph,
            queries,
            runtime,
            explain=False,
            include_trace=True,
        )
        raw_model_rows.update({row["qa_id"]: row for row in rows})

    prediction_records = []
    learned_predictions = []
    attribution_records: list[dict[str, str]] = []
    path_support_scores = []
    provenance_scores = []
    passage_fallback_records: list[dict[str, Any]] = []
    hybrid_predictions: list[dict[str, Any]] = []
    hybrid_answer_records: list[dict[str, Any]] = []
    passage_support_recall_scores: list[float] = []
    passage_support_hit_scores: list[float] = []
    bm25_top5_support_recall_scores: list[float] = []
    bm25_top5_support_hit_scores: list[float] = []
    passage_answer_mention_recall_scores: list[float] = []
    passage_answer_mention_hit_scores: list[float] = []
    hybrid_evidence_recall_scores: list[float] = []
    hybrid_evidence_hit_scores: list[float] = []
    fallback_reason_counts: Counter[str] = Counter()
    candidate_covered = total_gold_candidates = 0
    model_invocations = 0
    for qa in qa_records:
        qa_id = qa["qa_id"]
        document_id = qa["document_id"]
        extracted = extracted_by_document[document_id]
        graph_facts = {
            fact["fact_id"]: fact
            for fact in extracted.graph.facts
        }
        row = raw_model_rows[qa_id]
        prediction = row["prediction"]
        retrieved = row["retrieval"]
        retrieved_fact_ids = set(retrieved["retrieved_fact_ids"])
        retrieved_signatures = {
            (
                graph_facts[fact_id]["subject_id"],
                graph_facts[fact_id]["relation_id"],
                graph_facts[fact_id]["object_id"],
                graph_facts[fact_id]["timestamp"],
            )
            for fact_id in retrieved_fact_ids
            if fact_id in graph_facts
        }
        references = reference_signatures[qa_id]
        supported_signatures = references & retrieved_signatures
        graph_signatures = {
            (
                fact["subject_id"],
                fact["relation_id"],
                fact["object_id"],
                fact["timestamp"],
            )
            for fact in extracted.graph.facts
        }
        missing_reference_count = len(references - graph_signatures)
        gold_ids = set(normalized_by_id[qa_id]["accepted_answer_ids"])
        candidate_ids = set(retrieved["candidate_answer_ids"])
        covered = len(gold_ids & candidate_ids)
        total_gold_candidates += len(gold_ids)
        candidate_covered += covered
        execution_trace = row["execution_trace"]
        model_invoked = execution_trace["selr"]["status"] == "complete"
        model_invocations += model_invoked
        path_support = float(bool(references and supported_signatures))
        path_support_scores.append(path_support)
        graph_evidence_recall = (
            len(supported_signatures) / len(references) if references else 0.0
        )

        question_value = qa.get("plain_text")
        question = (
            question_value.get("question")
            if isinstance(question_value, Mapping)
            else qa.get("question")
        )
        seed_entity = qa["srq"]["seed_entity"]
        if not isinstance(question, str) or not isinstance(seed_entity, str):
            raise ValueError(f"{qa_id} lacks passage-retrieval query text")
        graph_answer_ids = prediction["predicted_answer_ids"]
        graph_evidence_sufficient = bool(graph_answer_ids) and (
            _graph_evidence_has_provenance(
                list(retrieved_fact_ids),
                extracted,
            )
        )
        hybrid_evidence = retrieve_hybrid_evidence(
            passage_index,
            f"{question} {seed_entity}",
            graph_candidate_ids=graph_answer_ids,
            graph_fact_ids=retrieved["retrieved_fact_ids"],
            graph_evidence_sufficient=graph_evidence_sufficient,
            limit=5,
        )
        fallback_reason = hybrid_evidence["fallback_reason"]
        retrieved_passages = hybrid_evidence["passages"]
        passage_support_recall = None
        passage_support_hit = None
        answer_mention_recall = None
        answer_mention_hit = None
        bm25_top5_support_recall = None
        passage_answer = None
        passage_answer_ids: list[str] = []
        passage_answers: list[dict[str, Any]] = []
        if fallback_reason is not None:
            fallback_reason_counts[fallback_reason] += 1
            relation_path = qa["srq"]["relation_path"]
            if not isinstance(relation_path, (list, tuple)):
                raise ValueError(f"{qa_id} must have a relation_path sequence")
            passage_answer = answer_from_passages(
                question,
                seed_entity,
                relation_path,
                retrieved_passages,
            )
            answer_mentions = [
                {
                    "text": answer["text"],
                    "role": "object",
                    "provenance": {
                        "source_id": answer["citations"][0]["document_id"],
                        "source_type": "extracted_text",
                        "locator": answer["citations"][0]["locator"],
                    },
                }
                for answer in passage_answer["answers"]
            ]
            answer_links = resolve_entity_mentions(
                answer_mentions,
                catalog=_entity_catalog(extracted),
            )["links"]
            passage_answers = [
                {
                    **answer,
                    "entity_id": link["entity_id"],
                }
                for answer, link in zip(
                    passage_answer["answers"],
                    answer_links,
                    strict=True,
                )
                if isinstance(link.get("entity_id"), str)
            ]
            passage_answer_ids = [
                answer["entity_id"] for answer in passage_answers
            ]
            expected_passages = {
                (item.get("document_id"), item.get("paragraph_id"))
                for item in qa.get("supporting_passages", [])
                if isinstance(item, Mapping)
            }
            if not expected_passages:
                raise ValueError(f"{qa_id} has no annotated supporting passages")
            retrieved_passage_ids = {
                (item["document_id"], item["paragraph_id"])
                for item in retrieved_passages
            }
            bm25_top5_passage_ids = {
                (item["document_id"], item["paragraph_id"])
                for item in retrieved_passages
                if item.get("retrieval_reason") == "bm25"
            }
            matched_passages = expected_passages & retrieved_passage_ids
            passage_support_recall = len(matched_passages) / len(expected_passages)
            passage_support_hit = float(bool(matched_passages))
            passage_support_recall_scores.append(passage_support_recall)
            passage_support_hit_scores.append(passage_support_hit)
            bm25_top5_matches = expected_passages & bm25_top5_passage_ids
            bm25_top5_support_recall = (
                len(bm25_top5_matches) / len(expected_passages)
            )
            bm25_top5_support_recall_scores.append(
                bm25_top5_support_recall
            )
            bm25_top5_support_hit_scores.append(
                float(bool(bm25_top5_matches))
            )

            answers = qa["srq"]["answer"]
            if not isinstance(answers, (list, tuple)) or not answers:
                raise ValueError(f"{qa_id} has no answer strings for scoring")
            retrieved_text = "\n".join(
                passage["text"] for passage in retrieved_passages
            )
            mentioned_answers = sum(
                _contains_answer_mention(retrieved_text, str(answer))
                for answer in answers
            )
            answer_mention_recall = mentioned_answers / len(answers)
            answer_mention_hit = float(mentioned_answers == len(answers))
            passage_answer_mention_recall_scores.append(answer_mention_recall)
            passage_answer_mention_hit_scores.append(answer_mention_hit)
            hybrid_evidence_recall = passage_support_recall
            hybrid_evidence_source = "document_passages"
        else:
            hybrid_evidence_recall = graph_evidence_recall
            hybrid_evidence_source = hybrid_evidence["evidence_source"]
        hybrid_evidence_recall_scores.append(hybrid_evidence_recall)
        hybrid_evidence_hit_scores.append(
            float(hybrid_evidence_recall > 0)
        )

        passage_fallback_records.append({
            "qa_id": qa_id,
            "fallback_used": fallback_reason is not None,
            "fallback_reason": fallback_reason,
            "retrieval_depth": 5,
            "retrieved_passages": [
                {
                    "document_id": passage["document_id"],
                    "paragraph_id": passage["paragraph_id"],
                    "char_start": passage["char_start"],
                    "char_end": passage["char_end"],
                    "score": passage["score"],
                }
                for passage in retrieved_passages
            ],
            "supporting_passage_recall": passage_support_recall,
            "supporting_passage_hit": passage_support_hit,
            "bm25_top5_supporting_passage_recall": bm25_top5_support_recall,
            "answer_mention_recall": answer_mention_recall,
            "all_answers_mentioned": answer_mention_hit,
            "answer_generation": (
                {
                    "status": passage_answer["status"],
                    "method": passage_answer["method"],
                    "answers": passage_answers,
                }
                if passage_answer is not None
                else None
            ),
            "hybrid_evidence_source": hybrid_evidence_source,
            "hybrid_supporting_evidence_recall": hybrid_evidence_recall,
        })

        provenance_ok = bool(supported_signatures) and all(
            extracted.evidence_by_fact_id.get(fact_id)
            and all(
                isinstance(evidence.get("provenance"), Mapping)
                and all(
                    isinstance(evidence["provenance"].get(field), str)
                    and evidence["provenance"][field].strip()
                    for field in ("source_id", "source_type", "locator")
                )
                for evidence in extracted.evidence_by_fact_id[fact_id]
            )
            for fact_id in retrieved_fact_ids
            if fact_id in graph_facts
            and (
                graph_facts[fact_id]["subject_id"],
                graph_facts[fact_id]["relation_id"],
                graph_facts[fact_id]["object_id"],
                graph_facts[fact_id]["timestamp"],
            ) in supported_signatures
        )
        provenance_scores.append(float(provenance_ok))

        if fallback_reason is None:
            answer_ids = list(graph_answer_ids)
            graph_citations = []
            for fact_id in sorted(retrieved_fact_ids):
                for record in extracted.evidence_by_fact_id.get(fact_id, []):
                    provenance = record.get("provenance")
                    if not isinstance(provenance, Mapping):
                        continue
                    source_id = provenance.get("original_source_id")
                    if not isinstance(source_id, str) or not source_id.strip():
                        source_id = provenance.get("source_id")
                    graph_citations.append({
                        "document_id": source_id,
                        "source_id": source_id,
                        "source_type": provenance.get("source_type"),
                        "locator": provenance.get("locator"),
                        "text": provenance.get("excerpt"),
                        "fact_id": fact_id,
                    })
            answer_catalog = _entity_catalog(
                extracted,
                include_mentions=True,
            )
            answer_names = [
                {
                    "text": name,
                    "entity_id": entity_id,
                    "citations": graph_citations,
                }
                for entity_id in answer_ids
                for name in answer_catalog.get(entity_id, [])[:1]
            ]
            citations = graph_citations
            support_recall = graph_evidence_recall
            explanation_support = float(
                bool(references)
                and bool(retrieved_signatures)
                and retrieved_signatures.issubset(references)
                and bool(citations)
            )
            provenance_quality = float(provenance_ok)
            evidence_source = "graph_facts"
        else:
            answer_ids = passage_answer_ids
            answer_names = passage_answers
            citations = [
                citation
                for answer in passage_answers
                for citation in answer["citations"]
            ]
            support_recall = passage_support_recall or 0.0
            expected_passage_ids = {
                (item.get("document_id"), item.get("paragraph_id"))
                for item in qa.get("supporting_passages", [])
                if isinstance(item, Mapping)
            }
            explanation_support = float(
                bool(passage_answers)
                and all(
                    any(
                        (citation["document_id"], citation["paragraph_id"])
                        in expected_passage_ids
                        and _contains_answer_mention(
                            citation["text"],
                            answer["text"],
                        )
                        for citation in answer["citations"]
                    )
                    for answer in passage_answers
                )
            )
            provenance_quality = float(
                _passage_citations_are_valid(citations, documents)
            )
            evidence_source = "document_passages"
        hybrid_predictions.append({
            "qa_id": qa_id,
            "predicted_answer_ids": answer_ids,
            "supporting_path_recall": support_recall,
            "explanation_support": explanation_support,
            "provenance_quality": provenance_quality,
            "evidence_source": evidence_source,
            "answers": answer_names,
            "citations": citations,
        })
        hybrid_answer_records.append({
            "qa_id": qa_id,
            "evidence_source": evidence_source,
            "status": (
                passage_answer["status"]
                if fallback_reason is not None and passage_answer is not None
                else "answered" if answer_ids else "insufficient_evidence"
            ),
            "answers": answer_names,
            "citations": citations,
        })

        category = None
        evidence = ""
        uncertainty = (
            "One development collection and one trusted checkpoint; "
            "not a sealed-holdout or final model-selection result."
        )
        if missing_reference_count:
            category = "extraction"
            evidence = (
                f"{missing_reference_count} annotated supporting fact(s) "
                "were absent from the source-extracted graph."
            )
        elif covered < len(gold_ids):
            category = "retrieval"
            evidence = "The constrained retriever omitted one or more accepted answers."
        elif set(prediction["predicted_answer_ids"]) != gold_ids:
            category = "model_compatibility"
            evidence = (
                "The learned SELR checkpoint did not recover the accepted answer "
                "set despite retrieval of the gold candidate(s)."
            )
        elif not path_support:
            category = "retrieval"
            evidence = "Retrieved facts did not include annotated supporting evidence."
        if category is not None:
            attribution_records.append({
                "qa_id": qa_id,
                "category": category,
                "evidence": evidence,
                "uncertainty": uncertainty,
            })

        prediction_record = {
            "qa_id": qa_id,
            "status": prediction["status"],
            "predicted_answer_ids": prediction["predicted_answer_ids"],
        }
        prediction_records.append(prediction_record)
        learned_predictions.append({
            "qa_id": qa_id,
            "status": prediction["status"],
            "predicted_answer_ids": prediction["predicted_answer_ids"],
            "answer_scores": prediction["answer_scores"],
            "candidate_answer_ids": retrieved["candidate_answer_ids"],
            "retrieved_fact_ids": retrieved["retrieved_fact_ids"],
            "model_invoked": model_invoked,
            "missing_reference_fact_count": missing_reference_count,
            "reference_fact_count": len(references),
            "gold_candidate_recall": (
                covered / len(gold_ids) if gold_ids else 0.0
            ),
            "failure_attribution": (
                {
                    "category": category,
                    "evidence": evidence,
                    "uncertainty": uncertainty,
                }
                if category is not None
                else None
            ),
        })

    answer_metrics = compute_answer_metrics(normalized_qa, prediction_records)
    benchmark_answer_metrics = compute_benchmark_answer_metrics(
        normalized_qa, prediction_records
    )
    if (
        benchmark_answer_metrics["exact_match"]
        != answer_metrics["exact_match_accuracy"]
        or benchmark_answer_metrics["answer_f1"] != answer_metrics["macro_f1"]
    ):
        raise ValueError("learned predictions do not match benchmark answer metrics")
    metrics = {
        "question_count": answer_metrics["example_count"],
        "exact_match": benchmark_answer_metrics["exact_match"],
        "answer_f1": benchmark_answer_metrics["answer_f1"],
        "answer_precision": answer_metrics["macro_precision"],
        "answer_recall": answer_metrics["macro_recall"],
        "micro_answer_f1": answer_metrics["micro_f1"],
        "candidate_answer_recall": (
            candidate_covered / total_gold_candidates if total_gold_candidates else 0.0
        ),
        "retrieval_recall": (
            sum(path_support_scores) / len(path_support_scores)
            if path_support_scores
            else 0.0
        ),
        "provenance_quality": (
            sum(provenance_scores) / len(provenance_scores)
            if provenance_scores
            else 0.0
        ),
        "explanation_support": None,
        "model_invocation_count": model_invocations,
        "model_skipped_count": len(qa_records) - model_invocations,
        "status_counts": answer_metrics["status_counts"],
    }
    passage_fallback_report = {
        "retriever": "bm25",
        "scope": "all_development_document_paragraphs",
        "query_fields": ["question_text", "seed_entity"],
        "retrieval_depth": 5,
        "list_context_expansion": (
            "Include up to 16 subsequent short paragraphs after retrieved "
            "colon-terminated list introductions."
        ),
        "answer_generation": "extractive_event_and_entity_span_v1",
        "eligible_question_count": len(qa_records),
        "fallback_question_count": len(passage_support_recall_scores),
        "fallback_reason_counts": dict(sorted(fallback_reason_counts.items())),
        "supporting_passage_recall_at_5": (
            sum(passage_support_recall_scores) / len(passage_support_recall_scores)
            if passage_support_recall_scores
            else 0.0
        ),
        "supporting_passage_hit_rate_at_5": (
            sum(bm25_top5_support_hit_scores) / len(bm25_top5_support_hit_scores)
            if bm25_top5_support_hit_scores
            else 0.0
        ),
        "supporting_passage_recall_at_5": (
            sum(bm25_top5_support_recall_scores)
            / len(bm25_top5_support_recall_scores)
            if bm25_top5_support_recall_scores
            else 0.0
        ),
        "supporting_passage_recall_with_list_context": (
            sum(passage_support_recall_scores) / len(passage_support_recall_scores)
            if passage_support_recall_scores
            else 0.0
        ),
        "supporting_passage_hit_rate_with_list_context": (
            sum(passage_support_hit_scores) / len(passage_support_hit_scores)
            if passage_support_hit_scores
            else 0.0
        ),
        "answer_mention_recall_at_5": (
            sum(passage_answer_mention_recall_scores)
            / len(passage_answer_mention_recall_scores)
            if passage_answer_mention_recall_scores
            else 0.0
        ),
        "all_answers_mentioned_rate_at_5": (
            sum(passage_answer_mention_hit_scores)
            / len(passage_answer_mention_hit_scores)
            if passage_answer_mention_hit_scores
            else 0.0
        ),
        "hybrid_supporting_evidence_recall": (
            sum(hybrid_evidence_recall_scores) / len(hybrid_evidence_recall_scores)
            if hybrid_evidence_recall_scores
            else 0.0
        ),
        "hybrid_supporting_evidence_hit_rate": (
            sum(hybrid_evidence_hit_scores) / len(hybrid_evidence_hit_scores)
            if hybrid_evidence_hit_scores
            else 0.0
        ),
        "metrics_scope": (
            "The selected hybrid-path gate is scored separately. Passage metrics "
            "distinguish the lexical BM25 top five from adjacent list-context "
            "expansion; answer-string presence remains a diagnostic only."
        ),
        "answer_status_counts": dict(sorted(Counter(
            record["status"] for record in hybrid_answer_records
            if record["evidence_source"] == "document_passages"
        ).items())),
    }
    thresholds = dict(benchmark_thresholds)
    threshold_status = {}
    for key in ("answer_f1", "retrieval_recall", "provenance_quality"):
        threshold_status[key] = {
            "value": metrics[key],
            "threshold": thresholds[key],
            "met": metrics[key] >= thresholds[key],
        }
    threshold_status["explanation_support"] = {
        "value": None,
        "threshold": thresholds["explanation_support"],
        "met": False,
        "status": "not_available_from_answer_only_checkpoint",
    }
    failure_attribution = attribute_failures(attribution_records)
    hybrid_report = evaluate_document_compatibility(
        normalized_qa,
        hybrid_predictions,
        benchmark_spec=benchmark_spec,
        partition="development",
    )
    report = {
        "schema_version": 1,
        "checkpoint": dict(checkpoint_provenance),
        "prediction_source": "trusted_learned_selr_checkpoint",
        "encoder_policy": (
            "Reinitialized with the checkpoint seed from the frozen ICEWS14 "
            "facts/train split; encoder in eval mode and frozen, matching training."
        ),
        "thresholds": thresholds,
        "thresholds_locked": True,
        "threshold_status": threshold_status,
        "metrics": metrics,
        "candidate_diagnostic": _summarize_candidate_diagnostic(
            normalized_qa,
            list(raw_model_rows.values()),
            runtime,
        ),
        "passage_retrieval_fallback": passage_fallback_report,
        "answer_metrics": answer_metrics,
        "passed": all(status["met"] for status in threshold_status.values()),
        "explanation_status": "unavailable_answer_only_checkpoint",
        "failure_attribution": failure_attribution,
    }
    return (
        report,
        learned_predictions,
        passage_fallback_records,
        hybrid_report,
        hybrid_predictions,
        hybrid_answer_records,
    )


def run_task137_development_gate(
    *,
    root: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate document-extracted development graphs and persist gate artifacts."""
    repository = Path(root).resolve()
    destination = (
        Path(output_dir).resolve()
        if output_dir is not None
        else repository / "outputs" / "task137"
    )
    destination.mkdir(parents=True, exist_ok=True)

    collection_dir = repository / "data" / "raw" / "data_collection"
    development_dir = collection_dir / "development"
    manifest = _read_json(development_dir / "manifest.json")
    development_documents = _read_json(
        development_dir / "development_collection.json"
    )
    development_qa = _read_json(development_dir / "development_qa.json")

    training_qa = _read_json(
        collection_dir / "training" / "training_qa.json"
    )
    training_collection_id = (
        training_qa[0].get("collection")
        if training_qa
        else "selr_tkg_eval_v1_train"
    )
    holdout_collection_id = "selr_tkg_eval_v1_holdout"

    benchmark_spec = build_compatibility_benchmark_spec(
        training_collections=[training_collection_id],
        development_collections=[manifest["collection_id"]],
        sealed_holdout_collections=[holdout_collection_id],
    )
    oracle_qa, oracle_predictions = build_document_derived_predictions(
        development_qa,
        development_documents,
    )
    oracle_report = evaluate_document_compatibility(
        oracle_qa,
        oracle_predictions,
        benchmark_spec=benchmark_spec,
        partition="development",
    )
    (
        normalized_qa,
        predictions,
        extraction_report,
        extracted_graph_artifacts,
        failure_records,
        extracted_by_document,
    ) = _evaluate_extracted_development_graphs(
        development_qa,
        development_documents,
        benchmark_spec["thresholds"],
    )
    development_report = evaluate_document_compatibility(
        normalized_qa,
        predictions,
        benchmark_spec=benchmark_spec,
        partition="development",
    )

    deterministic_failure_attribution = attribute_failures(failure_records)
    learned_runtime, checkpoint_provenance = _load_task137_learned_runtime(
        repository
    )
    (
        learned_report,
        learned_predictions,
        passage_fallback_records,
        hybrid_report,
        hybrid_predictions,
        hybrid_answer_records,
    ) = _evaluate_task137_learned_checkpoint(
        development_qa,
        development_documents,
        normalized_qa,
        extracted_by_document,
        benchmark_spec,
        learned_runtime,
        checkpoint_provenance,
    )
    reference_diagnostic, reference_rows = _evaluate_reference_graph_checkpoint(
        development_qa, development_documents, learned_runtime,
    )
    in_domain_control, in_domain_rows = _evaluate_in_domain_validation(
        repository, learned_runtime,
    )
    failure_attribution = learned_report["failure_attribution"]
    model_strategy_recommendation = _recommend_development_model_strategy(
        failure_attribution,
        development_passed=learned_report["passed"],
        extraction_failure_count=extraction_report["failure_count"],
        learned_model_invocation_count=learned_report["metrics"][
            "model_invocation_count"
        ],
    )
    runtime_architecture_lock = _build_runtime_architecture_lock(
        benchmark_spec,
        extraction_report,
    )
    architecture_memorandum = build_architecture_memorandum(
        model_strategy=model_strategy_recommendation["recommended_model_strategy"],
        runtime_architecture=RUNTIME_ARCHITECTURE,
        benchmark_spec=benchmark_spec,
        development_report=hybrid_report,
        failure_attribution=failure_attribution,
        limitations=runtime_architecture_lock["limitations"],
        alternatives=[
            item["architecture"]
            for item in runtime_architecture_lock["alternatives_considered"]
            if not item["selected"]
        ],
        approval="pending",
    )
    blocking_reasons = [
        "sealed holdout has not been evaluated",
        "architecture memorandum has not been approved",
    ]
    if not development_report["passed"]:
        blocking_reasons.append(
            "deterministic graph-path baseline thresholds were not met"
        )
    if not hybrid_report["passed"]:
        blocking_reasons.append(
            "selected hybrid runtime path thresholds were not met"
        )
    report = {
        "schema_version": 2,
        "task_id": 137,
        "status": "blocked",
        "benchmark_specification": benchmark_spec,
        "development_evaluation": hybrid_report,
        "deterministic_graph_path_baseline_evaluation": development_report,
        "development_inference_method": {
            "prediction_source": "hybrid_graph_passage_extractive",
            "learned_checkpoint_evaluated": True,
            "checkpoint_id": checkpoint_provenance["checkpoint_id"],
            "learned_checkpoint_prediction_source": (
                "trusted_learned_selr_checkpoint"
            ),
            "deterministic_baseline_prediction_source": (
                "deterministic_graph_path_sanity_baseline"
            ),
        },
        "hybrid_development_evaluation": hybrid_report,
        "hybrid_answer_records": hybrid_answer_records,
        "learned_checkpoint_evaluation": learned_report,
        "learned_checkpoint_reference_graph_diagnostic": reference_diagnostic,
        "learned_checkpoint_in_domain_validation_control": in_domain_control,
        "annotated_reference_graph_oracle_evaluation": oracle_report,
        "development_extraction": extraction_report,
        "model_strategy_recommendation": model_strategy_recommendation,
        "runtime_architecture_lock": runtime_architecture_lock,
        "architecture_memorandum": architecture_memorandum,
        "selected_runtime_architecture": RUNTIME_ARCHITECTURE,
        "sealed_holdout_evaluation": None,
        "failure_attribution": failure_attribution,
        "deterministic_baseline_failure_attribution": (
            deterministic_failure_attribution
        ),
        "holdout_rule": "sealed until development failure attribution, implementation-path lock, and explicit authorization are recorded",
        "blocking_condition": {
            "passed": False,
            "reasons": blocking_reasons,
        },
    }

    payloads = {
        "development_compatibility.json": report,
        "compatibility_benchmark_spec.json": benchmark_spec,
        "development_predictions.json": predictions,
        "hybrid_development_evaluation.json": hybrid_report,
        "hybrid_development_predictions.json": hybrid_predictions,
        "hybrid_answer_records.json": hybrid_answer_records,
        "deterministic_graph_path_baseline_evaluation.json": development_report,
        "development_learned_checkpoint_evaluation.json": learned_report,
        "development_learned_predictions.json": learned_predictions,
        "development_learned_reference_graph_diagnostic.json": reference_diagnostic,
        "development_learned_reference_graph_predictions.json": reference_rows,
        "learned_in_domain_validation_control.json": in_domain_control,
        "learned_in_domain_validation_predictions.json": in_domain_rows,
        "development_passage_fallback_evaluation.json": learned_report[
            "passage_retrieval_fallback"
        ],
        "development_passage_fallback_predictions.json": passage_fallback_records,
        "development_qa_normalized.json": normalized_qa,
        "development_oracle_predictions.json": oracle_predictions,
        "development_oracle_qa_normalized.json": oracle_qa,
        "development_extraction_report.json": extraction_report,
        "development_extracted_graphs.json": extracted_graph_artifacts,
        "failure_attribution.json": failure_attribution,
        "deterministic_baseline_failure_attribution.json": (
            deterministic_failure_attribution
        ),
        "model_strategy_recommendation.json": model_strategy_recommendation,
        "runtime_architecture_lock.json": runtime_architecture_lock,
        "architecture_memorandum.json": architecture_memorandum,
    }
    for filename, payload in payloads.items():
        (destination / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    manifest_payload = {
        "schema_version": 2,
        "task_id": 137,
        "report_status": "blocked",
        "benchmark_id": benchmark_spec["benchmark_id"],
        "benchmark_version": benchmark_spec["benchmark_version"],
        "artifacts": {},
    }
    for filename in payloads:
        path = destination / filename
        manifest_payload["artifacts"][filename] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (destination / "task137_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Task 137 development compatibility gate."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    report = run_task137_development_gate(
        root=args.root,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "status": report["status"],
        "development_passed": report["development_evaluation"]["passed"],
        "metrics": report["development_evaluation"]["metrics"],
        "deterministic_baseline_metrics": report[
            "deterministic_graph_path_baseline_evaluation"
        ]["metrics"],
        "checkpoint_id": report["learned_checkpoint_evaluation"]["checkpoint"][
            "checkpoint_id"
        ],
        "model_invocation_count": report["learned_checkpoint_evaluation"][
            "metrics"
        ]["model_invocation_count"],
        "passage_retrieval_fallback": report["learned_checkpoint_evaluation"][
            "passage_retrieval_fallback"
        ],
        "explanation_status": report["learned_checkpoint_evaluation"][
            "explanation_status"
        ],
        "annotated_reference_graph_oracle_metrics": report[
            "annotated_reference_graph_oracle_evaluation"
        ]["metrics"],
        "extraction": {
            "documents": report["development_extraction"]["document_count"],
            "facts": report["development_extraction"]["fact_count"],
            "failures": report["development_extraction"]["failure_count"],
            "failures_by_stage": report["development_extraction"][
                "failures_by_stage"
            ],
        },
        "model_strategy_recommendation": report[
            "model_strategy_recommendation"
        ]["recommended_model_strategy"],
        "selected_runtime_architecture": report[
            "selected_runtime_architecture"
        ],
        "locked_thresholds": report["runtime_architecture_lock"][
            "locked_thresholds"
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
